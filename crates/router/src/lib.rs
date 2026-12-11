use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use embedroute_core::l2_normalize_cpu;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("route table must contain at least one route")]
    EmptyRoutes,
    #[error("route '{name}' has no utterances")]
    EmptyUtterances { name: String },
    #[error("invalid threshold {threshold} for route '{name}'")]
    InvalidThreshold { name: String, threshold: f32 },
    #[error("embedder returned dimension {actual}, expected {expected}")]
    EmbeddingDimMismatch { expected: usize, actual: usize },
    #[error("embedding failed: {0}")]
    EmbedFailed(String),
    #[error("router cache lock poisoned")]
    CachePoisoned,
}

pub trait TextEmbedder: Send + Sync {
    fn dim(&self) -> usize;
    fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError>;

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, RouterError> {
        texts.iter().map(|text| self.embed(text)).collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDefinition {
    pub name: String,
    pub utterances: Vec<String>,
    pub threshold: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterConfig {
    pub fallback_route: String,
    pub exact_cache_capacity: usize,
    pub normalize_cache_keys: bool,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            fallback_route: "fallback".to_string(),
            exact_cache_capacity: 1024,
            normalize_cache_keys: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecision {
    pub matched: bool,
    pub route: String,
    pub score: f32,
    pub cache_hit: bool,
    pub latency_ms: f64,
}

struct ExactCache {
    capacity: usize,
    entries: HashMap<String, RouteDecision>,
    order: VecDeque<String>,
}

impl ExactCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&self, key: &str) -> Option<RouteDecision> {
        self.entries.get(key).cloned()
    }

    fn insert(&mut self, key: String, decision: RouteDecision) {
        if self.capacity == 0 {
            return;
        }
        if !self.entries.contains_key(&key) {
            if self.entries.len() >= self.capacity
                && let Some(oldest) = self.order.pop_front()
            {
                self.entries.remove(&oldest);
            }
            self.order.push_back(key.clone());
        }
        self.entries.insert(key, decision);
    }
}

pub struct SemanticRouter {
    embedder: Arc<dyn TextEmbedder>,
    config: RouterConfig,
    routes: Vec<RouteDefinition>,
    utterance_matrix: Vec<f32>,
    utterance_route_idx: Vec<usize>,
    dim: usize,
    cache: RwLock<ExactCache>,
}

impl SemanticRouter {
    pub fn new(
        embedder: Arc<dyn TextEmbedder>,
        routes: Vec<RouteDefinition>,
        config: RouterConfig,
    ) -> Result<Self, RouterError> {
        if routes.is_empty() {
            return Err(RouterError::EmptyRoutes);
        }
        let dim = embedder.dim();
        if dim == 0 {
            return Err(RouterError::EmbeddingDimMismatch {
                expected: 1,
                actual: 0,
            });
        }

        let mut utterance_texts: Vec<&str> = Vec::new();
        let mut utterance_route_idx = Vec::new();

        for (route_idx, route) in routes.iter().enumerate() {
            if route.utterances.is_empty() {
                return Err(RouterError::EmptyUtterances {
                    name: route.name.clone(),
                });
            }
            if !route.threshold.is_finite() || !(-1.0..=1.0).contains(&route.threshold) {
                return Err(RouterError::InvalidThreshold {
                    name: route.name.clone(),
                    threshold: route.threshold,
                });
            }
            for utterance in &route.utterances {
                utterance_texts.push(utterance.as_str());
                utterance_route_idx.push(route_idx);
            }
        }

        let embedded = embedder.embed_batch(&utterance_texts)?;
        if embedded.len() != utterance_texts.len() {
            return Err(RouterError::EmbedFailed(format!(
                "batch embed returned {} vectors for {} utterances",
                embedded.len(),
                utterance_texts.len()
            )));
        }

        let mut utterance_matrix = Vec::with_capacity(embedded.len() * dim);
        for raw in embedded {
            if raw.len() != dim {
                return Err(RouterError::EmbeddingDimMismatch {
                    expected: dim,
                    actual: raw.len(),
                });
            }
            let norm = l2_normalize_cpu(&raw);
            utterance_matrix.extend_from_slice(&norm);
        }

        tracing::info!(
            routes = routes.len(),
            utterances = utterance_route_idx.len(),
            dim,
            "initialized semantic route matrix"
        );

        Ok(Self {
            embedder,
            routes,
            utterance_matrix,
            utterance_route_idx,
            dim,
            cache: RwLock::new(ExactCache::new(config.exact_cache_capacity)),
            config,
        })
    }

    pub fn route(&self, query: &str) -> Result<RouteDecision, RouterError> {
        let start = Instant::now();
        let cache_key = if self.config.normalize_cache_keys {
            query.trim().to_ascii_lowercase()
        } else {
            query.to_string()
        };

        {
            let guard = self.cache.read().map_err(|_| RouterError::CachePoisoned)?;
            if let Some(mut cached) = guard.get(&cache_key) {
                cached.cache_hit = true;
                cached.latency_ms = start.elapsed().as_secs_f64() * 1000.0;
                return Ok(cached);
            }
        }

        let raw = self.embedder.embed(query)?;
        if raw.len() != self.dim {
            return Err(RouterError::EmbeddingDimMismatch {
                expected: self.dim,
                actual: raw.len(),
            });
        }
        let query_vec = l2_normalize_cpu(&raw);

        let mut best_score = f32::NEG_INFINITY;
        let mut best_route_idx = 0_usize;

        for (u_idx, &route_idx) in self.utterance_route_idx.iter().enumerate() {
            let row = &self.utterance_matrix[u_idx * self.dim..(u_idx + 1) * self.dim];
            let score: f32 = row.iter().zip(query_vec.iter()).map(|(a, b)| a * b).sum();
            if score > best_score {
                best_score = score;
                best_route_idx = route_idx;
            }
        }

        let candidate = &self.routes[best_route_idx];
        let matched = best_score >= candidate.threshold;
        let route_name = if matched {
            candidate.name.clone()
        } else {
            self.config.fallback_route.clone()
        };

        let decision = RouteDecision {
            matched,
            route: route_name,
            score: best_score,
            cache_hit: false,
            latency_ms: start.elapsed().as_secs_f64() * 1000.0,
        };

        {
            let mut guard = self.cache.write().map_err(|_| RouterError::CachePoisoned)?;
            guard.insert(cache_key, decision.clone());
        }

        Ok(decision)
    }

    pub fn embedder(&self) -> &Arc<dyn TextEmbedder> {
        &self.embedder
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct KeywordEmbedder {
        calls: AtomicUsize,
    }

    impl KeywordEmbedder {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl TextEmbedder for KeywordEmbedder {
        fn dim(&self) -> usize {
            3
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let lower = text.to_ascii_lowercase();
            if lower.contains("invoice") || lower.contains("billing") {
                Ok(vec![1.0, 0.0, 0.0])
            } else if lower.contains("gpu") || lower.contains("shader") {
                Ok(vec![0.0, 1.0, 0.0])
            } else {
                Ok(vec![0.0, 0.0, 1.0])
            }
        }
    }

    fn build_router() -> (SemanticRouter, Arc<KeywordEmbedder>) {
        let embedder = Arc::new(KeywordEmbedder::new());
        let routes = vec![
            RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
            RouteDefinition {
                name: "compute".to_string(),
                utterances: vec!["compile wgsl shader".to_string()],
                threshold: 0.8,
            },
        ];
        let router =
            SemanticRouter::new(embedder.clone(), routes, RouterConfig::default()).unwrap();
        (router, embedder)
    }

    #[test]
    fn l2_lookup_selects_matching_route_and_fallback() {
        let (router, _) = build_router();

        let hit = router.route("Where is my billing statement?").unwrap();
        assert!(hit.matched);
        assert_eq!(hit.route, "billing");
        assert!(!hit.cache_hit);
        assert!(hit.score > 0.99);

        let miss = router.route("What is the weather today?").unwrap();
        assert!(!miss.matched);
        assert_eq!(miss.route, "fallback");
    }

    #[test]
    fn l1_exact_cache_bypasses_embedder_on_repeat_query() {
        let (router, embedder) = build_router();
        let baseline_calls = embedder.call_count();

        let first = router.route("Compile WGSL shader").unwrap();
        assert!(!first.cache_hit);
        assert_eq!(embedder.call_count(), baseline_calls + 1);

        let second = router.route("  compile wgsl shader ").unwrap();
        assert!(second.cache_hit);
        assert_eq!(second.route, "compute");
        assert_eq!(embedder.call_count(), baseline_calls + 1);
    }

    #[test]
    fn exact_cache_evicts_oldest_entry_at_capacity() {
        let embedder = Arc::new(KeywordEmbedder::new());
        let routes = vec![RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["invoice".to_string()],
            threshold: 0.5,
        }];
        let cfg = RouterConfig {
            exact_cache_capacity: 1,
            ..Default::default()
        };
        let router = SemanticRouter::new(embedder.clone(), routes, cfg).unwrap();

        assert!(!router.route("invoice one").unwrap().cache_hit);
        assert!(router.route("invoice one").unwrap().cache_hit);
        assert!(!router.route("invoice two").unwrap().cache_hit);
        assert!(!router.route("invoice one").unwrap().cache_hit);
    }

    #[test]
    fn route_initialization_uses_embed_batch() {
        struct BatchCountingEmbedder {
            batches: AtomicUsize,
        }

        impl TextEmbedder for BatchCountingEmbedder {
            fn dim(&self) -> usize {
                2
            }

            fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
                Ok(vec![if text.contains("a") { 1.0 } else { 0.0 }, 1.0])
            }

            fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, RouterError> {
                self.batches.fetch_add(1, Ordering::SeqCst);
                texts.iter().map(|t| self.embed(t)).collect()
            }
        }

        let embedder = Arc::new(BatchCountingEmbedder {
            batches: AtomicUsize::new(0),
        });
        let routes = vec![
            RouteDefinition {
                name: "alpha".to_string(),
                utterances: vec!["alpha one".to_string(), "alpha two".to_string()],
                threshold: 0.5,
            },
            RouteDefinition {
                name: "beta".to_string(),
                utterances: vec!["beta one".to_string()],
                threshold: 0.5,
            },
        ];
        let _ = SemanticRouter::new(embedder.clone(), routes, RouterConfig::default()).unwrap();
        assert_eq!(embedder.batches.load(Ordering::SeqCst), 1);
    }
}

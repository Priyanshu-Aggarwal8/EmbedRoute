use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UpstreamSpec {
    pub base_url: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default = "default_failure_threshold")]
    pub failure_threshold: u32,
    #[serde(default = "default_cooldown_ms")]
    pub cooldown_ms: u64,
    #[serde(default)]
    pub fallback_upstream: Option<String>,
}

fn default_timeout_ms() -> u64 {
    30_000
}

fn default_failure_threshold() -> u32 {
    3
}

fn default_cooldown_ms() -> u64 {
    15_000
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UpstreamsConfig {
    #[serde(default)]
    pub default_upstream: Option<String>,
    #[serde(default = "default_response_cache_capacity")]
    pub response_cache_capacity: usize,
    #[serde(default = "default_response_cache_threshold")]
    pub response_cache_threshold: f32,
    pub upstreams: HashMap<String, UpstreamSpec>,
    #[serde(default)]
    pub routes: HashMap<String, String>,
}

fn default_response_cache_capacity() -> usize {
    256
}

fn default_response_cache_threshold() -> f32 {
    0.95
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CircuitState {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpstreamStatus {
    pub name: String,
    pub base_url: String,
    pub model: Option<String>,
    pub state: CircuitState,
    pub consecutive_failures: u32,
    pub requests: u64,
    pub errors: u64,
    pub fallback_upstream: Option<String>,
}

struct BreakerState {
    consecutive_failures: u32,
    opened_at: Option<Instant>,
    requests: u64,
    errors: u64,
}

impl BreakerState {
    fn new() -> Self {
        Self {
            consecutive_failures: 0,
            opened_at: None,
            requests: 0,
            errors: 0,
        }
    }

    fn current_state(&self, cooldown: Duration) -> CircuitState {
        match self.opened_at {
            None => CircuitState::Closed,
            Some(at) if at.elapsed() >= cooldown => CircuitState::HalfOpen,
            Some(_) => CircuitState::Open,
        }
    }

    fn allow_request(&self, cooldown: Duration) -> bool {
        self.current_state(cooldown) != CircuitState::Open
    }

    fn record_success(&mut self) {
        self.requests += 1;
        self.consecutive_failures = 0;
        self.opened_at = None;
    }

    fn record_failure(&mut self, threshold: u32) {
        self.requests += 1;
        self.errors += 1;
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        if self.consecutive_failures >= threshold.max(1) {
            self.opened_at = Some(Instant::now());
        }
    }
}

struct CachedResponse {
    tenant: Option<String>,
    exact_key: String,
    embedding: Vec<f32>,
    body_json: String,
    est_tokens: u64,
}

struct ResponseCache {
    capacity: usize,
    threshold: f32,
    entries: VecDeque<CachedResponse>,
}

impl ResponseCache {
    fn new(capacity: usize, threshold: f32) -> Self {
        Self {
            capacity,
            threshold: threshold.clamp(-1.0, 1.0),
            entries: VecDeque::with_capacity(capacity.min(1024)),
        }
    }

    fn get_exact(&self, tenant: Option<&str>, key: &str) -> Option<(String, u64)> {
        if self.capacity == 0 {
            return None;
        }
        self.entries
            .iter()
            .rev()
            .find(|e| e.tenant.as_deref() == tenant && e.exact_key == key)
            .map(|e| (e.body_json.clone(), e.est_tokens))
    }

    fn get_semantic(&self, tenant: Option<&str>, embedding: &[f32]) -> Option<(String, u64)> {
        if self.capacity == 0 || embedding.is_empty() {
            return None;
        }
        let mut best_sim = self.threshold;
        let mut best: Option<&CachedResponse> = None;
        for entry in &self.entries {
            if entry.tenant.as_deref() != tenant || entry.embedding.len() != embedding.len() {
                continue;
            }
            let sim: f32 = entry
                .embedding
                .iter()
                .zip(embedding.iter())
                .map(|(a, b)| a * b)
                .sum();
            if sim >= best_sim {
                best_sim = sim;
                best = Some(entry);
            }
        }
        best.map(|e| (e.body_json.clone(), e.est_tokens))
    }

    fn insert(
        &mut self,
        tenant: Option<String>,
        exact_key: String,
        embedding: Vec<f32>,
        body_json: String,
        est_tokens: u64,
    ) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(CachedResponse {
            tenant,
            exact_key,
            embedding,
            body_json,
            est_tokens,
        });
    }
}

pub struct UpstreamGateway {
    config: UpstreamsConfig,
    breakers: HashMap<String, Mutex<BreakerState>>,
    cache: RwLock<ResponseCache>,
    client: reqwest::Client,
}

impl UpstreamGateway {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let config: UpstreamsConfig = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        Self::new(config)
    }

    pub fn new(config: UpstreamsConfig) -> Result<Self, String> {
        if config.upstreams.is_empty() {
            return Err("upstreams config must declare at least one upstream".to_string());
        }
        for (name, spec) in &config.upstreams {
            if spec.base_url.trim().is_empty() {
                return Err(format!("upstream '{name}' base_url must be non-empty"));
            }
            if let Some(fb) = &spec.fallback_upstream
                && !config.upstreams.contains_key(fb)
            {
                return Err(format!(
                    "upstream '{name}' references unknown fallback_upstream '{fb}'"
                ));
            }
        }
        if let Some(def) = &config.default_upstream
            && !config.upstreams.contains_key(def)
        {
            return Err(format!("default_upstream '{def}' is not defined"));
        }
        for (route, target) in &config.routes {
            if !config.upstreams.contains_key(target) {
                return Err(format!(
                    "route '{route}' references unknown upstream '{target}'"
                ));
            }
        }
        let breakers = config
            .upstreams
            .keys()
            .map(|k| (k.clone(), Mutex::new(BreakerState::new())))
            .collect();
        let cache = RwLock::new(ResponseCache::new(
            config.response_cache_capacity,
            config.response_cache_threshold,
        ));
        let client = crate::build_replication_client().map_err(|e| e.to_string())?;
        Ok(Self {
            config,
            breakers,
            cache,
            client,
        })
    }

    pub fn client(&self) -> &reqwest::Client {
        &self.client
    }

    pub fn resolve_chain(&self, route_name: &str) -> Vec<(String, UpstreamSpec)> {
        let mut chain = Vec::new();
        let Some(first) = self
            .config
            .routes
            .get(route_name)
            .or(self.config.default_upstream.as_ref())
        else {
            return chain;
        };
        let mut cursor = Some(first.as_str());
        while let Some(name) = cursor {
            if chain
                .iter()
                .any(|(seen, _): &(String, UpstreamSpec)| seen == name)
            {
                break;
            }
            let Some(spec) = self.config.upstreams.get(name) else {
                break;
            };
            chain.push((name.to_string(), spec.clone()));
            cursor = spec.fallback_upstream.as_deref();
        }
        chain
    }

    pub fn allow_upstream(&self, name: &str) -> bool {
        let Some(spec) = self.config.upstreams.get(name) else {
            return false;
        };
        let Some(breaker) = self.breakers.get(name) else {
            return true;
        };
        let cooldown = Duration::from_millis(spec.cooldown_ms.max(1));
        breaker
            .lock()
            .map(|g| g.allow_request(cooldown))
            .unwrap_or(true)
    }

    pub fn record_success(&self, name: &str) {
        if let Some(breaker) = self.breakers.get(name)
            && let Ok(mut g) = breaker.lock()
        {
            g.record_success();
        }
    }

    pub fn record_failure(&self, name: &str) {
        let threshold = self
            .config
            .upstreams
            .get(name)
            .map_or(3, |s| s.failure_threshold);
        if let Some(breaker) = self.breakers.get(name)
            && let Ok(mut g) = breaker.lock()
        {
            g.record_failure(threshold);
        }
    }

    pub fn lookup_exact(&self, tenant: Option<&str>, key: &str) -> Option<(String, u64)> {
        self.cache.read().ok()?.get_exact(tenant, key)
    }

    pub fn lookup_semantic(
        &self,
        tenant: Option<&str>,
        embedding: &[f32],
    ) -> Option<(String, u64)> {
        self.cache.read().ok()?.get_semantic(tenant, embedding)
    }

    pub fn store_response(
        &self,
        tenant: Option<String>,
        exact_key: String,
        embedding: Vec<f32>,
        body_json: String,
        est_tokens: u64,
    ) {
        if let Ok(mut guard) = self.cache.write() {
            guard.insert(tenant, exact_key, embedding, body_json, est_tokens);
        }
    }

    pub fn statuses(&self) -> Vec<UpstreamStatus> {
        let mut list: Vec<UpstreamStatus> = self
            .config
            .upstreams
            .iter()
            .map(|(name, spec)| {
                let cooldown = Duration::from_millis(spec.cooldown_ms.max(1));
                let (state, consecutive_failures, requests, errors) = self
                    .breakers
                    .get(name)
                    .and_then(|b| b.lock().ok())
                    .map(|g| {
                        (
                            g.current_state(cooldown),
                            g.consecutive_failures,
                            g.requests,
                            g.errors,
                        )
                    })
                    .unwrap_or((CircuitState::Closed, 0, 0, 0));
                UpstreamStatus {
                    name: name.clone(),
                    base_url: spec.base_url.clone(),
                    model: spec.model.clone(),
                    state,
                    consecutive_failures,
                    requests,
                    errors,
                    fallback_upstream: spec.fallback_upstream.clone(),
                }
            })
            .collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        list
    }
}

pub fn estimate_tokens(text: &str) -> u64 {
    ((text.len() as f64) / 4.0).ceil().max(1.0) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gateway() -> UpstreamGateway {
        let mut upstreams = HashMap::new();
        upstreams.insert(
            "primary".to_string(),
            UpstreamSpec {
                base_url: "http://127.0.0.1:9001".to_string(),
                model: Some("qwen2.5-7b".to_string()),
                api_key_env: None,
                timeout_ms: 1000,
                failure_threshold: 2,
                cooldown_ms: 50,
                fallback_upstream: Some("backup".to_string()),
            },
        );
        upstreams.insert(
            "backup".to_string(),
            UpstreamSpec {
                base_url: "http://127.0.0.1:9002".to_string(),
                model: Some("qwen2.5-3b".to_string()),
                api_key_env: None,
                timeout_ms: 1000,
                failure_threshold: 2,
                cooldown_ms: 50,
                fallback_upstream: None,
            },
        );
        let mut routes = HashMap::new();
        routes.insert("complex".to_string(), "primary".to_string());
        UpstreamGateway::new(UpstreamsConfig {
            default_upstream: Some("backup".to_string()),
            response_cache_capacity: 16,
            response_cache_threshold: 0.95,
            upstreams,
            routes,
        })
        .unwrap()
    }

    #[test]
    fn circuit_breaker_opens_after_threshold_and_recovers_after_cooldown() {
        let gw = sample_gateway();
        assert!(gw.allow_upstream("primary"));
        gw.record_failure("primary");
        assert!(gw.allow_upstream("primary"));
        gw.record_failure("primary");
        assert!(!gw.allow_upstream("primary"));

        std::thread::sleep(Duration::from_millis(60));
        assert!(gw.allow_upstream("primary"));
        gw.record_success("primary");
        let status = gw
            .statuses()
            .into_iter()
            .find(|s| s.name == "primary")
            .unwrap();
        assert_eq!(status.state, CircuitState::Closed);
        assert_eq!(status.consecutive_failures, 0);
    }

    #[test]
    fn response_cache_isolates_tenants_and_resolves_fallback_chain() {
        let gw = sample_gateway();
        gw.store_response(
            Some("tenant_a".to_string()),
            "hello".to_string(),
            vec![1.0, 0.0],
            r#"{"answer":"secret-a"}"#.to_string(),
            12,
        );
        assert!(gw.lookup_exact(Some("tenant_a"), "hello").is_some());
        assert!(gw.lookup_exact(Some("tenant_b"), "hello").is_none());
        assert!(
            gw.lookup_semantic(Some("tenant_a"), &[0.99, 0.01])
                .is_some()
        );
        assert!(
            gw.lookup_semantic(Some("tenant_b"), &[0.99, 0.01])
                .is_none()
        );

        let chain: Vec<String> = gw
            .resolve_chain("complex")
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(chain, vec!["primary", "backup"]);
    }
}

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use embedroute_core::l2_normalize_cpu;
use serde::{Deserialize, Serialize};
use thiserror::Error;

const INDEX_MAGIC: &[u8; 8] = b"EMRTIDX1";
const INDEX_MAGIC_V2: &[u8; 8] = b"EMRTIDX2";
const INDEX_MAGIC_V3: &[u8; 8] = b"EMRTIDX3";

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
    #[error("index io failed: {0}")]
    Io(#[from] std::io::Error),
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
    #[serde(default)]
    pub query_prefix: Option<String>,
    #[serde(default)]
    pub document_prefix: Option<String>,
    #[serde(default)]
    pub ivf_clusters: usize,
    #[serde(default)]
    pub ivf_nprobe: usize,
    #[serde(default)]
    pub hybrid_alpha: f32,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            fallback_route: "fallback".to_string(),
            exact_cache_capacity: 1024,
            normalize_cache_keys: true,
            query_prefix: None,
            document_prefix: None,
            ivf_clusters: 0,
            ivf_nprobe: 0,
            hybrid_alpha: 0.0,
        }
    }
}

fn apply_prefix<'a>(prefix: Option<&str>, text: &'a str) -> Cow<'a, str> {
    match prefix {
        Some(p) if !p.is_empty() => Cow::Owned(format!("{p}{text}")),
        _ => Cow::Borrowed(text),
    }
}

fn prepare_utterances<'a>(
    routes: &'a [RouteDefinition],
    document_prefix: Option<&str>,
) -> Result<(Vec<Cow<'a, str>>, Vec<usize>), RouterError> {
    if routes.is_empty() {
        return Err(RouterError::EmptyRoutes);
    }
    let mut utterance_texts = Vec::new();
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
            utterance_texts.push(apply_prefix(document_prefix, utterance));
            utterance_route_idx.push(route_idx);
        }
    }
    Ok((utterance_texts, utterance_route_idx))
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn hash_delimited(hash: u64, bytes: &[u8]) -> u64 {
    let h = fnv1a_update(hash, &(bytes.len() as u64).to_le_bytes());
    fnv1a_update(h, bytes)
}

fn route_manifest_fingerprint(
    model_tag: &str,
    dim: usize,
    routes: &[RouteDefinition],
    config: &RouterConfig,
) -> u64 {
    let mut h = 0xcbf29ce484222325_u64;
    h = hash_delimited(h, model_tag.as_bytes());
    h = fnv1a_update(h, &(dim as u64).to_le_bytes());
    h = hash_delimited(
        h,
        config.document_prefix.as_deref().unwrap_or("").as_bytes(),
    );
    h = fnv1a_update(h, &(routes.len() as u64).to_le_bytes());
    for route in routes {
        h = hash_delimited(h, route.name.as_bytes());
        h = fnv1a_update(h, &route.threshold.to_bits().to_le_bytes());
        h = fnv1a_update(h, &(route.utterances.len() as u64).to_le_bytes());
        for utterance in &route.utterances {
            h = hash_delimited(h, utterance.as_bytes());
        }
    }
    if config.ivf_clusters > 0 {
        h = fnv1a_update(h, &(config.ivf_clusters as u64).to_le_bytes());
    }
    if config.hybrid_alpha > 0.0 {
        h = fnv1a_update(h, &config.hybrid_alpha.to_bits().to_le_bytes());
    }
    h
}

fn tokenize_lexical(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 2 {
                terms.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 {
        terms.push(cur);
    }
    terms
}

#[derive(Debug, Clone)]
struct SparseIndex {
    idf: HashMap<String, f32>,
    doc_tfs: Vec<HashMap<String, f32>>,
    doc_lens: Vec<f32>,
    avgdl: f32,
}

impl SparseIndex {
    fn from_routes(routes: &[RouteDefinition]) -> Self {
        let mut docs_tokens = Vec::new();
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0_usize;

        for route in routes {
            for utt in &route.utterances {
                let toks = tokenize_lexical(utt);
                total_len += toks.len();
                let mut tf_map: HashMap<String, f32> = HashMap::new();
                for tok in toks {
                    *tf_map.entry(tok).or_insert(0.0) += 1.0;
                }
                for term in tf_map.keys() {
                    *df.entry(term.clone()).or_insert(0) += 1;
                }
                docs_tokens.push(tf_map);
            }
        }

        let n = docs_tokens.len().max(1) as f32;
        let avgdl = (total_len as f32 / n).max(1.0);
        let idf = df
            .into_iter()
            .map(|(term, count)| {
                let c = count as f32;
                let weight = (((n - c + 0.5) / (c + 0.5)) + 1.0).ln().max(0.0);
                (term, weight)
            })
            .collect();
        let doc_lens = docs_tokens
            .iter()
            .map(|m| m.values().sum::<f32>())
            .collect();

        Self {
            idf,
            doc_tfs: docs_tokens,
            doc_lens,
            avgdl,
        }
    }

    fn score_query(&self, query: &str) -> Vec<f32> {
        let q_terms = tokenize_lexical(query);
        if q_terms.is_empty() || self.doc_tfs.is_empty() {
            return vec![0.0; self.doc_tfs.len()];
        }
        let k1 = 1.5_f32;
        let b = 0.75_f32;
        let mut max_possible = 0.0_f32;
        let mut uniq_q: Vec<(&str, f32)> = Vec::new();
        for term in &q_terms {
            if let Some(&w) = self.idf.get(term)
                && !uniq_q.iter().any(|(t, _)| *t == term.as_str())
            {
                max_possible += w * (k1 + 1.0);
                uniq_q.push((term.as_str(), w));
            }
        }
        if max_possible <= 0.0 {
            return vec![0.0; self.doc_tfs.len()];
        }

        self.doc_tfs
            .iter()
            .zip(self.doc_lens.iter())
            .map(|(tf_map, &dl)| {
                let mut sum = 0.0_f32;
                let norm = k1 * (1.0 - b + b * (dl / self.avgdl));
                for &(term, idf_w) in &uniq_q {
                    if let Some(&tf) = tf_map.get(term) {
                        sum += idf_w * ((tf * (k1 + 1.0)) / (tf + norm));
                    }
                }
                (sum / max_possible).clamp(0.0, 1.0)
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
struct IvfIndex {
    centroids: Vec<f32>,
    num_clusters: usize,
    nprobe: usize,
    buckets: Vec<Vec<usize>>,
}

impl IvfIndex {
    fn build(
        matrix: &[f32],
        num_utt: usize,
        dim: usize,
        clusters: usize,
        nprobe: usize,
    ) -> Option<Self> {
        if clusters == 0 || num_utt <= clusters || dim == 0 {
            return None;
        }
        let k = clusters.min(num_utt);
        let probe = nprobe.clamp(1, k);
        let mut centroids = Vec::with_capacity(k * dim);
        for c in 0..k {
            let src_idx = (c * num_utt) / k;
            centroids.extend_from_slice(&matrix[src_idx * dim..(src_idx + 1) * dim]);
        }

        let mut assign = vec![0_usize; num_utt];
        for _iter in 0..8 {
            let mut sums = vec![0.0_f32; k * dim];
            let mut counts = vec![0_usize; k];
            for (u_idx, slot) in assign.iter_mut().enumerate() {
                let row = &matrix[u_idx * dim..(u_idx + 1) * dim];
                let mut best_c = 0_usize;
                let mut best_sim = f32::NEG_INFINITY;
                for c in 0..k {
                    let c_row = &centroids[c * dim..(c + 1) * dim];
                    let sim: f32 = row.iter().zip(c_row.iter()).map(|(a, b)| a * b).sum();
                    if sim > best_sim {
                        best_sim = sim;
                        best_c = c;
                    }
                }
                *slot = best_c;
                counts[best_c] += 1;
                let sum_slice = &mut sums[best_c * dim..(best_c + 1) * dim];
                for (dst, &val) in sum_slice.iter_mut().zip(row.iter()) {
                    *dst += val;
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    let norm = l2_normalize_cpu(&sums[c * dim..(c + 1) * dim]);
                    centroids[c * dim..(c + 1) * dim].copy_from_slice(&norm);
                }
            }
        }

        let mut buckets = vec![Vec::new(); k];
        for (u_idx, &c) in assign.iter().enumerate() {
            buckets[c].push(u_idx);
        }
        Some(Self {
            centroids,
            num_clusters: k,
            nprobe: probe,
            buckets,
        })
    }

    fn score_query(
        &self,
        matrix: &[f32],
        num_utt: usize,
        dim: usize,
        query_vec: &[f32],
    ) -> Vec<f32> {
        let mut cluster_scores: Vec<(usize, f32)> = (0..self.num_clusters)
            .map(|c| {
                let c_row = &self.centroids[c * dim..(c + 1) * dim];
                let sim: f32 = c_row.iter().zip(query_vec.iter()).map(|(a, b)| a * b).sum();
                (c, sim)
            })
            .collect();
        let probe = self.nprobe.min(self.num_clusters);
        if probe < cluster_scores.len() {
            cluster_scores.select_nth_unstable_by(probe - 1, |a, b| b.1.total_cmp(&a.1));
            cluster_scores.truncate(probe);
        }

        let mut scores = vec![f32::NEG_INFINITY; num_utt];
        for (c, _) in cluster_scores {
            for &u_idx in &self.buckets[c] {
                let row = &matrix[u_idx * dim..(u_idx + 1) * dim];
                let dot: f32 = row.iter().zip(query_vec.iter()).map(|(a, b)| a * b).sum();
                scores[u_idx] = dot;
            }
        }
        scores
    }
}

pub trait MatrixScorer: Send + Sync {
    fn score_queries(&self, queries: &[f32], num_queries: usize) -> Result<Vec<f32>, RouterError>;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RouteCandidate {
    pub route: String,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecision {
    pub matched: bool,
    pub route: String,
    pub score: f32,
    pub cache_hit: bool,
    pub latency_ms: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_k: Vec<RouteCandidate>,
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

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RouterStats {
    pub total_requests: u64,
    pub l1_hits: u64,
    pub l1_5_hits: u64,
    pub misses: u64,
    pub l1_entries: usize,
    pub l1_5_entries: usize,
}

struct SemanticCache {
    capacity: usize,
    threshold: f32,
    entries: VecDeque<(Vec<f32>, RouteDecision)>,
}

impl SemanticCache {
    fn disabled() -> Self {
        Self {
            capacity: 0,
            threshold: 1.0,
            entries: VecDeque::new(),
        }
    }

    fn new(capacity: usize, threshold: f32) -> Self {
        Self {
            capacity,
            threshold,
            entries: VecDeque::with_capacity(capacity.min(1024)),
        }
    }

    fn get(&self, query_vec: &[f32]) -> Option<RouteDecision> {
        if self.capacity == 0 || self.entries.is_empty() {
            return None;
        }
        let mut best_sim = self.threshold;
        let mut best_decision: Option<&RouteDecision> = None;
        for (vec, decision) in &self.entries {
            let sim: f32 = vec.iter().zip(query_vec.iter()).map(|(a, b)| a * b).sum();
            if sim >= best_sim {
                best_sim = sim;
                best_decision = Some(decision);
            }
        }
        best_decision.cloned()
    }

    fn insert(&mut self, query_vec: Vec<f32>, decision: RouteDecision) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((query_vec, decision));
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
    semantic_cache: RwLock<SemanticCache>,
    total_requests: AtomicU64,
    l1_hits: AtomicU64,
    l1_5_hits: AtomicU64,
    misses: AtomicU64,
    matrix_scorer: Option<Arc<dyn MatrixScorer>>,
    ivf: Option<IvfIndex>,
    sparse: Option<SparseIndex>,
    default_top_k: usize,
}

impl SemanticRouter {
    pub fn new(
        embedder: Arc<dyn TextEmbedder>,
        routes: Vec<RouteDefinition>,
        config: RouterConfig,
    ) -> Result<Self, RouterError> {
        let dim = embedder.dim();
        if dim == 0 {
            return Err(RouterError::EmbeddingDimMismatch {
                expected: 1,
                actual: 0,
            });
        }

        let (utterance_texts, utterance_route_idx) =
            prepare_utterances(&routes, config.document_prefix.as_deref())?;

        let utterance_refs: Vec<&str> = utterance_texts.iter().map(Cow::as_ref).collect();
        let embedded = embedder.embed_batch(&utterance_refs)?;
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

        Ok(Self::assemble(
            embedder,
            routes,
            utterance_matrix,
            utterance_route_idx,
            dim,
            config,
        ))
    }

    fn assemble(
        embedder: Arc<dyn TextEmbedder>,
        routes: Vec<RouteDefinition>,
        utterance_matrix: Vec<f32>,
        utterance_route_idx: Vec<usize>,
        dim: usize,
        config: RouterConfig,
    ) -> Self {
        let ivf = IvfIndex::build(
            &utterance_matrix,
            utterance_route_idx.len(),
            dim,
            config.ivf_clusters,
            config.ivf_nprobe.max(1),
        );
        Self::assemble_with_ivf(
            embedder,
            routes,
            utterance_matrix,
            utterance_route_idx,
            dim,
            config,
            ivf,
        )
    }

    fn assemble_with_ivf(
        embedder: Arc<dyn TextEmbedder>,
        routes: Vec<RouteDefinition>,
        utterance_matrix: Vec<f32>,
        utterance_route_idx: Vec<usize>,
        dim: usize,
        config: RouterConfig,
        ivf: Option<IvfIndex>,
    ) -> Self {
        let sparse = (config.hybrid_alpha > 0.0).then(|| SparseIndex::from_routes(&routes));
        Self {
            embedder,
            routes,
            utterance_matrix,
            utterance_route_idx,
            dim,
            cache: RwLock::new(ExactCache::new(config.exact_cache_capacity)),
            semantic_cache: RwLock::new(SemanticCache::disabled()),
            total_requests: AtomicU64::new(0),
            l1_hits: AtomicU64::new(0),
            l1_5_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            matrix_scorer: None,
            ivf,
            sparse,
            default_top_k: 0,
            config,
        }
    }

    pub fn save_index(&self, path: impl AsRef<Path>, model_tag: &str) -> Result<(), RouterError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let fingerprint =
            route_manifest_fingerprint(model_tag, self.dim, &self.routes, &self.config);
        let num_utt = self.utterance_route_idx.len();
        let mut buf = Vec::with_capacity(48 + num_utt * 4 + self.utterance_matrix.len() * 4);
        if self.config.hybrid_alpha > 0.0 {
            let num_clusters = self.ivf.as_ref().map_or(0, |i| i.num_clusters);
            let nprobe = self.ivf.as_ref().map_or(0, |i| i.nprobe);
            buf.extend_from_slice(INDEX_MAGIC_V3);
            buf.extend_from_slice(&fingerprint.to_le_bytes());
            buf.extend_from_slice(&(self.dim as u64).to_le_bytes());
            buf.extend_from_slice(&(num_utt as u64).to_le_bytes());
            buf.extend_from_slice(&(num_clusters as u64).to_le_bytes());
            buf.extend_from_slice(&(nprobe as u64).to_le_bytes());
            for &idx in &self.utterance_route_idx {
                buf.extend_from_slice(&(idx as u32).to_le_bytes());
            }
            for &val in &self.utterance_matrix {
                buf.extend_from_slice(&val.to_le_bytes());
            }
            if let Some(ivf) = &self.ivf {
                for &c in &ivf.centroids {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
                for bucket in &ivf.buckets {
                    buf.extend_from_slice(&(bucket.len() as u32).to_le_bytes());
                    for &u in bucket {
                        buf.extend_from_slice(&(u as u32).to_le_bytes());
                    }
                }
            }
        } else if let Some(ivf) = &self.ivf {
            buf.extend_from_slice(INDEX_MAGIC_V2);
            buf.extend_from_slice(&fingerprint.to_le_bytes());
            buf.extend_from_slice(&(self.dim as u64).to_le_bytes());
            buf.extend_from_slice(&(num_utt as u64).to_le_bytes());
            buf.extend_from_slice(&(ivf.num_clusters as u64).to_le_bytes());
            buf.extend_from_slice(&(ivf.nprobe as u64).to_le_bytes());
            for &idx in &self.utterance_route_idx {
                buf.extend_from_slice(&(idx as u32).to_le_bytes());
            }
            for &val in &self.utterance_matrix {
                buf.extend_from_slice(&val.to_le_bytes());
            }
            for &c in &ivf.centroids {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            for bucket in &ivf.buckets {
                buf.extend_from_slice(&(bucket.len() as u32).to_le_bytes());
                for &u in bucket {
                    buf.extend_from_slice(&(u as u32).to_le_bytes());
                }
            }
        } else {
            buf.extend_from_slice(INDEX_MAGIC);
            buf.extend_from_slice(&fingerprint.to_le_bytes());
            buf.extend_from_slice(&(self.dim as u64).to_le_bytes());
            buf.extend_from_slice(&(num_utt as u64).to_le_bytes());
            for &idx in &self.utterance_route_idx {
                buf.extend_from_slice(&(idx as u32).to_le_bytes());
            }
            for &val in &self.utterance_matrix {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
        std::fs::write(path, &buf)?;
        Ok(())
    }

    pub fn try_load_index(
        embedder: Arc<dyn TextEmbedder>,
        routes: &[RouteDefinition],
        config: &RouterConfig,
        path: impl AsRef<Path>,
        model_tag: &str,
    ) -> Option<Self> {
        let dim = embedder.dim();
        if dim == 0 {
            return None;
        }
        let (_, expected_route_idx) =
            prepare_utterances(routes, config.document_prefix.as_deref()).ok()?;
        let bytes = std::fs::read(path.as_ref()).ok()?;
        if bytes.len() < 32 {
            return None;
        }
        let is_v3 = &bytes[0..8] == INDEX_MAGIC_V3;
        let is_v2 = &bytes[0..8] == INDEX_MAGIC_V2;
        if !is_v3 && !is_v2 && &bytes[0..8] != INDEX_MAGIC {
            return None;
        }
        if is_v2 && config.ivf_clusters == 0 {
            return None;
        }
        if !is_v2
            && !is_v3
            && config.ivf_clusters > 0
            && expected_route_idx.len() > config.ivf_clusters
        {
            return None;
        }
        let has_ivf_header = is_v2 || is_v3;
        let header_len = if has_ivf_header { 48 } else { 32 };
        if bytes.len() < header_len {
            return None;
        }
        let saved_fp = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
        let saved_dim = u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize;
        let saved_utt = u64::from_le_bytes(bytes[24..32].try_into().ok()?) as usize;
        let expected_fp = route_manifest_fingerprint(model_tag, dim, routes, config);
        if saved_fp != expected_fp || saved_dim != dim || saved_utt != expected_route_idx.len() {
            return None;
        }

        let mut offset = header_len;
        let base_bytes = header_len
            .checked_add(saved_utt.checked_mul(4)?)?
            .checked_add(saved_utt.checked_mul(dim)?.checked_mul(4)?)?;
        if bytes.len() < base_bytes || (!has_ivf_header && bytes.len() != base_bytes) {
            return None;
        }
        for &expected_idx in &expected_route_idx {
            let idx = u32::from_le_bytes(bytes[offset..offset + 4].try_into().ok()?) as usize;
            if idx != expected_idx {
                return None;
            }
            offset += 4;
        }
        let mut matrix = Vec::with_capacity(saved_utt * dim);
        for _ in 0..(saved_utt * dim) {
            let val = f32::from_le_bytes(bytes[offset..offset + 4].try_into().ok()?);
            if !val.is_finite() {
                return None;
            }
            matrix.push(val);
            offset += 4;
        }

        let ivf = if has_ivf_header {
            let num_clusters = u64::from_le_bytes(bytes[32..40].try_into().ok()?) as usize;
            let saved_nprobe = u64::from_le_bytes(bytes[40..48].try_into().ok()?) as usize;
            if num_clusters == 0 {
                if offset != bytes.len() {
                    return None;
                }
                None
            } else {
                let centroid_elems = num_clusters.checked_mul(dim)?;
                let centroid_bytes = centroid_elems.checked_mul(4)?;
                if offset + centroid_bytes > bytes.len() {
                    return None;
                }
                let mut centroids = Vec::with_capacity(centroid_elems);
                for _ in 0..centroid_elems {
                    let v = f32::from_le_bytes(bytes[offset..offset + 4].try_into().ok()?);
                    if !v.is_finite() {
                        return None;
                    }
                    centroids.push(v);
                    offset += 4;
                }
                let mut buckets = Vec::with_capacity(num_clusters);
                for _ in 0..num_clusters {
                    if offset + 4 > bytes.len() {
                        return None;
                    }
                    let blen =
                        u32::from_le_bytes(bytes[offset..offset + 4].try_into().ok()?) as usize;
                    offset += 4;
                    if offset + blen * 4 > bytes.len() {
                        return None;
                    }
                    let mut bucket = Vec::with_capacity(blen);
                    for _ in 0..blen {
                        let u =
                            u32::from_le_bytes(bytes[offset..offset + 4].try_into().ok()?) as usize;
                        if u >= saved_utt {
                            return None;
                        }
                        bucket.push(u);
                        offset += 4;
                    }
                    buckets.push(bucket);
                }
                if offset != bytes.len() {
                    return None;
                }
                let probe = config.ivf_nprobe.max(saved_nprobe).clamp(1, num_clusters);
                Some(IvfIndex {
                    centroids,
                    num_clusters,
                    nprobe: probe,
                    buckets,
                })
            }
        } else {
            None
        };

        tracing::info!(
            routes = routes.len(),
            utterances = saved_utt,
            dim,
            ivf_clusters = ivf.as_ref().map_or(0, |i| i.num_clusters),
            "loaded persistent semantic route index"
        );
        Some(Self::assemble_with_ivf(
            embedder,
            routes.to_vec(),
            matrix,
            expected_route_idx,
            dim,
            config.clone(),
            ivf,
        ))
    }

    pub fn from_index_or_build(
        embedder: Arc<dyn TextEmbedder>,
        routes: Vec<RouteDefinition>,
        config: RouterConfig,
        index_path: Option<&Path>,
        model_tag: &str,
    ) -> Result<(Self, bool), RouterError> {
        if let Some(path) = index_path
            && let Some(cached) =
                Self::try_load_index(embedder.clone(), &routes, &config, path, model_tag)
        {
            return Ok((cached, true));
        }
        let router = Self::new(embedder, routes, config)?;
        if let Some(path) = index_path {
            router.save_index(path, model_tag)?;
        }
        Ok((router, false))
    }

    pub fn with_matrix_scorer(mut self, scorer: Arc<dyn MatrixScorer>) -> Self {
        self.matrix_scorer = Some(scorer);
        self
    }

    pub fn with_default_top_k(mut self, top_k: usize) -> Self {
        self.default_top_k = top_k;
        self
    }

    pub fn with_hybrid_alpha(mut self, alpha: f32) -> Self {
        let clamped = alpha.clamp(0.0, 1.0);
        self.config.hybrid_alpha = clamped;
        self.sparse = (clamped > 0.0).then(|| SparseIndex::from_routes(&self.routes));
        self
    }

    pub fn with_ivf(mut self, clusters: usize, nprobe: usize) -> Self {
        self.config.ivf_clusters = clusters;
        self.config.ivf_nprobe = nprobe;
        self.ivf = IvfIndex::build(
            &self.utterance_matrix,
            self.utterance_route_idx.len(),
            self.dim,
            clusters,
            nprobe.max(1),
        );
        self
    }

    pub fn ivf_cluster_count(&self) -> usize {
        self.ivf.as_ref().map_or(0, |i| i.num_clusters)
    }

    pub fn utterance_matrix(&self) -> &[f32] {
        &self.utterance_matrix
    }

    pub fn num_utterances(&self) -> usize {
        self.utterance_route_idx.len()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn with_semantic_cache(self, capacity: usize, threshold: f32) -> Result<Self, RouterError> {
        if !threshold.is_finite() || !(-1.0..=1.0).contains(&threshold) {
            return Err(RouterError::InvalidThreshold {
                name: "semantic_cache".to_string(),
                threshold,
            });
        }
        {
            let mut guard = self
                .semantic_cache
                .write()
                .map_err(|_| RouterError::CachePoisoned)?;
            *guard = SemanticCache::new(capacity, threshold);
        }
        Ok(self)
    }

    pub fn stats(&self) -> Result<RouterStats, RouterError> {
        let l1_entries = self
            .cache
            .read()
            .map_err(|_| RouterError::CachePoisoned)?
            .entries
            .len();
        let l1_5_entries = self
            .semantic_cache
            .read()
            .map_err(|_| RouterError::CachePoisoned)?
            .entries
            .len();
        Ok(RouterStats {
            total_requests: self.total_requests.load(Ordering::Relaxed),
            l1_hits: self.l1_hits.load(Ordering::Relaxed),
            l1_5_hits: self.l1_5_hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            l1_entries,
            l1_5_entries,
        })
    }

    fn cache_key(&self, query: &str) -> String {
        if self.config.normalize_cache_keys {
            query.trim().to_ascii_lowercase()
        } else {
            query.to_string()
        }
    }

    fn decision_from_utterance_scores(
        &self,
        utterance_scores: &[f32],
        top_k: usize,
        elapsed_ms: f64,
    ) -> RouteDecision {
        let mut route_max = vec![f32::NEG_INFINITY; self.routes.len()];
        for (&route_idx, &score) in self.utterance_route_idx.iter().zip(utterance_scores.iter()) {
            if score > route_max[route_idx] {
                route_max[route_idx] = score;
            }
        }

        let mut best_route_idx = 0_usize;
        let mut best_score = f32::NEG_INFINITY;
        for (idx, &score) in route_max.iter().enumerate() {
            if score > best_score {
                best_score = score;
                best_route_idx = idx;
            }
        }

        let candidate = &self.routes[best_route_idx];
        let matched = best_score >= candidate.threshold;
        let route_name = if matched {
            candidate.name.clone()
        } else {
            self.config.fallback_route.clone()
        };

        let top_candidates = if top_k > 0 {
            let mut ranked: Vec<(usize, f32)> = route_max.into_iter().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            ranked
                .into_iter()
                .take(top_k)
                .map(|(idx, score)| RouteCandidate {
                    route: self.routes[idx].name.clone(),
                    score,
                })
                .collect()
        } else {
            Vec::new()
        };

        RouteDecision {
            matched,
            route: route_name,
            score: best_score,
            cache_hit: false,
            latency_ms: elapsed_ms,
            top_k: top_candidates,
        }
    }

    fn cpu_utterance_scores(&self, query_vec: &[f32]) -> Vec<f32> {
        let mut scores = Vec::with_capacity(self.utterance_route_idx.len());
        for u_idx in 0..self.utterance_route_idx.len() {
            let row = &self.utterance_matrix[u_idx * self.dim..(u_idx + 1) * self.dim];
            let dot: f32 = row.iter().zip(query_vec.iter()).map(|(a, b)| a * b).sum();
            scores.push(dot);
        }
        scores
    }

    pub fn route(&self, query: &str) -> Result<RouteDecision, RouterError> {
        self.route_with_top_k(query, self.default_top_k)
    }

    pub fn route_with_top_k(
        &self,
        query: &str,
        top_k: usize,
    ) -> Result<RouteDecision, RouterError> {
        self.route_batch_with_top_k(&[query], top_k)?
            .into_iter()
            .next()
            .ok_or_else(|| RouterError::EmbedFailed("empty route batch result".to_string()))
    }

    pub fn route_batch(&self, queries: &[&str]) -> Result<Vec<RouteDecision>, RouterError> {
        self.route_batch_with_top_k(queries, self.default_top_k)
    }

    pub fn route_batch_with_top_k(
        &self,
        queries: &[&str],
        top_k: usize,
    ) -> Result<Vec<RouteDecision>, RouterError> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let effective_top_k = top_k.min(self.routes.len());
        let start = Instant::now();
        self.total_requests
            .fetch_add(queries.len() as u64, Ordering::Relaxed);

        let keys: Vec<String> = queries.iter().map(|q| self.cache_key(q)).collect();
        let mut out: Vec<Option<RouteDecision>> = vec![None; queries.len()];
        let mut miss_indices = Vec::new();
        let mut miss_queries = Vec::new();

        {
            let guard = self.cache.read().map_err(|_| RouterError::CachePoisoned)?;
            for (idx, key) in keys.iter().enumerate() {
                if let Some(mut cached) = guard.get(key)
                    && cached.top_k.len() >= effective_top_k
                {
                    if effective_top_k < cached.top_k.len() {
                        cached.top_k.truncate(effective_top_k);
                    }
                    cached.cache_hit = true;
                    cached.latency_ms = start.elapsed().as_secs_f64() * 1000.0;
                    out[idx] = Some(cached);
                    self.l1_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    miss_indices.push(idx);
                    miss_queries.push(queries[idx]);
                }
            }
        }

        if miss_queries.is_empty() {
            return Ok(out.into_iter().flatten().collect());
        }

        let prefixed_queries: Vec<Cow<'_, str>> = miss_queries
            .iter()
            .map(|q| apply_prefix(self.config.query_prefix.as_deref(), q))
            .collect();
        let query_refs: Vec<&str> = prefixed_queries.iter().map(Cow::as_ref).collect();
        let embedded = self.embedder.embed_batch(&query_refs)?;
        if embedded.len() != miss_queries.len() {
            return Err(RouterError::EmbedFailed(format!(
                "batch embed returned {} vectors for {} queries",
                embedded.len(),
                miss_queries.len()
            )));
        }

        let mut new_exact = Vec::new();
        let mut new_semantic = Vec::new();
        let mut l2_indices = Vec::new();
        let mut l2_vecs = Vec::new();

        {
            let sem_guard = self
                .semantic_cache
                .read()
                .map_err(|_| RouterError::CachePoisoned)?;

            for (idx_in_miss, (orig_idx, raw)) in miss_indices.into_iter().zip(embedded).enumerate()
            {
                if raw.len() != self.dim {
                    return Err(RouterError::EmbeddingDimMismatch {
                        expected: self.dim,
                        actual: raw.len(),
                    });
                }
                let query_vec = l2_normalize_cpu(&raw);
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;

                if let Some(mut cached) = sem_guard.get(&query_vec)
                    && cached.top_k.len() >= effective_top_k
                {
                    if effective_top_k < cached.top_k.len() {
                        cached.top_k.truncate(effective_top_k);
                    }
                    self.l1_5_hits.fetch_add(1, Ordering::Relaxed);
                    cached.cache_hit = true;
                    cached.latency_ms = elapsed;
                    new_exact.push((keys[orig_idx].clone(), cached.clone()));
                    out[orig_idx] = Some(cached);
                } else {
                    self.misses.fetch_add(1, Ordering::Relaxed);
                    l2_indices.push(orig_idx);
                    l2_vecs.push((miss_queries[idx_in_miss], query_vec));
                }
            }
        }

        if !l2_indices.is_empty() {
            let num_utt = self.utterance_route_idx.len();
            let batch_scores = if let Some(ivf) = &self.ivf {
                let mut flat = Vec::with_capacity(l2_vecs.len() * num_utt);
                for (_, v) in &l2_vecs {
                    flat.extend(ivf.score_query(&self.utterance_matrix, num_utt, self.dim, v));
                }
                flat
            } else if let Some(scorer) = &self.matrix_scorer {
                let mut flat = Vec::with_capacity(l2_vecs.len() * self.dim);
                for (_, v) in &l2_vecs {
                    flat.extend_from_slice(v);
                }
                scorer.score_queries(&flat, l2_vecs.len())?
            } else {
                let mut flat = Vec::with_capacity(l2_vecs.len() * num_utt);
                for (_, v) in &l2_vecs {
                    flat.extend(self.cpu_utterance_scores(v));
                }
                flat
            };

            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            let alpha = self.config.hybrid_alpha.clamp(0.0, 1.0);
            for (pos, (orig_idx, (raw_query, query_vec))) in
                l2_indices.into_iter().zip(l2_vecs).enumerate()
            {
                let row = &batch_scores[pos * num_utt..(pos + 1) * num_utt];
                let blended_owned: Vec<f32>;
                let final_row = if let Some(sparse) = &self.sparse
                    && alpha > 0.0
                {
                    let sp = sparse.score_query(raw_query);
                    blended_owned = row
                        .iter()
                        .zip(sp.iter())
                        .map(|(&dense, &lexical)| {
                            if dense.is_finite() {
                                (1.0 - alpha) * dense + alpha * lexical
                            } else {
                                alpha * lexical
                            }
                        })
                        .collect();
                    blended_owned.as_slice()
                } else {
                    row
                };
                let fresh =
                    self.decision_from_utterance_scores(final_row, effective_top_k, elapsed);
                new_exact.push((keys[orig_idx].clone(), fresh.clone()));
                new_semantic.push((query_vec, fresh.clone()));
                out[orig_idx] = Some(fresh);
            }
        }

        if !new_exact.is_empty() {
            let mut guard = self.cache.write().map_err(|_| RouterError::CachePoisoned)?;
            for (k, d) in new_exact {
                guard.insert(k, d);
            }
        }
        if !new_semantic.is_empty() {
            let mut sem_guard = self
                .semantic_cache
                .write()
                .map_err(|_| RouterError::CachePoisoned)?;
            for (v, d) in new_semantic {
                sem_guard.insert(v, d);
            }
        }

        Ok(out.into_iter().flatten().collect())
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

    #[test]
    fn route_batch_partitions_l1_hits_from_single_embed_batch() {
        struct CountingBatchEmbedder {
            batches: AtomicUsize,
            items: AtomicUsize,
        }

        impl TextEmbedder for CountingBatchEmbedder {
            fn dim(&self) -> usize {
                2
            }

            fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
                if text.contains("invoice") {
                    Ok(vec![1.0, 0.0])
                } else if text.contains("shader") {
                    Ok(vec![0.0, 1.0])
                } else {
                    Ok(vec![0.7, 0.7])
                }
            }

            fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, RouterError> {
                self.batches.fetch_add(1, Ordering::SeqCst);
                self.items.fetch_add(texts.len(), Ordering::SeqCst);
                texts.iter().map(|t| self.embed(t)).collect()
            }
        }

        let embedder = Arc::new(CountingBatchEmbedder {
            batches: AtomicUsize::new(0),
            items: AtomicUsize::new(0),
        });
        let routes = vec![
            RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["invoice".to_string()],
                threshold: 0.9,
            },
            RouteDefinition {
                name: "compute".to_string(),
                utterances: vec!["shader".to_string()],
                threshold: 0.9,
            },
        ];
        let router =
            SemanticRouter::new(embedder.clone(), routes, RouterConfig::default()).unwrap();
        let _ = router.route("invoice").unwrap();
        let init_and_warm_batches = embedder.batches.load(Ordering::SeqCst);
        let init_and_warm_items = embedder.items.load(Ordering::SeqCst);

        let batch = router
            .route_batch(&["invoice", "compile shader", "invoice"])
            .unwrap();
        assert_eq!(batch.len(), 3);
        assert!(batch[0].cache_hit);
        assert_eq!(batch[0].route, "billing");
        assert!(!batch[1].cache_hit);
        assert_eq!(batch[1].route, "compute");
        assert!(batch[2].cache_hit);
        assert_eq!(batch[2].route, "billing");

        assert_eq!(
            embedder.batches.load(Ordering::SeqCst),
            init_and_warm_batches + 1
        );
        assert_eq!(
            embedder.items.load(Ordering::SeqCst),
            init_and_warm_items + 1
        );

        let stats = router.stats().unwrap();
        assert_eq!(stats.total_requests, 4);
        assert_eq!(stats.l1_hits, 2);
        assert_eq!(stats.misses, 2);
    }

    #[test]
    fn semantic_l1_5_cache_hits_near_duplicate_embeddings() {
        let embedder = Arc::new(KeywordEmbedder::new());
        let routes = vec![
            RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["invoice".to_string()],
                threshold: 0.8,
            },
            RouteDefinition {
                name: "compute".to_string(),
                utterances: vec!["shader".to_string()],
                threshold: 0.8,
            },
        ];
        let router = SemanticRouter::new(embedder, routes, RouterConfig::default())
            .unwrap()
            .with_semantic_cache(16, 0.99)
            .unwrap();

        let first = router.route("invoice payment").unwrap();
        assert!(!first.cache_hit);
        assert_eq!(first.route, "billing");

        let second = router.route("another billing statement").unwrap();
        assert!(second.cache_hit);
        assert_eq!(second.route, "billing");

        let stats = router.stats().unwrap();
        assert_eq!(stats.l1_5_hits, 1);
    }

    #[test]
    fn router_computes_top_k_candidates_via_custom_matrix_scorer() {
        struct MockScorer {
            calls: AtomicUsize,
            dim: usize,
            utterances: Vec<f32>,
            num_utterances: usize,
        }

        impl MatrixScorer for MockScorer {
            fn score_queries(
                &self,
                queries: &[f32],
                num_queries: usize,
            ) -> Result<Vec<f32>, RouterError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let mut scores = Vec::with_capacity(num_queries * self.num_utterances);
                for q in 0..num_queries {
                    let qr = &queries[q * self.dim..(q + 1) * self.dim];
                    for u in 0..self.num_utterances {
                        let ur = &self.utterances[u * self.dim..(u + 1) * self.dim];
                        scores.push(qr.iter().zip(ur.iter()).map(|(a, b)| a * b).sum());
                    }
                }
                Ok(scores)
            }
        }

        let embedder = Arc::new(KeywordEmbedder::new());
        let routes = vec![
            RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["invoice".to_string()],
                threshold: 0.7,
            },
            RouteDefinition {
                name: "compute".to_string(),
                utterances: vec!["shader".to_string()],
                threshold: 0.7,
            },
        ];
        let base = SemanticRouter::new(embedder, routes, RouterConfig::default()).unwrap();
        let scorer = Arc::new(MockScorer {
            calls: AtomicUsize::new(0),
            dim: base.dim(),
            utterances: base.utterance_matrix().to_vec(),
            num_utterances: base.num_utterances(),
        });
        let router = base.with_matrix_scorer(scorer.clone());

        let decision = router.route_with_top_k("invoice statement", 2).unwrap();
        assert_eq!(decision.route, "billing");
        assert_eq!(decision.top_k.len(), 2);
        assert_eq!(decision.top_k[0].route, "billing");
        assert!(decision.top_k[0].score >= decision.top_k[1].score);
        assert_eq!(scorer.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn query_and_document_prefixes_apply_on_init_and_miss_without_polluting_cache_key() {
        use std::sync::Mutex;

        struct RecordingEmbedder {
            seen: Mutex<Vec<String>>,
        }

        impl TextEmbedder for RecordingEmbedder {
            fn dim(&self) -> usize {
                2
            }

            fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
                self.seen.lock().unwrap().push(text.to_string());
                if text.contains("invoice") {
                    Ok(vec![1.0, 0.0])
                } else {
                    Ok(vec![0.0, 1.0])
                }
            }
        }

        let embedder = Arc::new(RecordingEmbedder {
            seen: Mutex::new(Vec::new()),
        });
        let routes = vec![RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["invoice".to_string()],
            threshold: 0.9,
        }];
        let cfg = RouterConfig {
            query_prefix: Some("search_query: ".to_string()),
            document_prefix: Some("search_document: ".to_string()),
            ..Default::default()
        };
        let router = SemanticRouter::new(embedder.clone(), routes, cfg).unwrap();

        let first = router.route("invoice").unwrap();
        assert!(first.matched);
        assert!(!first.cache_hit);
        let second = router.route("invoice").unwrap();
        assert!(second.cache_hit);

        let recorded = embedder.seen.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                "search_document: invoice".to_string(),
                "search_query: invoice".to_string(),
            ]
        );
    }

    #[test]
    fn route_index_saves_reloads_without_embedding_and_invalidates_on_change() {
        struct CountingKeyword {
            calls: AtomicUsize,
        }

        impl TextEmbedder for CountingKeyword {
            fn dim(&self) -> usize {
                2
            }

            fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if text.contains("invoice") {
                    Ok(vec![1.0, 0.0])
                } else {
                    Ok(vec![0.0, 1.0])
                }
            }
        }

        let dir = std::env::temp_dir().join(format!("embedroute_idx_test_{}", std::process::id()));
        let idx_path = dir.join("routes.idx");
        let _ = std::fs::remove_file(&idx_path);

        let routes = vec![RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["invoice".to_string()],
            threshold: 0.9,
        }];
        let first_embedder = Arc::new(CountingKeyword {
            calls: AtomicUsize::new(0),
        });
        let (r1, hit1) = SemanticRouter::from_index_or_build(
            first_embedder.clone(),
            routes.clone(),
            RouterConfig::default(),
            Some(&idx_path),
            "bge-small",
        )
        .unwrap();
        assert!(!hit1);
        assert_eq!(first_embedder.calls.load(Ordering::SeqCst), 1);
        assert_eq!(r1.num_utterances(), 1);

        let warm_embedder = Arc::new(CountingKeyword {
            calls: AtomicUsize::new(0),
        });
        let (r2, hit2) = SemanticRouter::from_index_or_build(
            warm_embedder.clone(),
            routes.clone(),
            RouterConfig::default(),
            Some(&idx_path),
            "bge-small",
        )
        .unwrap();
        assert!(hit2);
        assert_eq!(warm_embedder.calls.load(Ordering::SeqCst), 0);
        assert_eq!(r2.utterance_matrix(), r1.utterance_matrix());

        let stale_embedder = Arc::new(CountingKeyword {
            calls: AtomicUsize::new(0),
        });
        let (r3, hit3) = SemanticRouter::from_index_or_build(
            stale_embedder.clone(),
            vec![RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["invoice".to_string(), "receipt".to_string()],
                threshold: 0.9,
            }],
            RouterConfig::default(),
            Some(&idx_path),
            "bge-small",
        )
        .unwrap();
        assert!(!hit3);
        assert_eq!(stale_embedder.calls.load(Ordering::SeqCst), 2);
        assert_eq!(r3.num_utterances(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ivf_clustered_index_routes_accurately_and_persists_emrtidx2() {
        struct SyntheticBank;
        impl TextEmbedder for SyntheticBank {
            fn dim(&self) -> usize {
                16
            }
            fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
                let cluster: usize = text
                    .split('_')
                    .nth(1)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let mut v = vec![0.02_f32; 16];
                v[cluster % 16] = 1.0;
                Ok(v)
            }
        }

        let routes: Vec<RouteDefinition> = (0..16)
            .map(|c| RouteDefinition {
                name: format!("cluster_{c}"),
                utterances: (0..40).map(|u| format!("utt_{c}_{u}")).collect(),
                threshold: 0.7,
            })
            .collect();
        let cfg = RouterConfig {
            ivf_clusters: 16,
            ivf_nprobe: 2,
            exact_cache_capacity: 0,
            ..Default::default()
        };
        let dir = std::env::temp_dir().join(format!("embedroute_ivf_test_{}", std::process::id()));
        let idx_path = dir.join("ivf.idx");
        let _ = std::fs::remove_file(&idx_path);

        let (router, cached) = SemanticRouter::from_index_or_build(
            Arc::new(SyntheticBank),
            routes.clone(),
            cfg.clone(),
            Some(&idx_path),
            "synth",
        )
        .unwrap();
        assert!(!cached);
        assert_eq!(router.ivf_cluster_count(), 16);

        for c in [0_usize, 5, 11, 15] {
            let decision = router.route(&format!("query_{c}_test")).unwrap();
            assert!(decision.matched);
            assert_eq!(decision.route, format!("cluster_{c}"));
        }

        let (reloaded, hit) = SemanticRouter::from_index_or_build(
            Arc::new(SyntheticBank),
            routes,
            cfg,
            Some(&idx_path),
            "synth",
        )
        .unwrap();
        assert!(hit);
        assert_eq!(reloaded.ivf_cluster_count(), 16);
        let dec = reloaded.route("query_11_test").unwrap();
        assert_eq!(dec.route, "cluster_11");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hybrid_dense_sparse_routing_rescues_lexical_matches_and_persists_emrtidx3() {
        let embedder = Arc::new(KeywordEmbedder::new());
        let routes = vec![
            RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["refund invoice discrepancy".to_string()],
                threshold: 0.4,
            },
            RouteDefinition {
                name: "ops".to_string(),
                utterances: vec!["restart kubernetes pod".to_string()],
                threshold: 0.4,
            },
        ];
        let cfg = RouterConfig {
            hybrid_alpha: 0.5,
            exact_cache_capacity: 0,
            ..Default::default()
        };
        let dir =
            std::env::temp_dir().join(format!("embedroute_hybrid_test_{}", std::process::id()));
        let idx_path = dir.join("hybrid.idx");
        let _ = std::fs::remove_file(&idx_path);

        let (router, cached) = SemanticRouter::from_index_or_build(
            embedder.clone(),
            routes.clone(),
            cfg.clone(),
            Some(&idx_path),
            "kw",
        )
        .unwrap();
        assert!(!cached);
        let bytes = std::fs::read(&idx_path).unwrap();
        assert_eq!(&bytes[0..8], INDEX_MAGIC_V3);

        let dec = router.route("kubernetes pod crash").unwrap();
        assert!(dec.matched);
        assert_eq!(dec.route, "ops");

        let (reloaded, hit) =
            SemanticRouter::from_index_or_build(embedder, routes, cfg, Some(&idx_path), "kw")
                .unwrap();
        assert!(hit);
        let dec2 = reloaded.route("kubernetes pod crash").unwrap();
        assert_eq!(dec2.route, "ops");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn l1_cache_hits_when_top_k_exceeds_route_count() {
        let (router, embedder) = build_router();
        let after_init = embedder.call_count();

        let first = router.route_with_top_k("check my invoice", 10).unwrap();
        assert!(!first.cache_hit);
        assert_eq!(embedder.call_count(), after_init + 1);

        let second = router.route_with_top_k("check my invoice", 10).unwrap();
        assert!(second.cache_hit);
        assert_eq!(second.route, "billing");
        assert_eq!(embedder.call_count(), after_init + 1);
    }
}

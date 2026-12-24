use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use embedroute_core::l2_normalize_cpu;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod eval;
pub use eval::{
    RetrievalCorpus, RetrievalDocument, RetrievalEvalOutput, RetrievalMode,
    RetrievalQualityMetrics, RetrievalQuery, default_retrieval_corpus, evaluate_ranked_lists,
    evaluate_retrieval_corpus, ndcg_at_k, process_rss_bytes, recall_at_k, reciprocal_rank,
};
pub mod wal;
pub use wal::{PersistenceFaultHook, PersistenceFaultPoint, RouteWal, crc32, wal_path_for};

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
    #[error("invalid route state snapshot: {0}")]
    InvalidState(String),
}

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    match write_atomic_with_fault_hook(path, bytes, None) {
        Ok(()) => Ok(()),
        Err(RouterError::Io(err)) => Err(err),
        Err(other) => Err(std::io::Error::other(other)),
    }
}

fn write_atomic_with_fault_hook(
    path: &Path,
    bytes: &[u8],
    fault_hook: Option<&PersistenceFaultHook>,
) -> Result<(), RouterError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| Cow::Borrowed("index"));
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!("{file_name}.{}.{seq}.tmp", std::process::id());
    let tmp_path = path.with_file_name(tmp_name);
    let write_res = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    if let Some(hook) = fault_hook {
        hook(PersistenceFaultPoint::AfterSnapshotTempWrite)?;
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    if let Some(hook) = fault_hook {
        hook(PersistenceFaultPoint::AfterSnapshotRenameBeforeAck)?;
    }
    Ok(())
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
    df: HashMap<String, usize>,
    idf: HashMap<String, f32>,
    postings: HashMap<String, Vec<usize>>,
    doc_tfs: Vec<HashMap<String, f32>>,
    doc_lens: Vec<f32>,
    doc_active: Vec<bool>,
    active_docs: usize,
    total_len: usize,
    avgdl: f32,
}

impl SparseIndex {
    fn empty() -> Self {
        Self {
            df: HashMap::new(),
            idf: HashMap::new(),
            postings: HashMap::new(),
            doc_tfs: Vec::new(),
            doc_lens: Vec::new(),
            doc_active: Vec::new(),
            active_docs: 0,
            total_len: 0,
            avgdl: 1.0,
        }
    }

    fn from_routes(routes: &[RouteDefinition]) -> Self {
        let mut idx = Self::empty();
        let mut slot = 0_usize;
        for route in routes {
            for utt in &route.utterances {
                idx.set_slot(slot, utt);
                slot += 1;
            }
        }
        idx.recompute_stats();
        idx
    }

    fn set_slot(&mut self, slot: usize, text: &str) {
        if slot < self.doc_active.len() && self.doc_active[slot] {
            self.remove_slot(slot);
        }
        while self.doc_tfs.len() <= slot {
            self.doc_tfs.push(HashMap::new());
            self.doc_lens.push(0.0);
            self.doc_active.push(false);
        }
        let toks = tokenize_lexical(text);
        let doc_len = toks.len();
        self.total_len += doc_len;
        let mut tf_map: HashMap<String, f32> = HashMap::new();
        for tok in toks {
            *tf_map.entry(tok).or_insert(0.0) += 1.0;
        }
        for term in tf_map.keys() {
            *self.df.entry(term.clone()).or_insert(0) += 1;
            self.postings.entry(term.clone()).or_default().push(slot);
        }
        self.doc_tfs[slot] = tf_map;
        self.doc_lens[slot] = doc_len as f32;
        self.doc_active[slot] = true;
        self.active_docs += 1;
    }

    fn remove_slot(&mut self, slot: usize) {
        if slot >= self.doc_active.len() || !self.doc_active[slot] {
            return;
        }
        self.doc_active[slot] = false;
        self.active_docs = self.active_docs.saturating_sub(1);
        let old_tf = std::mem::take(&mut self.doc_tfs[slot]);
        let old_len: usize = old_tf.values().map(|&v| v.round() as usize).sum();
        self.total_len = self.total_len.saturating_sub(old_len);
        self.doc_lens[slot] = 0.0;
        for term in old_tf.keys() {
            let remove_term = if let Some(count) = self.df.get_mut(term) {
                *count = count.saturating_sub(1);
                *count == 0
            } else {
                false
            };
            if remove_term {
                self.df.remove(term);
                self.idf.remove(term);
                self.postings.remove(term);
            } else if let Some(slots) = self.postings.get_mut(term)
                && let Some(pos) = slots.iter().position(|&s| s == slot)
            {
                slots.swap_remove(pos);
            }
        }
    }

    fn recompute_stats(&mut self) {
        let n = self.active_docs.max(1) as f32;
        self.avgdl = (self.total_len as f32 / n).max(1.0);
        self.idf.clear();
        self.idf.reserve(self.df.len());
        for (term, &count) in &self.df {
            let c = count as f32;
            let weight = (((n - c + 0.5) / (c + 0.5)) + 1.0).ln().max(0.0);
            self.idf.insert(term.clone(), weight);
        }
    }

    fn score_query(&self, query: &str) -> Vec<f32> {
        let mut scores = vec![0.0_f32; self.doc_tfs.len()];
        let q_terms = tokenize_lexical(query);
        if q_terms.is_empty() || self.active_docs == 0 {
            return scores;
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
            return scores;
        }

        for &(term, idf_w) in &uniq_q {
            if let Some(slots) = self.postings.get(term) {
                for &slot in slots {
                    if !self.doc_active[slot] {
                        continue;
                    }
                    if let Some(&tf) = self.doc_tfs[slot].get(term) {
                        let dl = self.doc_lens[slot];
                        let norm = k1 * (1.0 - b + b * (dl / self.avgdl));
                        scores[slot] += idf_w * ((tf * (k1 + 1.0)) / (tf + norm));
                    }
                }
            }
        }
        for (slot, score) in scores.iter_mut().enumerate() {
            if self.doc_active[slot] {
                *score = (*score / max_possible).clamp(0.0, 1.0);
            } else {
                *score = 0.0;
            }
        }
        scores
    }
}

#[derive(Debug, Clone)]
struct IvfIndex {
    centroids: Vec<f32>,
    num_clusters: usize,
    nprobe: usize,
    buckets: Vec<Vec<usize>>,
    build_active_count: usize,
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
        let active_rows: Vec<usize> = (0..num_utt).collect();
        Self::build_active(matrix, &active_rows, dim, clusters, nprobe)
    }

    fn build_active(
        matrix: &[f32],
        active_rows: &[usize],
        dim: usize,
        clusters: usize,
        nprobe: usize,
    ) -> Option<Self> {
        let num_active = active_rows.len();
        if clusters == 0 || num_active <= clusters || dim == 0 {
            return None;
        }
        let k = clusters.min(num_active);
        let probe = nprobe.clamp(1, k);
        let mut centroids = Vec::with_capacity(k * dim);
        for c in 0..k {
            let src_slot = active_rows[(c * num_active) / k];
            centroids.extend_from_slice(&matrix[src_slot * dim..(src_slot + 1) * dim]);
        }

        let mut assign = vec![0_usize; num_active];
        for _iter in 0..8 {
            let mut sums = vec![0.0_f32; k * dim];
            let mut counts = vec![0_usize; k];
            for (&u_idx, slot) in active_rows.iter().zip(assign.iter_mut()) {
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
        for (&u_idx, &c) in active_rows.iter().zip(assign.iter()) {
            buckets[c].push(u_idx);
        }
        Some(Self {
            centroids,
            num_clusters: k,
            nprobe: probe,
            buckets,
            build_active_count: num_active,
        })
    }

    fn remove_slots(&mut self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        let mut sorted = slots.to_vec();
        sorted.sort_unstable();
        for bucket in &mut self.buckets {
            bucket.retain(|u| sorted.binary_search(u).is_err());
        }
    }

    fn insert_rows(&mut self, matrix: &[f32], dim: usize, slots: &[usize]) {
        for &slot in slots {
            let row = &matrix[slot * dim..(slot + 1) * dim];
            let mut best_c = 0_usize;
            let mut best_sim = f32::NEG_INFINITY;
            for c in 0..self.num_clusters {
                let c_row = &self.centroids[c * dim..(c + 1) * dim];
                let sim: f32 = row.iter().zip(c_row.iter()).map(|(a, b)| a * b).sum();
                if sim > best_sim {
                    best_sim = sim;
                    best_c = c;
                }
            }
            self.buckets[best_c].push(slot);
        }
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

pub trait StateSnapshotBackend: Send + Sync {
    fn load(&self) -> Result<Option<Vec<u8>>, RouterError>;
    fn store(&self, bytes: &[u8]) -> Result<(), RouterError>;
}

pub struct LocalFsSnapshotBackend {
    path: PathBuf,
}

impl LocalFsSnapshotBackend {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl StateSnapshotBackend for LocalFsSnapshotBackend {
    fn load(&self) -> Result<Option<Vec<u8>>, RouterError> {
        if !self.path.exists() {
            return Ok(None);
        }
        Ok(Some(std::fs::read(&self.path)?))
    }

    fn store(&self, bytes: &[u8]) -> Result<(), RouterError> {
        write_atomic(&self.path, bytes)?;
        Ok(())
    }
}

struct SemanticCache {
    capacity: usize,
    threshold: f32,
    entries: VecDeque<(Option<String>, Vec<f32>, RouteDecision)>,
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

    fn get(&self, tenant: Option<&str>, query_vec: &[f32]) -> Option<RouteDecision> {
        if self.capacity == 0 || self.entries.is_empty() {
            return None;
        }
        let mut best_sim = self.threshold;
        let mut best_decision: Option<&RouteDecision> = None;
        for (entry_tenant, vec, decision) in &self.entries {
            if entry_tenant.as_deref() != tenant {
                continue;
            }
            let sim: f32 = vec.iter().zip(query_vec.iter()).map(|(a, b)| a * b).sum();
            if sim >= best_sim {
                best_sim = sim;
                best_decision = Some(decision);
            }
        }
        best_decision.cloned()
    }

    fn insert(&mut self, tenant: Option<String>, query_vec: Vec<f32>, decision: RouteDecision) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((tenant, query_vec, decision));
    }
}

pub struct SemanticRouter {
    embedder: Arc<dyn TextEmbedder>,
    config: RouterConfig,
    routes: Vec<RouteDefinition>,
    route_rows: BTreeMap<String, Vec<usize>>,
    utterance_matrix: Vec<f32>,
    utterance_route_idx: Vec<usize>,
    utterance_active: Vec<bool>,
    free_slots: Vec<usize>,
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
        let mut route_rows: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (slot, &route_idx) in utterance_route_idx.iter().enumerate() {
            route_rows
                .entry(routes[route_idx].name.clone())
                .or_default()
                .push(slot);
        }
        let utterance_active = vec![true; utterance_route_idx.len()];
        let sparse = (config.hybrid_alpha > 0.0).then(|| SparseIndex::from_routes(&routes));
        Self {
            embedder,
            routes,
            route_rows,
            utterance_matrix,
            utterance_route_idx,
            utterance_active,
            free_slots: Vec::new(),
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

    fn apply_mutation_incremental(
        &self,
        mutation: &RouteMutation,
        semantic_cache: Option<(usize, f32)>,
        scorer_factory: Option<&MatrixScorerFactory>,
    ) -> Result<(Self, f64), RouterError> {
        let sem_cache = match semantic_cache {
            Some((cap, threshold)) => {
                if !threshold.is_finite() || !(-1.0..=1.0).contains(&threshold) {
                    return Err(RouterError::InvalidThreshold {
                        name: "semantic_cache".to_string(),
                        threshold,
                    });
                }
                SemanticCache::new(cap, threshold)
            }
            None => SemanticCache::disabled(),
        };

        let mut routes = self.routes.clone();
        let mut route_rows = self.route_rows.clone();
        let mut utterance_matrix = self.utterance_matrix.clone();
        let mut utterance_route_idx = self.utterance_route_idx.clone();
        let mut utterance_active = self.utterance_active.clone();
        let mut free_slots = self.free_slots.clone();
        let mut ivf = self.ivf.clone();
        let mut sparse = self.sparse.clone();
        let mut dim = self.dim;
        let mut removed_slots = Vec::new();
        let mut inserted_slots = Vec::new();
        let mut active_changed = false;
        let mut embed_ms = 0.0_f64;

        match mutation {
            RouteMutation::Upsert { route, .. } => {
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
                if dim == 0 {
                    dim = self.embedder.dim();
                }
                if dim == 0 {
                    return Err(RouterError::EmbeddingDimMismatch {
                        expected: 1,
                        actual: 0,
                    });
                }

                let utterance_texts: Vec<Cow<'_, str>> = route
                    .utterances
                    .iter()
                    .map(|u| apply_prefix(self.config.document_prefix.as_deref(), u))
                    .collect();
                let utterance_refs: Vec<&str> = utterance_texts.iter().map(Cow::as_ref).collect();
                let embed_start = Instant::now();
                let embedded = self.embedder.embed_batch(&utterance_refs)?;
                embed_ms = embed_start.elapsed().as_secs_f64() * 1000.0;
                if embedded.len() != utterance_texts.len() {
                    return Err(RouterError::EmbedFailed(format!(
                        "batch embed returned {} vectors for {} utterances",
                        embedded.len(),
                        utterance_texts.len()
                    )));
                }
                let mut normalized = Vec::with_capacity(embedded.len());
                for raw in embedded {
                    if raw.len() != dim {
                        return Err(RouterError::EmbeddingDimMismatch {
                            expected: dim,
                            actual: raw.len(),
                        });
                    }
                    normalized.push(l2_normalize_cpu(&raw));
                }

                if let Some(old_slots) = route_rows.remove(&route.name) {
                    for slot in old_slots {
                        if utterance_active[slot] {
                            utterance_active[slot] = false;
                            utterance_route_idx[slot] = usize::MAX;
                            utterance_matrix[slot * dim..(slot + 1) * dim].fill(0.0);
                            free_slots.push(slot);
                            removed_slots.push(slot);
                            if let Some(sp) = sparse.as_mut() {
                                sp.remove_slot(slot);
                            }
                        }
                    }
                }

                let route_idx = if let Some(pos) = routes.iter().position(|r| r.name == route.name)
                {
                    routes[pos] = route.clone();
                    pos
                } else {
                    let pos = routes.len();
                    routes.push(route.clone());
                    pos
                };

                let mut new_slots = Vec::with_capacity(normalized.len());
                for (utt, vec) in route.utterances.iter().zip(normalized) {
                    let slot = if let Some(reused) = free_slots.pop() {
                        utterance_route_idx[reused] = route_idx;
                        utterance_active[reused] = true;
                        utterance_matrix[reused * dim..(reused + 1) * dim].copy_from_slice(&vec);
                        reused
                    } else {
                        let s = utterance_route_idx.len();
                        utterance_route_idx.push(route_idx);
                        utterance_active.push(true);
                        utterance_matrix.extend_from_slice(&vec);
                        s
                    };
                    if let Some(sp) = sparse.as_mut() {
                        sp.set_slot(slot, utt);
                    }
                    inserted_slots.push(slot);
                    new_slots.push(slot);
                }
                route_rows.insert(route.name.clone(), new_slots);
                if let Some(sp) = sparse.as_mut() {
                    sp.recompute_stats();
                }
                active_changed = true;
            }
            RouteMutation::Delete { name, .. } => {
                if let Some(old_slots) = route_rows.remove(name) {
                    for slot in old_slots {
                        if utterance_active[slot] {
                            utterance_active[slot] = false;
                            utterance_route_idx[slot] = usize::MAX;
                            utterance_matrix[slot * dim..(slot + 1) * dim].fill(0.0);
                            free_slots.push(slot);
                            removed_slots.push(slot);
                            if let Some(sp) = sparse.as_mut() {
                                sp.remove_slot(slot);
                            }
                        }
                    }
                    if let Some(del_idx) = routes.iter().position(|r| &r.name == name) {
                        routes.remove(del_idx);
                        for (slot, r_idx) in utterance_route_idx.iter_mut().enumerate() {
                            if utterance_active[slot] && *r_idx > del_idx {
                                *r_idx -= 1;
                            }
                        }
                    }
                    if let Some(sp) = sparse.as_mut() {
                        sp.recompute_stats();
                    }
                    active_changed = true;
                }
            }
        }

        let matrix_scorer = if routes.is_empty() {
            utterance_matrix.clear();
            utterance_route_idx.clear();
            utterance_active.clear();
            free_slots.clear();
            route_rows.clear();
            ivf = None;
            sparse = (self.config.hybrid_alpha > 0.0).then(SparseIndex::empty);
            None
        } else if active_changed {
            let total_slots = utterance_active.len();
            let tombstoned_count = free_slots.len();
            let active_count = total_slots.saturating_sub(tombstoned_count);
            let tombstone_ratio_high = tombstoned_count.saturating_mul(4) > total_slots;

            if tombstone_ratio_high {
                let mut new_matrix = Vec::with_capacity(active_count * dim);
                let mut new_route_idx = Vec::with_capacity(active_count);
                let mut new_route_rows = BTreeMap::new();
                for (r_idx, route) in routes.iter().enumerate() {
                    let Some(old_slots) = route_rows.get(&route.name) else {
                        continue;
                    };
                    let mut new_slots = Vec::with_capacity(old_slots.len());
                    for &old_slot in old_slots {
                        if utterance_active[old_slot] {
                            let new_slot = new_route_idx.len();
                            new_matrix.extend_from_slice(
                                &utterance_matrix[old_slot * dim..(old_slot + 1) * dim],
                            );
                            new_route_idx.push(r_idx);
                            new_slots.push(new_slot);
                        }
                    }
                    new_route_rows.insert(route.name.clone(), new_slots);
                }
                utterance_matrix = new_matrix;
                utterance_route_idx = new_route_idx;
                utterance_active = vec![true; utterance_route_idx.len()];
                route_rows = new_route_rows;
                free_slots.clear();
                if self.config.hybrid_alpha > 0.0 {
                    sparse = Some(SparseIndex::from_routes(&routes));
                }
            }

            if self.config.ivf_clusters == 0 || active_count <= self.config.ivf_clusters {
                ivf = None;
            } else {
                let needs_rebuild = match &ivf {
                    None => true,
                    Some(existing) => {
                        tombstone_ratio_high
                            || active_count > existing.build_active_count.saturating_mul(2)
                    }
                };
                if needs_rebuild {
                    ivf = IvfIndex::build(
                        &utterance_matrix,
                        utterance_route_idx.len(),
                        dim,
                        self.config.ivf_clusters,
                        self.config.ivf_nprobe.max(1),
                    );
                } else if let Some(existing) = ivf.as_mut() {
                    existing.remove_slots(&removed_slots);
                    existing.insert_rows(&utterance_matrix, dim, &inserted_slots);
                }
            }

            if let Some(factory) = scorer_factory
                && active_count >= 64
            {
                factory(&utterance_matrix, utterance_route_idx.len())
            } else {
                None
            }
        } else {
            self.matrix_scorer.clone()
        };

        Ok((
            Self {
                embedder: self.embedder.clone(),
                config: self.config.clone(),
                routes,
                route_rows,
                utterance_matrix,
                utterance_route_idx,
                utterance_active,
                free_slots,
                dim,
                cache: RwLock::new(ExactCache::new(self.config.exact_cache_capacity)),
                semantic_cache: RwLock::new(sem_cache),
                total_requests: AtomicU64::new(0),
                l1_hits: AtomicU64::new(0),
                l1_5_hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                matrix_scorer,
                ivf,
                sparse,
                default_top_k: self.default_top_k,
            },
            embed_ms,
        ))
    }

    pub fn save_index(&self, path: impl AsRef<Path>, model_tag: &str) -> Result<(), RouterError> {
        let path = path.as_ref();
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
        write_atomic(path, &buf)?;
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
                    build_active_count: saved_utt,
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

    pub fn empty(embedder: Arc<dyn TextEmbedder>, config: RouterConfig) -> Self {
        let dim = embedder.dim();
        Self::assemble_with_ivf(
            embedder,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            dim,
            config,
            None,
        )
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
        self.sparse = (clamped > 0.0).then(|| {
            let mut idx = SparseIndex::empty();
            for route in &self.routes {
                if let Some(slots) = self.route_rows.get(&route.name) {
                    for (&slot, utt) in slots.iter().zip(&route.utterances) {
                        if self.utterance_active[slot] {
                            idx.set_slot(slot, utt);
                        }
                    }
                }
            }
            while idx.doc_tfs.len() < self.utterance_route_idx.len() {
                idx.doc_tfs.push(HashMap::new());
                idx.doc_lens.push(0.0);
                idx.doc_active.push(false);
            }
            idx.recompute_stats();
            idx
        });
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

    fn cache_key(&self, tenant: Option<&str>, query: &str) -> String {
        let base = if self.config.normalize_cache_keys {
            Cow::Owned(query.trim().to_ascii_lowercase())
        } else {
            Cow::Borrowed(query)
        };
        match tenant {
            Some(t) if !t.is_empty() => format!("{t}\0{base}"),
            _ => base.into_owned(),
        }
    }

    fn decision_from_utterance_scores(
        &self,
        utterance_scores: &[f32],
        top_k: usize,
        elapsed_ms: f64,
    ) -> RouteDecision {
        if self.routes.is_empty() {
            return RouteDecision {
                matched: false,
                route: self.config.fallback_route.clone(),
                score: 0.0,
                cache_hit: false,
                latency_ms: elapsed_ms,
                top_k: Vec::new(),
            };
        }
        let mut route_max = vec![f32::NEG_INFINITY; self.routes.len()];
        for (slot, (&route_idx, &score)) in self
            .utterance_route_idx
            .iter()
            .zip(utterance_scores.iter())
            .enumerate()
        {
            if self.utterance_active[slot] && score > route_max[route_idx] {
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
            if !self.utterance_active[u_idx] {
                scores.push(f32::NEG_INFINITY);
                continue;
            }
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
        self.route_with_tenant_top_k(None, query, top_k)
    }

    pub fn route_with_tenant_top_k(
        &self,
        tenant: Option<&str>,
        query: &str,
        top_k: usize,
    ) -> Result<RouteDecision, RouterError> {
        self.route_batch_with_tenant_top_k(tenant, &[query], top_k)?
            .into_iter()
            .next()
            .ok_or_else(|| RouterError::EmbedFailed("empty route batch result".to_string()))
    }

    pub fn route_batch(&self, queries: &[&str]) -> Result<Vec<RouteDecision>, RouterError> {
        self.route_batch_with_tenant_top_k(None, queries, self.default_top_k)
    }

    pub fn route_batch_with_top_k(
        &self,
        queries: &[&str],
        top_k: usize,
    ) -> Result<Vec<RouteDecision>, RouterError> {
        self.route_batch_with_tenant_top_k(None, queries, top_k)
    }

    pub fn route_batch_with_tenant_top_k(
        &self,
        tenant: Option<&str>,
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

        let keys: Vec<String> = queries.iter().map(|q| self.cache_key(tenant, q)).collect();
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

                if let Some(mut cached) = sem_guard.get(tenant, &query_vec)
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
            if num_utt == 0 {
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                for (orig_idx, (_, query_vec)) in l2_indices.into_iter().zip(l2_vecs) {
                    let fresh = self.decision_from_utterance_scores(&[], effective_top_k, elapsed);
                    new_exact.push((keys[orig_idx].clone(), fresh.clone()));
                    new_semantic.push((query_vec, fresh.clone()));
                    out[orig_idx] = Some(fresh);
                }
            } else {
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
            let tenant_owned = tenant.filter(|t| !t.is_empty()).map(str::to_string);
            for (v, d) in new_semantic {
                sem_guard.insert(tenant_owned.clone(), v, d);
            }
        }

        Ok(out.into_iter().flatten().collect())
    }

    pub fn embedder(&self) -> &Arc<dyn TextEmbedder> {
        &self.embedder
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct Generation(pub u64);

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RouteMutation {
    Upsert {
        generation: Generation,
        route: RouteDefinition,
    },
    Delete {
        generation: Generation,
        name: String,
    },
}

impl RouteMutation {
    pub fn generation(&self) -> Generation {
        match self {
            Self::Upsert { generation, .. } | Self::Delete { generation, .. } => *generation,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Upsert { route, .. } => &route.name,
            Self::Delete { name, .. } => name,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MutationOutcome {
    pub applied: bool,
    pub accepted_generation: Generation,
    pub active_generation: Generation,
    pub embed_ms: f64,
    pub accept_to_visible_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RouteRecord {
    Active {
        generation: Generation,
        route: RouteDefinition,
    },
    Tombstone {
        generation: Generation,
    },
}

impl RouteRecord {
    pub fn generation(&self) -> Generation {
        match self {
            Self::Active { generation, .. } | Self::Tombstone { generation } => *generation,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RouteStateSnapshot {
    pub generation: Generation,
    #[serde(default)]
    pub tombstone_gc_watermark: Generation,
    pub records: BTreeMap<String, RouteRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteRecordSummary {
    pub name: String,
    pub generation: Generation,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub utterance_count: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteStateSummary {
    pub active_generation: Generation,
    pub active_count: usize,
    pub tombstone_count: usize,
    pub routes: Vec<RouteRecordSummary>,
}

pub const DEFAULT_WAL_COMPACT_EVERY: usize = 64;

fn default_wal_compact_every() -> usize {
    std::env::var("EMBEDROUTE_WAL_COMPACT_EVERY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_WAL_COMPACT_EVERY)
}

struct RouteStoreState {
    records: BTreeMap<String, RouteRecord>,
    active_generation: Generation,
    tombstone_gc_watermark: Generation,
    wal_entries_since_compact: usize,
}

pub type MatrixScorerFactory =
    Arc<dyn Fn(&[f32], usize) -> Option<Arc<dyn MatrixScorer>> + Send + Sync>;

pub struct RouteStore {
    embedder: Arc<dyn TextEmbedder>,
    config: RouterConfig,
    semantic_cache: Option<(usize, f32)>,
    scorer_factory: Option<MatrixScorerFactory>,
    state_path: Option<PathBuf>,
    wal: Option<RouteWal>,
    compact_every: usize,
    fault_hook: Option<PersistenceFaultHook>,
    state: Mutex<RouteStoreState>,
    router: RwLock<Arc<SemanticRouter>>,
    active_gen: AtomicU64,
}

impl RouteStore {
    pub fn new(
        embedder: Arc<dyn TextEmbedder>,
        config: RouterConfig,
        state_path: Option<PathBuf>,
    ) -> Self {
        let router = Arc::new(SemanticRouter::empty(embedder.clone(), config.clone()));
        let wal = state_path
            .as_deref()
            .and_then(|path| RouteWal::open(wal_path_for(path)).ok());
        Self {
            embedder,
            config,
            semantic_cache: None,
            scorer_factory: None,
            state_path,
            wal,
            compact_every: default_wal_compact_every(),
            fault_hook: None,
            state: Mutex::new(RouteStoreState {
                records: BTreeMap::new(),
                active_generation: Generation(0),
                tombstone_gc_watermark: Generation(0),
                wal_entries_since_compact: 0,
            }),
            router: RwLock::new(router),
            active_gen: AtomicU64::new(0),
        }
    }

    pub fn load_or_new(
        embedder: Arc<dyn TextEmbedder>,
        config: RouterConfig,
        state_path: PathBuf,
    ) -> Result<Self, RouterError> {
        let wal_path = wal_path_for(&state_path);
        let wal_exists = wal_path.exists();
        let wal = RouteWal::open(wal_path)?;

        let mut snapshot = if state_path.exists() {
            let bytes = std::fs::read(&state_path)?;
            serde_json::from_slice::<RouteStateSnapshot>(&bytes)
                .map_err(|e| RouterError::InvalidState(e.to_string()))?
        } else {
            RouteStateSnapshot::default()
        };

        let mut wal_entries_since_compact = 0_usize;
        if wal_exists {
            let entries = wal.replay()?;
            wal_entries_since_compact = entries.len();
            for mutation in entries {
                let incoming_gen = mutation.generation();
                if incoming_gen <= snapshot.tombstone_gc_watermark {
                    continue;
                }
                if let Some(existing) = snapshot.records.get(mutation.name())
                    && incoming_gen <= existing.generation()
                {
                    continue;
                }
                apply_mutation_to_records(&mut snapshot.records, mutation);
                snapshot.generation = snapshot.generation.max(incoming_gen);
            }
        }

        let (router, _) =
            build_router_from_records(embedder.clone(), &config, None, None, &snapshot.records)?;
        let active_gen = snapshot.generation.0;
        Ok(Self {
            embedder,
            config,
            semantic_cache: None,
            scorer_factory: None,
            state_path: Some(state_path),
            wal: Some(wal),
            compact_every: default_wal_compact_every(),
            fault_hook: None,
            state: Mutex::new(RouteStoreState {
                records: snapshot.records,
                active_generation: snapshot.generation,
                tombstone_gc_watermark: snapshot.tombstone_gc_watermark,
                wal_entries_since_compact,
            }),
            router: RwLock::new(Arc::new(router)),
            active_gen: AtomicU64::new(active_gen),
        })
    }

    pub fn with_wal_compact_every(mut self, n: usize) -> Self {
        self.compact_every = n.max(1);
        self
    }

    pub fn with_persistence_fault_hook(mut self, hook: PersistenceFaultHook) -> Self {
        self.fault_hook = Some(hook);
        self
    }

    pub fn wal(&self) -> Option<&RouteWal> {
        self.wal.as_ref()
    }

    pub fn tombstone_gc_watermark(&self) -> Result<Generation, RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        Ok(guard.tombstone_gc_watermark)
    }

    pub fn compact_tombstones(&self, watermark: Generation) -> Result<usize, RouterError> {
        let mut guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        let before = guard.records.len();
        let mut next_records = guard.records.clone();
        next_records.retain(|_, record| match record {
            RouteRecord::Tombstone { generation } => *generation > watermark,
            RouteRecord::Active { .. } => true,
        });
        let removed = before - next_records.len();
        let next_watermark = guard.tombstone_gc_watermark.max(watermark);
        if let Some(path) = &self.state_path {
            persist_route_state_with_hook(
                path,
                guard.active_generation,
                next_watermark,
                &next_records,
                self.fault_hook.as_ref(),
            )?;
            if let Some(wal) = &self.wal {
                wal.truncate()?;
            }
            guard.wal_entries_since_compact = 0;
        }
        guard.records = next_records;
        guard.tombstone_gc_watermark = next_watermark;
        Ok(removed)
    }

    pub fn compact_snapshot(&self) -> Result<(), RouterError> {
        let Some(path) = &self.state_path else {
            return Ok(());
        };
        let mut guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        compact_state_locked(
            path,
            self.wal.as_ref(),
            &mut guard,
            self.fault_hook.as_ref(),
        )
    }

    pub fn with_matrix_scorer_factory(
        mut self,
        factory: MatrixScorerFactory,
    ) -> Result<Self, RouterError> {
        self.scorer_factory = Some(factory);
        let next = {
            let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
            build_router_from_records(
                self.embedder.clone(),
                &self.config,
                self.semantic_cache,
                self.scorer_factory.as_ref(),
                &guard.records,
            )?
            .0
        };
        {
            let mut router_guard = self
                .router
                .write()
                .map_err(|_| RouterError::CachePoisoned)?;
            *router_guard = Arc::new(next);
        }
        Ok(self)
    }

    pub fn with_semantic_cache(
        mut self,
        capacity: usize,
        threshold: f32,
    ) -> Result<Self, RouterError> {
        if !threshold.is_finite() || !(-1.0..=1.0).contains(&threshold) {
            return Err(RouterError::InvalidThreshold {
                name: "semantic_cache".to_string(),
                threshold,
            });
        }
        self.semantic_cache = Some((capacity, threshold));
        let next = {
            let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
            build_router_from_records(
                self.embedder.clone(),
                &self.config,
                self.semantic_cache,
                self.scorer_factory.as_ref(),
                &guard.records,
            )?
            .0
        };
        {
            let mut router_guard = self
                .router
                .write()
                .map_err(|_| RouterError::CachePoisoned)?;
            *router_guard = Arc::new(next);
        }
        Ok(self)
    }

    pub fn current_router(&self) -> Result<Arc<SemanticRouter>, RouterError> {
        self.router
            .read()
            .map(|g| g.clone())
            .map_err(|_| RouterError::CachePoisoned)
    }

    pub fn current_router_with_generation(
        &self,
    ) -> Result<(Arc<SemanticRouter>, Generation), RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        let router = self
            .router
            .read()
            .map_err(|_| RouterError::CachePoisoned)?
            .clone();
        Ok((router, guard.active_generation))
    }

    pub fn active_generation(&self) -> Result<Generation, RouterError> {
        Ok(Generation(self.active_gen.load(Ordering::Acquire)))
    }

    pub fn active_routes(&self) -> Result<Vec<RouteDefinition>, RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        Ok(guard
            .records
            .values()
            .filter_map(|r| match r {
                RouteRecord::Active { route, .. } => Some(route.clone()),
                RouteRecord::Tombstone { .. } => None,
            })
            .collect())
    }

    pub fn snapshot(&self) -> Result<RouteStateSnapshot, RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        Ok(RouteStateSnapshot {
            generation: guard.active_generation,
            tombstone_gc_watermark: guard.tombstone_gc_watermark,
            records: guard.records.clone(),
        })
    }

    pub fn replay_since(&self, since_gen: Generation) -> Result<Vec<RouteMutation>, RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        let wal_entries = match &self.wal {
            Some(wal) => wal.replay_since(since_gen)?,
            None => Vec::new(),
        };
        let mut missing: Vec<RouteMutation> = guard
            .records
            .iter()
            .filter(|(name, rec)| {
                rec.generation() > since_gen
                    && !wal_entries
                        .iter()
                        .any(|m| m.name() == name.as_str() && m.generation() == rec.generation())
            })
            .map(|(name, rec)| match rec {
                RouteRecord::Active { generation, route } => RouteMutation::Upsert {
                    generation: *generation,
                    route: route.clone(),
                },
                RouteRecord::Tombstone { generation } => RouteMutation::Delete {
                    generation: *generation,
                    name: name.clone(),
                },
            })
            .collect();
        missing.sort_by(|a, b| {
            a.generation()
                .cmp(&b.generation())
                .then_with(|| a.name().cmp(b.name()))
        });
        missing.extend(wal_entries);
        Ok(missing)
    }

    pub fn apply_batch(
        &self,
        mutations: Vec<RouteMutation>,
    ) -> Result<Vec<MutationOutcome>, RouterError> {
        let mut outcomes = Vec::with_capacity(mutations.len());
        for mutation in mutations {
            outcomes.push(self.apply(mutation)?);
        }
        Ok(outcomes)
    }

    pub fn replace_from_snapshot(&self, snapshot: RouteStateSnapshot) -> Result<(), RouterError> {
        let mut guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        let should_advance = snapshot.generation >= guard.active_generation
            || snapshot.tombstone_gc_watermark > guard.tombstone_gc_watermark;
        if !should_advance {
            return Ok(());
        }
        let next_watermark = guard
            .tombstone_gc_watermark
            .max(snapshot.tombstone_gc_watermark);
        let next_gen = guard.active_generation.max(snapshot.generation);
        let mut next_records = snapshot.records;
        if snapshot.generation < guard.active_generation {
            for (name, rec) in &guard.records {
                if rec.generation() > next_watermark {
                    let keep_local = next_records
                        .get(name)
                        .is_none_or(|snap_rec| rec.generation() > snap_rec.generation());
                    if keep_local {
                        next_records.insert(name.clone(), rec.clone());
                    }
                }
            }
        }
        next_records.retain(|_, record| match record {
            RouteRecord::Tombstone { generation } => *generation > next_watermark,
            RouteRecord::Active { .. } => true,
        });
        let (next_router, _) = build_router_from_records(
            self.embedder.clone(),
            &self.config,
            self.semantic_cache,
            self.scorer_factory.as_ref(),
            &next_records,
        )?;
        if let Some(path) = &self.state_path {
            persist_route_state_with_hook(
                path,
                next_gen,
                next_watermark,
                &next_records,
                self.fault_hook.as_ref(),
            )?;
            if let Some(wal) = &self.wal
                && let Err(first_err) = wal.truncate()
            {
                tracing::warn!(
                    error = %first_err,
                    "WAL truncate failed after snapshot replace; retrying once"
                );
                if let Err(retry_err) = wal.truncate() {
                    tracing::warn!(
                        error = %retry_err,
                        "WAL truncate retry failed after snapshot replace; deferring to subsequent compaction"
                    );
                }
            }
        }
        let mut router_guard = self
            .router
            .write()
            .map_err(|_| RouterError::CachePoisoned)?;
        *router_guard = Arc::new(next_router);
        drop(router_guard);
        guard.records = next_records;
        guard.active_generation = next_gen;
        guard.tombstone_gc_watermark = next_watermark;
        guard.wal_entries_since_compact = 0;
        self.active_gen.store(next_gen.0, Ordering::Release);
        Ok(())
    }

    pub fn snapshot_summary(&self) -> Result<RouteStateSummary, RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        let mut active_count = 0_usize;
        let mut tombstone_count = 0_usize;
        let mut routes = Vec::with_capacity(guard.records.len());
        for (name, record) in &guard.records {
            match record {
                RouteRecord::Active { generation, route } => {
                    active_count += 1;
                    routes.push(RouteRecordSummary {
                        name: name.clone(),
                        generation: *generation,
                        kind: "active".to_string(),
                        utterance_count: Some(route.utterances.len()),
                    });
                }
                RouteRecord::Tombstone { generation } => {
                    tombstone_count += 1;
                    routes.push(RouteRecordSummary {
                        name: name.clone(),
                        generation: *generation,
                        kind: "tombstone".to_string(),
                        utterance_count: None,
                    });
                }
            }
        }
        Ok(RouteStateSummary {
            active_generation: guard.active_generation,
            active_count,
            tombstone_count,
            routes,
        })
    }

    pub fn seed_if_empty(
        &self,
        routes: Vec<RouteDefinition>,
        generation: Generation,
    ) -> Result<bool, RouterError> {
        let mut guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        if !guard.records.is_empty()
            || guard.active_generation.0 > 0
            || guard.tombstone_gc_watermark.0 > 0
        {
            return Ok(false);
        }
        let mut next_records = BTreeMap::new();
        for route in routes {
            next_records.insert(
                route.name.clone(),
                RouteRecord::Active { generation, route },
            );
        }
        let (next_router, _) = build_router_from_records(
            self.embedder.clone(),
            &self.config,
            self.semantic_cache,
            self.scorer_factory.as_ref(),
            &next_records,
        )?;
        let next_gen = guard.active_generation.max(generation);
        if let Some(path) = &self.state_path {
            persist_route_state(path, next_gen, guard.tombstone_gc_watermark, &next_records)?;
            if let Some(wal) = &self.wal {
                wal.truncate()?;
            }
        }
        let mut router_guard = self
            .router
            .write()
            .map_err(|_| RouterError::CachePoisoned)?;
        *router_guard = Arc::new(next_router);
        guard.records = next_records;
        guard.active_generation = next_gen;
        guard.wal_entries_since_compact = 0;
        self.active_gen.store(next_gen.0, Ordering::Release);
        Ok(true)
    }

    pub fn apply(&self, mutation: RouteMutation) -> Result<MutationOutcome, RouterError> {
        let accepted_at = Instant::now();
        let incoming_gen = mutation.generation();
        let mut guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;

        if incoming_gen <= guard.tombstone_gc_watermark {
            return Ok(MutationOutcome {
                applied: false,
                accepted_generation: incoming_gen,
                active_generation: guard.active_generation,
                embed_ms: 0.0,
                accept_to_visible_ms: accepted_at.elapsed().as_secs_f64() * 1000.0,
            });
        }

        if let Some(existing) = guard.records.get(mutation.name())
            && incoming_gen <= existing.generation()
        {
            return Ok(MutationOutcome {
                applied: false,
                accepted_generation: incoming_gen,
                active_generation: guard.active_generation,
                embed_ms: 0.0,
                accept_to_visible_ms: accepted_at.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let current_router = self
            .router
            .read()
            .map_err(|_| RouterError::CachePoisoned)?
            .clone();
        let (next_router, embed_ms) = current_router.apply_mutation_incremental(
            &mutation,
            self.semantic_cache,
            self.scorer_factory.as_ref(),
        )?;

        let mut next_records = guard.records.clone();
        apply_mutation_to_records(&mut next_records, mutation.clone());
        let next_gen = guard.active_generation.max(incoming_gen);
        let opened_wal = match (&self.wal, &self.state_path) {
            (None, Some(path)) => Some(RouteWal::open(wal_path_for(path))?),
            _ => None,
        };
        let wal_ref = self.wal.as_ref().or(opened_wal.as_ref());
        if let Some(wal) = wal_ref {
            wal.append_and_sync_with_hook(&mutation, self.fault_hook.as_ref())?;
            if let Some(hook) = &self.fault_hook {
                hook(PersistenceFaultPoint::AfterWalAppend)?;
            }
        }

        let mut router_guard = self
            .router
            .write()
            .map_err(|_| RouterError::CachePoisoned)?;
        *router_guard = Arc::new(next_router);
        drop(router_guard);

        guard.records = next_records;
        guard.active_generation = next_gen;
        if wal_ref.is_some() {
            guard.wal_entries_since_compact += 1;
        }
        self.active_gen.store(next_gen.0, Ordering::Release);

        let accept_to_visible_ms = accepted_at.elapsed().as_secs_f64() * 1000.0;

        if guard.wal_entries_since_compact >= self.compact_every
            && let Some(path) = &self.state_path
        {
            compact_state_locked(path, wal_ref, &mut guard, self.fault_hook.as_ref())?;
        }

        Ok(MutationOutcome {
            applied: true,
            accepted_generation: incoming_gen,
            active_generation: next_gen,
            embed_ms,
            accept_to_visible_ms,
        })
    }
}

fn apply_mutation_to_records(records: &mut BTreeMap<String, RouteRecord>, mutation: RouteMutation) {
    match mutation {
        RouteMutation::Upsert { generation, route } => {
            records.insert(
                route.name.clone(),
                RouteRecord::Active { generation, route },
            );
        }
        RouteMutation::Delete { generation, name } => {
            records.insert(name, RouteRecord::Tombstone { generation });
        }
    }
}

fn compact_state_locked(
    path: &Path,
    wal: Option<&RouteWal>,
    guard: &mut RouteStoreState,
    fault_hook: Option<&PersistenceFaultHook>,
) -> Result<(), RouterError> {
    persist_route_state_with_hook(
        path,
        guard.active_generation,
        guard.tombstone_gc_watermark,
        &guard.records,
        fault_hook,
    )?;
    if let Some(wal) = wal {
        wal.truncate()?;
    }
    guard.wal_entries_since_compact = 0;
    Ok(())
}

fn build_router_from_records(
    embedder: Arc<dyn TextEmbedder>,
    config: &RouterConfig,
    semantic_cache: Option<(usize, f32)>,
    scorer_factory: Option<&MatrixScorerFactory>,
    records: &BTreeMap<String, RouteRecord>,
) -> Result<(SemanticRouter, f64), RouterError> {
    let routes: Vec<RouteDefinition> = records
        .values()
        .filter_map(|r| match r {
            RouteRecord::Active { route, .. } => Some(route.clone()),
            RouteRecord::Tombstone { .. } => None,
        })
        .collect();
    let embed_start = Instant::now();
    let mut router = if routes.is_empty() {
        SemanticRouter::empty(embedder, config.clone())
    } else {
        SemanticRouter::new(embedder, routes, config.clone())?
    };
    let embed_ms = embed_start.elapsed().as_secs_f64() * 1000.0;
    if let Some((cap, threshold)) = semantic_cache {
        router = router.with_semantic_cache(cap, threshold)?;
    }
    if let Some(factory) = scorer_factory
        && router.num_utterances() >= 64
        && let Some(scorer) = factory(router.utterance_matrix(), router.num_utterances())
    {
        router = router.with_matrix_scorer(scorer);
    }
    Ok((router, embed_ms))
}

fn persist_route_state(
    path: &Path,
    generation: Generation,
    tombstone_gc_watermark: Generation,
    records: &BTreeMap<String, RouteRecord>,
) -> Result<(), RouterError> {
    persist_route_state_with_hook(path, generation, tombstone_gc_watermark, records, None)
}

fn persist_route_state_with_hook(
    path: &Path,
    generation: Generation,
    tombstone_gc_watermark: Generation,
    records: &BTreeMap<String, RouteRecord>,
    fault_hook: Option<&PersistenceFaultHook>,
) -> Result<(), RouterError> {
    let snapshot = RouteStateSnapshot {
        generation,
        tombstone_gc_watermark,
        records: records.clone(),
    };
    let bytes = serde_json::to_vec_pretty(&snapshot)
        .map_err(|e| RouterError::InvalidState(e.to_string()))?;
    write_atomic_with_fault_hook(path, &bytes, fault_hook)?;
    Ok(())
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

    #[test]
    fn delayed_old_upsert_does_not_overwrite_newer_generation() {
        let embedder = Arc::new(KeywordEmbedder::new());
        let store = RouteStore::new(embedder, RouterConfig::default(), None);

        let newer = store
            .apply(RouteMutation::Upsert {
                generation: Generation(2),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["compile wgsl shader".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(newer.applied);
        assert_eq!(newer.active_generation, Generation(2));
        assert!(newer.embed_ms >= 0.0);
        assert!(newer.accept_to_visible_ms >= newer.embed_ms);

        let stale = store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(!stale.applied);
        assert_eq!(stale.active_generation, Generation(2));

        let router = store.current_router().unwrap();
        let gpu_hit = router.route("gpu shader task").unwrap();
        assert!(gpu_hit.matched);
        assert_eq!(gpu_hit.route, "billing");

        let stale_miss = router.route("check my invoice").unwrap();
        assert!(!stale_miss.matched);
        assert_eq!(stale_miss.route, "fallback");
    }

    #[test]
    fn deleted_route_stays_absent_after_old_upsert_and_purges_caches() {
        let embedder = Arc::new(KeywordEmbedder::new());
        let store = RouteStore::new(embedder, RouterConfig::default(), None)
            .with_semantic_cache(16, 0.95)
            .unwrap();

        let created = store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(created.applied);

        let before_delete = store.current_router().unwrap();
        let warm = before_delete.route("check my invoice").unwrap();
        assert!(warm.matched);
        assert_eq!(warm.route, "billing");
        let cached = before_delete.route("check my invoice").unwrap();
        assert!(cached.cache_hit);

        let deleted = store
            .apply(RouteMutation::Delete {
                generation: Generation(2),
                name: "billing".to_string(),
            })
            .unwrap();
        assert!(deleted.applied);
        assert_eq!(deleted.active_generation, Generation(2));

        let after_delete = store.current_router().unwrap();
        let absent = after_delete.route("check my invoice").unwrap();
        assert!(!absent.matched);
        assert!(!absent.cache_hit);
        assert_eq!(absent.route, "fallback");

        let replayed = store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(!replayed.applied);
        assert_eq!(replayed.active_generation, Generation(2));

        let after_replay = store.current_router().unwrap();
        let still_absent = after_replay.route("check my invoice").unwrap();
        assert!(!still_absent.matched);
        assert_eq!(still_absent.route, "fallback");
    }

    #[test]
    fn restart_after_commit_preserves_generation_and_tombstones_idempotently() {
        let dir = std::env::temp_dir().join(format!(
            "embedroute_routestore_restart_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state_path = dir.join("routes.state.json");

        let embedder = Arc::new(KeywordEmbedder::new());
        let store = RouteStore::new(
            embedder.clone(),
            RouterConfig::default(),
            Some(state_path.clone()),
        );
        assert!(
            store
                .apply(RouteMutation::Upsert {
                    generation: Generation(1),
                    route: RouteDefinition {
                        name: "billing".to_string(),
                        utterances: vec!["check my invoice".to_string()],
                        threshold: 0.8,
                    },
                })
                .unwrap()
                .applied
        );
        assert!(
            store
                .apply(RouteMutation::Delete {
                    generation: Generation(2),
                    name: "billing".to_string(),
                })
                .unwrap()
                .applied
        );
        drop(store);

        let leftover_tmps: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftover_tmps.is_empty());

        let recovered =
            RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
        assert_eq!(recovered.active_generation().unwrap(), Generation(2));

        let retry_delete = recovered
            .apply(RouteMutation::Delete {
                generation: Generation(2),
                name: "billing".to_string(),
            })
            .unwrap();
        assert!(!retry_delete.applied);

        let stale_upsert = recovered
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(!stale_upsert.applied);

        let router = recovered.current_router().unwrap();
        assert!(!router.route("check my invoice").unwrap().matched);

        let resurrect = recovered
            .apply(RouteMutation::Upsert {
                generation: Generation(3),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(resurrect.applied);
        assert_eq!(resurrect.active_generation, Generation(3));
        assert!(
            recovered
                .current_router()
                .unwrap()
                .route("check my invoice")
                .unwrap()
                .matched
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn snapshot_summary_tracks_active_tombstones_and_stale_outcomes() {
        let embedder = Arc::new(KeywordEmbedder::new());
        let store = RouteStore::new(embedder, RouterConfig::default(), None);

        let initial = store.snapshot_summary().unwrap();
        assert_eq!(initial.active_generation, Generation(0));
        assert_eq!(initial.active_count, 0);
        assert_eq!(initial.tombstone_count, 0);
        assert!(initial.routes.is_empty());

        let up_billing = store
            .apply(RouteMutation::Upsert {
                generation: Generation(2),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["check my invoice".to_string(), "billing help".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(up_billing.applied);

        let up_compute = store
            .apply(RouteMutation::Upsert {
                generation: Generation(3),
                route: RouteDefinition {
                    name: "compute".to_string(),
                    utterances: vec!["compile wgsl shader".to_string()],
                    threshold: 0.75,
                },
            })
            .unwrap();
        assert!(up_compute.applied);

        let stale = store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["stale invoice".to_string()],
                    threshold: 0.5,
                },
            })
            .unwrap();
        assert!(!stale.applied);
        assert_eq!(stale.active_generation, Generation(3));

        let deleted = store
            .apply(RouteMutation::Delete {
                generation: Generation(4),
                name: "billing".to_string(),
            })
            .unwrap();
        assert!(deleted.applied);

        let summary = store.snapshot_summary().unwrap();
        assert_eq!(summary.active_generation, Generation(4));
        assert_eq!(summary.active_count, 1);
        assert_eq!(summary.tombstone_count, 1);
        assert_eq!(summary.routes.len(), 2);

        assert_eq!(summary.routes[0].name, "billing");
        assert_eq!(summary.routes[0].generation, Generation(4));
        assert_eq!(summary.routes[0].kind, "tombstone");
        assert_eq!(summary.routes[0].utterance_count, None);

        assert_eq!(summary.routes[1].name, "compute");
        assert_eq!(summary.routes[1].generation, Generation(3));
        assert_eq!(summary.routes[1].kind, "active");
        assert_eq!(summary.routes[1].utterance_count, Some(1));
    }

    #[test]
    fn save_index_writes_atomically_without_leaving_temp_files() {
        let dir =
            std::env::temp_dir().join(format!("embedroute_atomic_idx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let idx_path = dir.join("routes.idx");

        let (router, _) = build_router();
        router.save_index(&idx_path, "kw").unwrap();
        assert!(idx_path.exists());

        let tmp_count = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(tmp_count, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_grows_compacts_to_zero_and_recovers_post_snapshot_mutations() {
        let dir = std::env::temp_dir().join(format!(
            "embedroute_wal_compact_recover_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state_path = dir.join("routes.json");
        let wal_path = wal_path_for(&state_path);
        assert_eq!(wal_path, dir.join("routes.json.wal"));

        let embedder = Arc::new(KeywordEmbedder::new());
        let store = RouteStore::load_or_new(
            embedder.clone(),
            RouterConfig::default(),
            state_path.clone(),
        )
        .unwrap()
        .with_wal_compact_every(3);

        // Mutations 1 and 2 append to the WAL without creating/rewriting the snapshot yet.
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        let len_after_1 = store.wal().unwrap().len_bytes();
        assert!(len_after_1 > 0);
        assert!(!state_path.exists());

        store
            .apply(RouteMutation::Upsert {
                generation: Generation(2),
                route: RouteDefinition {
                    name: "gpu".to_string(),
                    utterances: vec!["compile wgsl shader".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        let len_after_2 = store.wal().unwrap().len_bytes();
        assert!(len_after_2 > len_after_1);
        assert!(!state_path.exists());

        // Mutation 3 hits compact_every=3 -> snapshot written atomically and WAL truncated to 0.
        store
            .apply(RouteMutation::Delete {
                generation: Generation(3),
                name: "billing".to_string(),
            })
            .unwrap();
        assert!(state_path.exists());
        assert_eq!(store.wal().unwrap().len_bytes(), 0);

        // Mutation 4 is post-snapshot and only lives in the WAL until recovery/compaction.
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(4),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["billing help".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(store.wal().unwrap().len_bytes() > 0);
        drop(store);

        let recovered =
            RouteStore::load_or_new(embedder, RouterConfig::default(), state_path.clone()).unwrap();
        assert_eq!(recovered.active_generation().unwrap(), Generation(4));
        let router = recovered.current_router().unwrap();
        assert!(router.route("billing help").unwrap().matched);
        assert_eq!(router.route("billing help").unwrap().route, "billing");
        assert!(router.route("gpu shader task").unwrap().matched);
        assert_eq!(router.route("gpu shader task").unwrap().route, "gpu");

        // Explicit compaction resets WAL size to 0 and persists the latest generation.
        recovered.compact_snapshot().unwrap();
        assert_eq!(recovered.wal().unwrap().len_bytes(), 0);
        let snap: RouteStateSnapshot =
            serde_json::from_slice(&std::fs::read(&state_path).unwrap()).unwrap();
        assert_eq!(snap.generation, Generation(4));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_legacy_json_snapshot_migrates_without_wal_file() {
        let dir =
            std::env::temp_dir().join(format!("embedroute_wal_legacy_json_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state_path = dir.join("routes.state.json");
        let wal_path = wal_path_for(&state_path);

        let mut records = BTreeMap::new();
        records.insert(
            "billing".to_string(),
            RouteRecord::Active {
                generation: Generation(5),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            },
        );
        let snapshot = RouteStateSnapshot {
            generation: Generation(5),
            tombstone_gc_watermark: Generation(0),
            records,
        };
        std::fs::write(&state_path, serde_json::to_vec_pretty(&snapshot).unwrap()).unwrap();
        assert!(!wal_path.exists());

        let embedder = Arc::new(KeywordEmbedder::new());
        let store = RouteStore::load_or_new(
            embedder.clone(),
            RouterConfig::default(),
            state_path.clone(),
        )
        .unwrap();
        assert_eq!(store.active_generation().unwrap(), Generation(5));
        assert!(
            store
                .current_router()
                .unwrap()
                .route("check my invoice")
                .unwrap()
                .matched
        );

        // Stale mutation must not be appended to WAL.
        let stale = store
            .apply(RouteMutation::Upsert {
                generation: Generation(5),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(!stale.applied);
        assert_eq!(store.wal().unwrap().len_bytes(), 0);

        // Post-migration mutation appends to the new WAL and survives restart.
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(6),
                route: RouteDefinition {
                    name: "gpu".to_string(),
                    utterances: vec!["compile wgsl shader".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(store.wal().unwrap().len_bytes() > 0);
        drop(store);

        let recovered =
            RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
        assert_eq!(recovered.active_generation().unwrap(), Generation(6));
        assert!(
            recovered
                .current_router()
                .unwrap()
                .route("check my invoice")
                .unwrap()
                .matched
        );
        assert!(
            recovered
                .current_router()
                .unwrap()
                .route("gpu shader task")
                .unwrap()
                .matched
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_recovery_skips_stale_wal_entries_older_than_snapshot() {
        let dir = std::env::temp_dir().join(format!(
            "embedroute_wal_stale_replay_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state_path = dir.join("routes.json");
        let wal_path = wal_path_for(&state_path);

        // Snapshot already holds billing deleted at generation 10.
        let mut records = BTreeMap::new();
        records.insert(
            "billing".to_string(),
            RouteRecord::Tombstone {
                generation: Generation(10),
            },
        );
        let snapshot = RouteStateSnapshot {
            generation: Generation(10),
            tombstone_gc_watermark: Generation(0),
            records,
        };
        std::fs::write(&state_path, serde_json::to_vec_pretty(&snapshot).unwrap()).unwrap();

        // Simulate a stale WAL entry left behind from before truncation.
        let wal = RouteWal::open(wal_path).unwrap();
        wal.append_and_sync(&RouteMutation::Upsert {
            generation: Generation(9),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
        drop(wal);

        let embedder = Arc::new(KeywordEmbedder::new());
        let recovered =
            RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
        assert_eq!(recovered.active_generation().unwrap(), Generation(10));
        assert!(
            !recovered
                .current_router()
                .unwrap()
                .route("check my invoice")
                .unwrap()
                .matched
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn incremental_upsert_and_delete_embed_only_mutated_route_utterances() {
        struct RecordingBatchEmbedder {
            batches: Mutex<Vec<Vec<String>>>,
        }

        impl RecordingBatchEmbedder {
            fn new() -> Self {
                Self {
                    batches: Mutex::new(Vec::new()),
                }
            }

            fn take_batches(&self) -> Vec<Vec<String>> {
                std::mem::take(&mut *self.batches.lock().unwrap())
            }
        }

        impl TextEmbedder for RecordingBatchEmbedder {
            fn dim(&self) -> usize {
                3
            }

            fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
                let lower = text.to_ascii_lowercase();
                if lower.contains("alpha") || lower.contains("invoice") {
                    Ok(vec![1.0, 0.0, 0.0])
                } else if lower.contains("beta") || lower.contains("shader") {
                    Ok(vec![0.0, 1.0, 0.0])
                } else {
                    Ok(vec![0.0, 0.0, 1.0])
                }
            }

            fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, RouterError> {
                self.batches
                    .lock()
                    .unwrap()
                    .push(texts.iter().map(|t| (*t).to_string()).collect());
                texts.iter().map(|t| self.embed(t)).collect()
            }
        }

        let embedder = Arc::new(RecordingBatchEmbedder::new());
        let store = RouteStore::new(
            embedder.clone(),
            RouterConfig {
                document_prefix: Some("doc: ".to_string()),
                exact_cache_capacity: 16,
                ..Default::default()
            },
            None,
        );

        let up_a = store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "alpha".to_string(),
                    utterances: vec!["alpha one".to_string(), "alpha two".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(up_a.applied);
        assert_eq!(
            embedder.take_batches(),
            vec![vec![
                "doc: alpha one".to_string(),
                "doc: alpha two".to_string()
            ]]
        );

        let up_b = store
            .apply(RouteMutation::Upsert {
                generation: Generation(2),
                route: RouteDefinition {
                    name: "beta".to_string(),
                    utterances: vec![
                        "beta one".to_string(),
                        "beta two".to_string(),
                        "beta three".to_string(),
                    ],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(up_b.applied);
        assert_eq!(
            embedder.take_batches(),
            vec![vec![
                "doc: beta one".to_string(),
                "doc: beta two".to_string(),
                "doc: beta three".to_string(),
            ]]
        );

        // Updating route alpha embeds only alpha's new utterance.
        let upd_a = store
            .apply(RouteMutation::Upsert {
                generation: Generation(3),
                route: RouteDefinition {
                    name: "alpha".to_string(),
                    utterances: vec!["invoice check".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(upd_a.applied);
        assert_eq!(
            embedder.take_batches(),
            vec![vec!["doc: invoice check".to_string()]]
        );

        // Deleting a nonexistent route succeeds, records a tombstone, and embeds nothing.
        let del_missing = store
            .apply(RouteMutation::Delete {
                generation: Generation(4),
                name: "nonexistent".to_string(),
            })
            .unwrap();
        assert!(del_missing.applied);
        assert!(embedder.take_batches().is_empty());
        assert_eq!(store.snapshot_summary().unwrap().tombstone_count, 1);

        // Deleting alpha embeds nothing and leaves beta active.
        let del_a = store
            .apply(RouteMutation::Delete {
                generation: Generation(5),
                name: "alpha".to_string(),
            })
            .unwrap();
        assert!(del_a.applied);
        assert!(embedder.take_batches().is_empty());
        let r = store.current_router().unwrap();
        assert!(!r.route("invoice check").unwrap().matched);
        assert_eq!(r.route("shader run").unwrap().route, "beta");

        // Deleting the last active route yields an empty router with zero embeds.
        embedder.take_batches();
        let del_b = store
            .apply(RouteMutation::Delete {
                generation: Generation(6),
                name: "beta".to_string(),
            })
            .unwrap();
        assert!(del_b.applied);
        assert!(embedder.take_batches().is_empty());
        let empty = store.current_router().unwrap();
        assert_eq!(empty.num_utterances(), 0);
        assert!(!empty.route("shader run").unwrap().matched);
        assert_eq!(empty.route("shader run").unwrap().route, "fallback");

        // Upserting into the emptied router re-initializes the matrix with only the new route.
        embedder.take_batches();
        let re_add = store
            .apply(RouteMutation::Upsert {
                generation: Generation(7),
                route: RouteDefinition {
                    name: "delta".to_string(),
                    utterances: vec!["delta ready".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(re_add.applied);
        assert_eq!(
            embedder.take_batches(),
            vec![vec!["doc: delta ready".to_string()]]
        );
        let restored = store.current_router().unwrap();
        assert_eq!(restored.dim(), 3);
        assert_eq!(restored.route("delta ready").unwrap().route, "delta");
    }

    #[test]
    fn incremental_dense_ivf_and_hybrid_scores_match_fresh_rebuild() {
        struct DeterministicEmbedder;

        impl TextEmbedder for DeterministicEmbedder {
            fn dim(&self) -> usize {
                8
            }

            fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
                let lower = text.to_ascii_lowercase();
                let mut v = vec![0.01_f32; 8];
                if let Some(bucket) = lower
                    .split('_')
                    .nth(1)
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    v[bucket % 8] = 1.0;
                    v[(bucket + 3) % 8] = 0.25;
                } else {
                    for (i, b) in lower.bytes().enumerate() {
                        v[i % 8] += f32::from(b % 7) * 0.05;
                    }
                }
                Ok(v)
            }
        }

        fn assert_decisions_match(
            inc: &SemanticRouter,
            fresh: &SemanticRouter,
            queries: &[&str],
            top_k: usize,
        ) {
            for &q in queries {
                let d_inc = inc.route_with_top_k(q, top_k).unwrap();
                let d_fresh = fresh.route_with_top_k(q, top_k).unwrap();
                assert_eq!(d_inc.matched, d_fresh.matched, "matched mismatch for {q}");
                assert_eq!(d_inc.route, d_fresh.route, "route mismatch for {q}");
                assert!(
                    (d_inc.score - d_fresh.score).abs() <= 1e-4,
                    "score mismatch for {q}: inc={} fresh={}",
                    d_inc.score,
                    d_fresh.score
                );
                assert_eq!(d_inc.top_k.len(), d_fresh.top_k.len(), "top_k len for {q}");
                for (c_inc, c_fresh) in d_inc.top_k.iter().zip(d_fresh.top_k.iter()) {
                    assert_eq!(c_inc.route, c_fresh.route, "top_k route for {q}");
                    assert!(
                        (c_inc.score - c_fresh.score).abs() <= 1e-4,
                        "top_k score for {q} route {}: inc={} fresh={}",
                        c_inc.route,
                        c_inc.score,
                        c_fresh.score
                    );
                }
            }
        }

        let embedder: Arc<dyn TextEmbedder> = Arc::new(DeterministicEmbedder);
        let queries = [
            "q_0 refund invoice",
            "q_1 kubernetes pod restart",
            "q_2 wgsl shader compiler",
            "q_3 database migration plan",
            "q_4 billing statement tax",
            "q_5 oauth token revoke",
            "unmatched random phrase",
        ];

        // 1. Dense + Hybrid (alpha = 0.45) and pure Dense (alpha = 0.0).
        for alpha in [0.0_f32, 0.45_f32] {
            let cfg = RouterConfig {
                exact_cache_capacity: 0,
                hybrid_alpha: alpha,
                ..Default::default()
            };
            let store = RouteStore::new(embedder.clone(), cfg.clone(), None);
            let initial = vec![
                RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec![
                        "u_0 refund invoice discrepancy".to_string(),
                        "u_0 billing statement tax".to_string(),
                    ],
                    threshold: 0.3,
                },
                RouteDefinition {
                    name: "ops".to_string(),
                    utterances: vec![
                        "u_1 restart kubernetes pod".to_string(),
                        "u_1 drain cluster node".to_string(),
                    ],
                    threshold: 0.3,
                },
                RouteDefinition {
                    name: "gpu".to_string(),
                    utterances: vec!["u_2 compile wgsl shader pipeline".to_string()],
                    threshold: 0.3,
                },
                RouteDefinition {
                    name: "db".to_string(),
                    utterances: vec!["u_3 schema database migration".to_string()],
                    threshold: 0.3,
                },
            ];
            let mut next_gen = 1_u64;
            for route in initial {
                store
                    .apply(RouteMutation::Upsert {
                        generation: Generation(next_gen),
                        route,
                    })
                    .unwrap();
                next_gen += 1;
            }
            // Upsert existing route (shrink utterances), delete one, add one.
            store
                .apply(RouteMutation::Upsert {
                    generation: Generation(next_gen),
                    route: RouteDefinition {
                        name: "billing".to_string(),
                        utterances: vec!["u_4 billing invoice tax ledger".to_string()],
                        threshold: 0.3,
                    },
                })
                .unwrap();
            next_gen += 1;
            store
                .apply(RouteMutation::Delete {
                    generation: Generation(next_gen),
                    name: "db".to_string(),
                })
                .unwrap();
            next_gen += 1;
            store
                .apply(RouteMutation::Upsert {
                    generation: Generation(next_gen),
                    route: RouteDefinition {
                        name: "auth".to_string(),
                        utterances: vec![
                            "u_5 oauth token revoke".to_string(),
                            "u_5 rotate api key".to_string(),
                        ],
                        threshold: 0.3,
                    },
                })
                .unwrap();

            let inc = store.current_router().unwrap();
            let fresh =
                SemanticRouter::new(embedder.clone(), store.active_routes().unwrap(), cfg).unwrap();
            assert_decisions_match(&inc, &fresh, &queries, 10);
        }

        // 2. IVF incremental updates, rebuild (>25% tombstoned & >2x active rows), and <= clusters guard.
        let ivf_cfg = RouterConfig {
            exact_cache_capacity: 0,
            ivf_clusters: 4,
            ivf_nprobe: 2,
            hybrid_alpha: 0.3,
            ..Default::default()
        };
        let ivf_store = RouteStore::new(embedder.clone(), ivf_cfg.clone(), None);
        let mut next_gen = 1_u64;
        for c in 0..4_usize {
            ivf_store
                .apply(RouteMutation::Upsert {
                    generation: Generation(next_gen),
                    route: RouteDefinition {
                        name: format!("c{c}"),
                        utterances: (0..4).map(|i| format!("u_{c} term{c} item{i}")).collect(),
                        threshold: 0.3,
                    },
                })
                .unwrap();
            next_gen += 1;
        }
        assert_eq!(ivf_store.current_router().unwrap().ivf_cluster_count(), 4);

        // Incremental upsert replacing c0 with same utterance count keeps tombstoned ratio 0%.
        ivf_store
            .apply(RouteMutation::Upsert {
                generation: Generation(next_gen),
                route: RouteDefinition {
                    name: "c0".to_string(),
                    utterances: (0..4)
                        .map(|i| format!("u_0 refund invoice item{i}"))
                        .collect(),
                    threshold: 0.3,
                },
            })
            .unwrap();
        next_gen += 1;
        // Adding a 5th route increases active rows without triggering >2x rebuild yet.
        ivf_store
            .apply(RouteMutation::Upsert {
                generation: Generation(next_gen),
                route: RouteDefinition {
                    name: "c4".to_string(),
                    utterances: vec![
                        "u_4 billing statement tax".to_string(),
                        "u_4 ledger audit".to_string(),
                    ],
                    threshold: 0.3,
                },
            })
            .unwrap();
        next_gen += 1;
        let inc_ivf = ivf_store.current_router().unwrap();
        let fresh_ivf = SemanticRouter::new(
            embedder.clone(),
            ivf_store.active_routes().unwrap(),
            ivf_cfg.clone(),
        )
        .unwrap();
        assert_decisions_match(
            &inc_ivf,
            &fresh_ivf,
            &[
                "q_0 refund invoice",
                "q_1 term1",
                "q_2 term2",
                "q_3 term3",
                "q_4 billing statement tax",
            ],
            5,
        );

        // Delete two routes (tombstoned ratio > 25%) -> triggers rebuild over active rows.
        for name in ["c2", "c3"] {
            ivf_store
                .apply(RouteMutation::Delete {
                    generation: Generation(next_gen),
                    name: name.to_string(),
                })
                .unwrap();
            next_gen += 1;
        }
        let after_gc_rebuild = ivf_store.current_router().unwrap();
        assert_eq!(after_gc_rebuild.ivf_cluster_count(), 4);
        let fresh_after_del = SemanticRouter::new(
            embedder.clone(),
            ivf_store.active_routes().unwrap(),
            ivf_cfg.clone(),
        )
        .unwrap();
        assert_decisions_match(
            &after_gc_rebuild,
            &fresh_after_del,
            &[
                "q_0 refund invoice",
                "q_1 term1",
                "q_4 billing statement tax",
            ],
            5,
        );

        // Grow active count > 2x build_active_count -> triggers rebuild.
        ivf_store
            .apply(RouteMutation::Upsert {
                generation: Generation(next_gen),
                route: RouteDefinition {
                    name: "big".to_string(),
                    utterances: (0..24)
                        .map(|i| format!("u_5 oauth token revoke {i}"))
                        .collect(),
                    threshold: 0.3,
                },
            })
            .unwrap();
        next_gen += 1;
        assert_eq!(ivf_store.current_router().unwrap().ivf_cluster_count(), 4);

        // Delete down to <= clusters (active_rows == 4 <= 4) -> IVF disables cleanly.
        for name in ["big", "c1", "c4"] {
            ivf_store
                .apply(RouteMutation::Delete {
                    generation: Generation(next_gen),
                    name: name.to_string(),
                })
                .unwrap();
            next_gen += 1;
        }
        let small = ivf_store.current_router().unwrap();
        assert_eq!(small.ivf_cluster_count(), 0);
        assert_eq!(small.route("q_0 refund invoice").unwrap().route, "c0");

        // 3. MatrixScorer refresh with >= 64 active rows ensures deleted slots never win.
        struct FullMatrixScorer {
            dim: usize,
            matrix: Vec<f32>,
            num_rows: usize,
        }
        impl MatrixScorer for FullMatrixScorer {
            fn score_queries(
                &self,
                queries: &[f32],
                num_queries: usize,
            ) -> Result<Vec<f32>, RouterError> {
                let mut out = Vec::with_capacity(num_queries * self.num_rows);
                for q in 0..num_queries {
                    let qr = &queries[q * self.dim..(q + 1) * self.dim];
                    for r in 0..self.num_rows {
                        let rr = &self.matrix[r * self.dim..(r + 1) * self.dim];
                        out.push(qr.iter().zip(rr.iter()).map(|(a, b)| a * b).sum());
                    }
                }
                Ok(out)
            }
        }
        let factory: MatrixScorerFactory = Arc::new(|matrix, num_rows| {
            Some(Arc::new(FullMatrixScorer {
                dim: 8,
                matrix: matrix.to_vec(),
                num_rows,
            }))
        });
        let scored_store = RouteStore::new(
            embedder,
            RouterConfig {
                exact_cache_capacity: 0,
                ..Default::default()
            },
            None,
        )
        .with_matrix_scorer_factory(factory)
        .unwrap();
        scored_store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "keep_many".to_string(),
                    utterances: (0..64).map(|i| format!("u_1 keep {i}")).collect(),
                    threshold: 0.5,
                },
            })
            .unwrap();
        scored_store
            .apply(RouteMutation::Upsert {
                generation: Generation(2),
                route: RouteDefinition {
                    name: "ephemeral".to_string(),
                    utterances: vec!["u_6 ephemeral".to_string()],
                    threshold: 0.5,
                },
            })
            .unwrap();
        assert_eq!(
            scored_store
                .current_router()
                .unwrap()
                .route("q_6 test")
                .unwrap()
                .route,
            "ephemeral"
        );
        scored_store
            .apply(RouteMutation::Delete {
                generation: Generation(3),
                name: "ephemeral".to_string(),
            })
            .unwrap();
        let after_scorer_del = scored_store.current_router().unwrap();
        let miss = after_scorer_del.route("q_6 test").unwrap();
        assert_ne!(miss.route, "ephemeral");
    }

    #[test]
    fn incremental_compact_tombstones_reclaims_old_and_fences_stale_writes() {
        // Legacy snapshot JSON without tombstone_gc_watermark still deserializes cleanly.
        let legacy: RouteStateSnapshot =
            serde_json::from_str(r#"{"generation":7,"records":{}}"#).unwrap();
        assert_eq!(legacy.generation, Generation(7));
        assert_eq!(legacy.tombstone_gc_watermark, Generation(0));

        let dir =
            std::env::temp_dir().join(format!("embedroute_incremental_gc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let state_path = dir.join("routes.state.json");

        let embedder = Arc::new(KeywordEmbedder::new());
        let store = RouteStore::load_or_new(
            embedder.clone(),
            RouterConfig::default(),
            state_path.clone(),
        )
        .unwrap()
        .with_wal_compact_every(100);

        store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "keep".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(2),
                route: RouteDefinition {
                    name: "old_del".to_string(),
                    utterances: vec!["compile wgsl shader".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        store
            .apply(RouteMutation::Delete {
                generation: Generation(3),
                name: "old_del".to_string(),
            })
            .unwrap();
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(4),
                route: RouteDefinition {
                    name: "new_del".to_string(),
                    utterances: vec!["gpu compute".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        store
            .apply(RouteMutation::Delete {
                generation: Generation(6),
                name: "new_del".to_string(),
            })
            .unwrap();
        assert!(store.wal().unwrap().len_bytes() > 0);
        assert_eq!(store.tombstone_gc_watermark().unwrap(), Generation(0));

        let removed = store.compact_tombstones(Generation(4)).unwrap();
        assert_eq!(removed, 1);
        assert_eq!(store.tombstone_gc_watermark().unwrap(), Generation(4));
        assert_eq!(store.wal().unwrap().len_bytes(), 0);

        let summary = store.snapshot_summary().unwrap();
        assert_eq!(summary.active_generation, Generation(6));
        assert_eq!(summary.active_count, 1);
        assert_eq!(summary.tombstone_count, 1);
        assert!(
            summary
                .routes
                .iter()
                .any(|r| r.name == "keep" && r.kind == "active")
        );
        assert!(summary.routes.iter().any(|r| r.name == "new_del"
            && r.kind == "tombstone"
            && r.generation == Generation(6)));
        assert!(!summary.routes.iter().any(|r| r.name == "old_del"));

        // Any mutation <= watermark is fenced without invoking the embedder.
        let calls_before = embedder.call_count();
        for stale_gen in [Generation(3), Generation(4)] {
            let outcome = store
                .apply(RouteMutation::Upsert {
                    generation: stale_gen,
                    route: RouteDefinition {
                        name: "old_del".to_string(),
                        utterances: vec!["compile wgsl shader".to_string()],
                        threshold: 0.8,
                    },
                })
                .unwrap();
            assert!(!outcome.applied);
            assert_eq!(outcome.active_generation, Generation(6));
        }
        let stale_keep = store
            .apply(RouteMutation::Upsert {
                generation: Generation(4),
                route: RouteDefinition {
                    name: "keep".to_string(),
                    utterances: vec!["gpu shader".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(!stale_keep.applied);
        assert_eq!(embedder.call_count(), calls_before);

        // Newer tombstone (gen 6) still fences gen 5 even though gen 5 > watermark 4.
        let still_fenced = store
            .apply(RouteMutation::Upsert {
                generation: Generation(5),
                route: RouteDefinition {
                    name: "new_del".to_string(),
                    utterances: vec!["gpu compute".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(!still_fenced.applied);

        // Mutation strictly newer than watermark succeeds for the GC'd route.
        let resurrected = store
            .apply(RouteMutation::Upsert {
                generation: Generation(5),
                route: RouteDefinition {
                    name: "old_del".to_string(),
                    utterances: vec!["compile wgsl shader".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(resurrected.applied);
        drop(store);

        // Inject a stale WAL entry <= watermark to verify recovery also enforces the watermark.
        let wal = RouteWal::open(wal_path_for(&state_path)).unwrap();
        wal.append_and_sync(&RouteMutation::Upsert {
            generation: Generation(4),
            route: RouteDefinition {
                name: "ghost".to_string(),
                utterances: vec!["ghost route".to_string()],
                threshold: 0.5,
            },
        })
        .unwrap();
        drop(wal);

        let recovered =
            RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
        assert_eq!(recovered.tombstone_gc_watermark().unwrap(), Generation(4));
        assert_eq!(recovered.active_generation().unwrap(), Generation(6));
        let rec_summary = recovered.snapshot_summary().unwrap();
        assert!(!rec_summary.routes.iter().any(|r| r.name == "ghost"));
        assert!(
            rec_summary
                .routes
                .iter()
                .any(|r| r.name == "keep" && r.kind == "active")
        );
        assert!(
            rec_summary
                .routes
                .iter()
                .any(|r| r.name == "new_del" && r.kind == "tombstone")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compact_tombstones_fault_leaves_memory_watermark_and_tombstones_unchanged() {
        use std::sync::atomic::AtomicBool;

        let dir = std::env::temp_dir().join(format!(
            "embedroute_compact_tombstones_fault_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state_path = dir.join("routes.state.json");
        let armed = Arc::new(AtomicBool::new(false));
        let hook: PersistenceFaultHook = {
            let armed = armed.clone();
            Arc::new(move |point| {
                if point == PersistenceFaultPoint::AfterSnapshotTempWrite
                    && armed.load(Ordering::SeqCst)
                {
                    return Err(RouterError::Io(std::io::Error::other(
                        "injected AfterSnapshotTempWrite",
                    )));
                }
                Ok(())
            })
        };

        let embedder = Arc::new(KeywordEmbedder::new());
        let store = RouteStore::load_or_new(embedder, RouterConfig::default(), state_path)
            .unwrap()
            .with_wal_compact_every(100)
            .with_persistence_fault_hook(hook);

        store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "keep".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(2),
                route: RouteDefinition {
                    name: "old_del".to_string(),
                    utterances: vec!["compile wgsl shader".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        store
            .apply(RouteMutation::Delete {
                generation: Generation(3),
                name: "old_del".to_string(),
            })
            .unwrap();
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(4),
                route: RouteDefinition {
                    name: "new_del".to_string(),
                    utterances: vec!["gpu compute".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        store
            .apply(RouteMutation::Delete {
                generation: Generation(6),
                name: "new_del".to_string(),
            })
            .unwrap();
        let wal_len_before = store.wal().unwrap().len_bytes();
        assert!(wal_len_before > 0);

        armed.store(true, Ordering::SeqCst);
        let err = store.compact_tombstones(Generation(4)).unwrap_err();
        assert!(err.to_string().contains("AfterSnapshotTempWrite"));

        // In-memory watermark, tombstones, and WAL must remain unchanged on snapshot failure.
        assert_eq!(store.tombstone_gc_watermark().unwrap(), Generation(0));
        assert_eq!(store.wal().unwrap().len_bytes(), wal_len_before);
        let summary = store.snapshot_summary().unwrap();
        assert_eq!(summary.active_count, 1);
        assert_eq!(summary.tombstone_count, 2);
        assert!(summary.routes.iter().any(|r| {
            r.name == "old_del" && r.kind == "tombstone" && r.generation == Generation(3)
        }));
        assert!(summary.routes.iter().any(|r| {
            r.name == "new_del" && r.kind == "tombstone" && r.generation == Generation(6)
        }));

        // Once the fault clears, compaction advances watermark and drops the old tombstone.
        armed.store(false, Ordering::SeqCst);
        assert_eq!(store.compact_tombstones(Generation(4)).unwrap(), 1);
        assert_eq!(store.tombstone_gc_watermark().unwrap(), Generation(4));
        assert_eq!(store.wal().unwrap().len_bytes(), 0);
        assert_eq!(store.snapshot_summary().unwrap().tombstone_count, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ivf_compacts_slots_on_high_tombstones_without_subsequent_rebuild_thrash() {
        struct BucketEmbedder;
        impl TextEmbedder for BucketEmbedder {
            fn dim(&self) -> usize {
                8
            }
            fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
                let mut v = vec![0.01_f32; 8];
                let bucket = text
                    .to_ascii_lowercase()
                    .split('_')
                    .nth(1)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                v[bucket % 8] = 1.0;
                Ok(v)
            }
        }

        let embedder: Arc<dyn TextEmbedder> = Arc::new(BucketEmbedder);
        let cfg = RouterConfig {
            exact_cache_capacity: 0,
            ivf_clusters: 4,
            ivf_nprobe: 2,
            hybrid_alpha: 0.3,
            ..Default::default()
        };
        let store = RouteStore::new(embedder.clone(), cfg.clone(), None);
        let mut next_gen = 1_u64;
        for c in 0..5_usize {
            store
                .apply(RouteMutation::Upsert {
                    generation: Generation(next_gen),
                    route: RouteDefinition {
                        name: format!("c{c}"),
                        utterances: (0..4).map(|i| format!("u_{c} term{c} item{i}")).collect(),
                        threshold: 0.3,
                    },
                })
                .unwrap();
            next_gen += 1;
        }
        let initial = store.current_router().unwrap();
        assert!(initial.free_slots.is_empty());
        assert_eq!(initial.utterance_active.len(), 20);
        // After crossing >2x of the initial 8-row IVF build, build_active_count advances to 20.
        assert_eq!(initial.ivf.as_ref().unwrap().build_active_count, 20);

        // Deleting 4/20 (20%, not > 25%) removes incrementally without compacting or rebuilding.
        store
            .apply(RouteMutation::Delete {
                generation: Generation(next_gen),
                name: "c4".to_string(),
            })
            .unwrap();
        next_gen += 1;
        let after_one_del = store.current_router().unwrap();
        assert_eq!(after_one_del.free_slots.len(), 4);
        assert_eq!(after_one_del.ivf.as_ref().unwrap().build_active_count, 20);

        // Deleting another 4/20 (40% > 25%) physically compacts slots and rebuilds IVF/sparse.
        store
            .apply(RouteMutation::Delete {
                generation: Generation(next_gen),
                name: "c3".to_string(),
            })
            .unwrap();
        next_gen += 1;
        let compacted = store.current_router().unwrap();
        assert!(compacted.free_slots.is_empty());
        assert_eq!(compacted.utterance_active.len(), 12);
        assert!(compacted.utterance_active.iter().all(|&a| a));
        assert_eq!(compacted.utterance_route_idx.len(), 12);
        assert_eq!(compacted.utterance_matrix.len(), 12 * 8);
        assert_eq!(
            compacted.route_rows.values().map(Vec::len).sum::<usize>(),
            12
        );
        assert!(
            compacted
                .route_rows
                .values()
                .flatten()
                .all(|&slot| slot < 12)
        );
        assert_eq!(compacted.sparse.as_ref().unwrap().doc_tfs.len(), 12);
        assert_eq!(compacted.ivf.as_ref().unwrap().build_active_count, 12);

        let fresh = SemanticRouter::new(embedder, store.active_routes().unwrap(), cfg).unwrap();
        for q in ["q_0 term0", "q_1 term1", "q_2 term2"] {
            let inc_d = compacted.route_with_top_k(q, 5).unwrap();
            let fresh_d = fresh.route_with_top_k(q, 5).unwrap();
            assert_eq!(inc_d.route, fresh_d.route);
            assert!((inc_d.score - fresh_d.score).abs() <= 1e-4);
        }

        // Subsequent mutations stay incremental and do not keep thrashing IVF rebuilds.
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(next_gen),
                route: RouteDefinition {
                    name: "c5".to_string(),
                    utterances: vec!["u_5 alpha".to_string(), "u_5 beta".to_string()],
                    threshold: 0.3,
                },
            })
            .unwrap();
        next_gen += 1;
        let after_add = store.current_router().unwrap();
        assert!(after_add.free_slots.is_empty());
        assert_eq!(after_add.ivf.as_ref().unwrap().build_active_count, 12);

        store
            .apply(RouteMutation::Upsert {
                generation: Generation(next_gen),
                route: RouteDefinition {
                    name: "c5".to_string(),
                    utterances: vec!["u_5 gamma".to_string()],
                    threshold: 0.3,
                },
            })
            .unwrap();
        let after_shrink = store.current_router().unwrap();
        assert_eq!(after_shrink.free_slots.len(), 1);
        assert_eq!(after_shrink.ivf.as_ref().unwrap().build_active_count, 12);
    }

    #[test]
    fn seed_if_empty_returns_false_after_deleting_and_compacting_all_routes() {
        let dir =
            std::env::temp_dir().join(format!("embedroute_seed_after_gc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let state_path = dir.join("routes.state.json");

        let embedder = Arc::new(KeywordEmbedder::new());
        let fresh_mem = RouteStore::new(embedder.clone(), RouterConfig::default(), None);
        let seed_routes = vec![RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["check my invoice".to_string()],
            threshold: 0.8,
        }];
        assert!(
            fresh_mem
                .seed_if_empty(seed_routes.clone(), Generation(1))
                .unwrap()
        );

        let store = RouteStore::load_or_new(
            embedder.clone(),
            RouterConfig::default(),
            state_path.clone(),
        )
        .unwrap();
        assert!(
            store
                .apply(RouteMutation::Upsert {
                    generation: Generation(1),
                    route: seed_routes[0].clone(),
                })
                .unwrap()
                .applied
        );
        assert!(
            store
                .apply(RouteMutation::Delete {
                    generation: Generation(2),
                    name: "billing".to_string(),
                })
                .unwrap()
                .applied
        );
        assert_eq!(store.compact_tombstones(Generation(2)).unwrap(), 1);
        assert_eq!(store.snapshot_summary().unwrap().active_count, 0);
        assert_eq!(store.snapshot_summary().unwrap().tombstone_count, 0);
        assert_eq!(store.tombstone_gc_watermark().unwrap(), Generation(2));

        assert!(
            !store
                .seed_if_empty(seed_routes.clone(), Generation(1))
                .unwrap()
        );
        assert!(store.active_routes().unwrap().is_empty());
        drop(store);

        let reopened =
            RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
        assert!(!reopened.seed_if_empty(seed_routes, Generation(1)).unwrap());
        assert!(reopened.active_routes().unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tenant_cache_isolates_exact_and_semantic_hits() {
        let (router, _) = build_router();
        let router = router.with_semantic_cache(16, 0.95).unwrap();

        let a1 = router
            .route_with_tenant_top_k(Some("tenant-a"), "check my invoice", 2)
            .unwrap();
        assert!(!a1.cache_hit);

        let a2 = router
            .route_with_tenant_top_k(Some("tenant-a"), "check my invoice", 2)
            .unwrap();
        assert!(a2.cache_hit);

        let b1 = router
            .route_with_tenant_top_k(Some("tenant-b"), "check my invoice", 2)
            .unwrap();
        assert!(!b1.cache_hit);

        let b2 = router
            .route_with_tenant_top_k(Some("tenant-b"), "billing question", 2)
            .unwrap();
        assert!(b2.cache_hit);
    }

    #[test]
    fn local_fs_snapshot_backend_roundtrips_bytes_atomically() {
        let dir = std::env::temp_dir().join(format!(
            "embedroute_snapshot_backend_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let backend = LocalFsSnapshotBackend::new(dir.join("snap.bin"));
        assert!(backend.load().unwrap().is_none());
        backend.store(b"gen-42-snapshot").unwrap();
        assert_eq!(
            backend.load().unwrap().as_deref(),
            Some(&b"gen-42-snapshot"[..])
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

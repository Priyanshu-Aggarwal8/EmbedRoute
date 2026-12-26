use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use embedroute_core::l2_normalize_cpu;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod colbert_index;
pub use colbert_index::{ColBertDocEntry, ColBertIndex, content_hash_fnv1a};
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

mod cache;
mod indexes;
mod store;

use cache::{ExactCache, SemanticCache};
pub use cache::{LocalFsSnapshotBackend, RouterStats, StateSnapshotBackend};
pub use store::{
    Generation, MutationOutcome, RouteMutation, RouteRecord, RouteRecordSummary,
    RouteStateSnapshot, RouteStateSummary, RouteStore,
};
pub type MatrixScorerFactory =
    Arc<dyn Fn(&[f32], usize) -> Option<Arc<dyn MatrixScorer>> + Send + Sync>;

use indexes::{IvfIndex, SparseIndex, route_manifest_fingerprint};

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

pub struct SemanticRouter {
    pub(crate) embedder: Arc<dyn TextEmbedder>,
    pub(crate) config: RouterConfig,
    pub(crate) routes: Vec<RouteDefinition>,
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

#[cfg(test)]
mod tests;

pub mod backend;
pub mod batcher;
pub mod gateway;
pub mod gpu_telemetry;
pub mod grpc;
pub mod ha;
pub mod hf_hub;
pub mod http;
pub mod metrics;
pub mod otel;
pub mod redact;
pub mod tenant;
pub mod web_assets;

use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;

use embedroute_core::{
    AnyTokenizer, BertConfig, ModelConfig, ModelWeights, ModernBertConfig, NomicConfig,
    PoolingStrategy, RerankHead, VitConfig, VitWeights, is_gguf_bytes,
    load_modernbert_from_gguf_file,
};
use embedroute_gpu::WeightPrecision;
use embedroute_router::RouterError;
pub use embedroute_router::eval::{
    RetrievalRerankStrategy, RetrievalReranker, RetrievalStageReport,
    evaluate_retrieval_corpus_with_reranker,
};
pub use embedroute_router::{
    Generation, MutationOutcome, RetrievalCorpus, RetrievalMode, RetrievalQualityMetrics,
    RouteMutation, RouteStore, default_retrieval_corpus, evaluate_retrieval_corpus,
};
use embedroute_router::{RouteDefinition, RouterConfig, SemanticRouter, TextEmbedder};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::Semaphore;
use tonic::transport::{Server as TonicServer, server::TcpIncoming};

#[derive(Debug, Error)]
pub enum ServerError {
    #[error("core error: {0}")]
    Core(#[from] embedroute_core::CoreError),
    #[error("router error: {0}")]
    Router(#[from] embedroute_router::RouterError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("config json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("grpc transport error: {0}")]
    Tonic(#[from] tonic::transport::Error),
    #[error("invalid socket address: {0}")]
    Addr(#[from] std::net::AddrParseError),
    #[error("router lock poisoned")]
    RouterPoisoned,
    #[error("replication error: {0}")]
    Replication(String),
}

struct HotRouterState {
    router: Arc<SemanticRouter>,
    generation: u64,
}

#[derive(Clone)]
pub struct HotRouter {
    inner: Arc<RwLock<HotRouterState>>,
}

impl HotRouter {
    pub fn new(router: Arc<SemanticRouter>) -> Self {
        Self {
            inner: Arc::new(RwLock::new(HotRouterState {
                router,
                generation: 0,
            })),
        }
    }

    pub fn with_generation(router: Arc<SemanticRouter>, generation: u64) -> Self {
        Self {
            inner: Arc::new(RwLock::new(HotRouterState { router, generation })),
        }
    }

    pub fn current(&self) -> Result<Arc<SemanticRouter>, ServerError> {
        self.inner
            .read()
            .map(|g| g.router.clone())
            .map_err(|_| ServerError::RouterPoisoned)
    }

    pub fn current_generation(&self) -> Result<u64, ServerError> {
        self.inner
            .read()
            .map(|g| g.generation)
            .map_err(|_| ServerError::RouterPoisoned)
    }

    pub fn swap(&self, next: Arc<SemanticRouter>) -> Result<u64, ServerError> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| ServerError::RouterPoisoned)?;
        let next_gen = guard.generation.saturating_add(1);
        guard.router = next;
        guard.generation = next_gen;
        Ok(next_gen)
    }

    pub fn swap_if_newer(
        &self,
        generation: u64,
        next: Arc<SemanticRouter>,
    ) -> Result<(bool, u64), ServerError> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| ServerError::RouterPoisoned)?;
        if generation <= guard.generation {
            return Ok((false, guard.generation));
        }
        guard.router = next;
        guard.generation = generation;
        Ok((true, generation))
    }

    pub fn swap_if_at_least(
        &self,
        generation: u64,
        next: Arc<SemanticRouter>,
    ) -> Result<(bool, u64), ServerError> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| ServerError::RouterPoisoned)?;
        if generation < guard.generation {
            return Ok((false, guard.generation));
        }
        guard.router = next;
        guard.generation = generation;
        Ok((true, generation))
    }
}

impl From<Arc<SemanticRouter>> for HotRouter {
    fn from(value: Arc<SemanticRouter>) -> Self {
        Self::new(value)
    }
}

#[derive(Clone)]
pub struct TokenBucketLimiter {
    rps: f64,
    capacity: f64,
    state: Arc<Mutex<(f64, std::time::Instant)>>,
}

impl TokenBucketLimiter {
    pub fn new(rps: f64) -> Self {
        let clamped = rps.max(0.1);
        let cap = clamped.max(1.0);
        Self {
            rps: clamped,
            capacity: cap,
            state: Arc::new(Mutex::new((cap, std::time::Instant::now()))),
        }
    }

    pub fn allow(&self) -> bool {
        let Ok(mut guard) = self.state.lock() else {
            return true;
        };
        let now = std::time::Instant::now();
        let elapsed = now.saturating_duration_since(guard.1).as_secs_f64();
        guard.0 = (guard.0 + elapsed * self.rps).min(self.capacity);
        guard.1 = now;
        if guard.0 >= 1.0 {
            guard.0 -= 1.0;
            true
        } else {
            false
        }
    }
}

pub const DEFAULT_REPLICATION_INTERVAL_MS: u64 = 1000;

#[derive(Debug, Clone)]
pub struct ReplicationConfig {
    pub control_plane_url: String,
    pub interval: Duration,
    pub bearer_token: Option<Arc<str>>,
}

impl ReplicationConfig {
    pub fn from_env(bearer_token: Option<Arc<str>>) -> Option<Self> {
        let url = std::env::var("EMBEDROUTE_CONTROL_PLANE_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())?;
        let interval_ms = std::env::var("EMBEDROUTE_REPLICATION_INTERVAL_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .unwrap_or(DEFAULT_REPLICATION_INTERVAL_MS);
        Some(Self {
            control_plane_url: url,
            interval: Duration::from_millis(interval_ms),
            bearer_token,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplicationSyncOutcome {
    UpToDate {
        active_generation: Generation,
    },
    AppliedDelta {
        applied_count: usize,
        active_generation: Generation,
    },
    AppliedSnapshot {
        active_generation: Generation,
        tombstone_gc_watermark: Generation,
    },
}

static REPL_TLS_INIT: OnceLock<()> = OnceLock::new();

// ring compiles cleanly across Windows/Linux/macOS without CMake or NASM.
#[allow(deprecated)]
pub fn build_replication_client() -> Result<reqwest::Client, ServerError> {
    REPL_TLS_INIT.get_or_init(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| ServerError::Replication(e.to_string()))
}

pub(crate) fn sync_hot_router_from_store(
    store: &RouteStore,
    router_handle: &HotRouter,
) -> Result<(bool, Generation), ServerError> {
    let (next, store_gen) = store.current_router_with_generation()?;
    let (swapped, active_gen) = router_handle.swap_if_at_least(store_gen.0, next)?;
    Ok((swapped, Generation(active_gen)))
}

pub async fn sync_replica_once(
    client: &reqwest::Client,
    config: &ReplicationConfig,
    store: &Arc<RouteStore>,
    hot_router: &HotRouter,
    lag_gauge: &AtomicU64,
) -> Result<ReplicationSyncOutcome, ServerError> {
    let local_gen = store.active_generation()?;
    let url = format!(
        "{}/v1/routes/log?since_gen={}",
        config.control_plane_url.trim_end_matches('/'),
        local_gen.0
    );
    let mut req = client.get(&url);
    if let Some(token) = config.bearer_token.as_deref() {
        req = req.header(::http::header::AUTHORIZATION, format!("Bearer {token}"));
    }
    let resp = req
        .send()
        .await
        .map_err(|e| ServerError::Replication(e.to_string()))?;
    let status = resp.status();
    let body = resp
        .bytes()
        .await
        .map_err(|e| ServerError::Replication(e.to_string()))?;

    if status == reqwest::StatusCode::GONE {
        let log: http::RouteLogResponse = serde_json::from_slice(&body)?;
        let snapshot = log.snapshot.ok_or_else(|| {
            ServerError::Replication("410 Gone log response missing snapshot".to_string())
        })?;
        let remote_gen = log.active_generation.0.max(snapshot.generation.0);
        let store_clone = store.clone();
        let router_clone = hot_router.clone();
        let (active_gen, watermark) = tokio::task::spawn_blocking(move || {
            store_clone.replace_from_snapshot(snapshot)?;
            let active_gen = store_clone.active_generation()?;
            let watermark = store_clone.tombstone_gc_watermark()?;
            sync_hot_router_from_store(&store_clone, &router_clone)?;
            Ok::<_, ServerError>((active_gen, watermark))
        })
        .await
        .map_err(|e| ServerError::Replication(e.to_string()))??;
        lag_gauge.store(remote_gen.saturating_sub(active_gen.0), Ordering::Release);
        return Ok(ReplicationSyncOutcome::AppliedSnapshot {
            active_generation: active_gen,
            tombstone_gc_watermark: watermark,
        });
    }

    if !status.is_success() {
        return Err(ServerError::Replication(format!(
            "control plane log returned HTTP {}: {}",
            status.as_u16(),
            String::from_utf8_lossy(&body)
        )));
    }

    let log: http::RouteLogResponse = serde_json::from_slice(&body)?;
    let remote_gen = log.active_generation.0;
    if log.entries.is_empty() {
        if store.active_generation()?.0 > hot_router.current_generation()? {
            sync_hot_router_from_store(store, hot_router)?;
        }
        lag_gauge.store(remote_gen.saturating_sub(local_gen.0), Ordering::Release);
        return Ok(ReplicationSyncOutcome::UpToDate {
            active_generation: local_gen,
        });
    }

    let entries = log.entries;
    let store_clone = store.clone();
    let router_clone = hot_router.clone();
    let (applied_count, active_gen) = tokio::task::spawn_blocking(move || {
        let outcomes = match store_clone.apply_batch(entries) {
            Ok(outcomes) => outcomes,
            Err(err) => {
                if let Err(sync_err) = sync_hot_router_from_store(&store_clone, &router_clone) {
                    tracing::warn!(
                        error = %sync_err,
                        "failed to sync hot router after replica apply_batch error"
                    );
                }
                return Err(err.into());
            }
        };
        let applied_count = outcomes.iter().filter(|o| o.applied).count();
        let active_gen = store_clone.active_generation()?;
        if applied_count > 0 {
            sync_hot_router_from_store(&store_clone, &router_clone)?;
        }
        Ok::<_, ServerError>((applied_count, active_gen))
    })
    .await
    .map_err(|e| ServerError::Replication(e.to_string()))??;
    lag_gauge.store(remote_gen.saturating_sub(active_gen.0), Ordering::Release);
    Ok(ReplicationSyncOutcome::AppliedDelta {
        applied_count,
        active_generation: active_gen,
    })
}

pub fn spawn_replication_loop(
    config: ReplicationConfig,
    store: Arc<RouteStore>,
    hot_router: HotRouter,
    lag_gauge: Arc<AtomicU64>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let client = match build_replication_client() {
            Ok(c) => c,
            Err(err) => {
                tracing::error!(error = %err, "failed to initialize replication HTTP client");
                return;
            }
        };
        let mut ticker = tokio::time::interval(config.interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            match sync_replica_once(&client, &config, &store, &hot_router, &lag_gauge).await {
                Ok(ReplicationSyncOutcome::UpToDate { .. }) => {}
                Ok(ReplicationSyncOutcome::AppliedDelta {
                    applied_count,
                    active_generation,
                }) => {
                    tracing::debug!(
                        applied_count,
                        active_generation = active_generation.0,
                        "replicated route delta from control plane"
                    );
                }
                Ok(ReplicationSyncOutcome::AppliedSnapshot {
                    active_generation,
                    tombstone_gc_watermark,
                }) => {
                    tracing::info!(
                        active_generation = active_generation.0,
                        tombstone_gc_watermark = tombstone_gc_watermark.0,
                        "replaced replica route store from control-plane snapshot"
                    );
                }
                Err(err) => {
                    tracing::warn!(error = %err, "control-plane replication sync failed");
                }
            }
        }
    })
}

#[derive(Clone, Default)]
pub struct ServerRuntime {
    pub request_timeout: Option<Duration>,
    pub inflight: Option<Arc<Semaphore>>,
    pub api_key: Option<Arc<str>>,
    pub admin_key: Option<Arc<str>>,
    pub rate_limiter: Option<TokenBucketLimiter>,
    pub cors_origins: Option<Arc<str>>,
    pub replication: Option<ReplicationConfig>,
    pub replication_lag_generations: Arc<AtomicU64>,
    pub gateway: Option<Arc<gateway::UpstreamGateway>>,
    pub tenants: Option<Arc<tenant::TenantRegistry>>,
    pub ha_lease: Option<Arc<ha::LeaseElector>>,
    pub metrics: Arc<metrics::GatewayMetrics>,
    pub redact_pii: bool,
}

impl ServerRuntime {
    pub fn from_config(cfg: &ServerConfig) -> Self {
        let api_key: Option<Arc<str>> = cfg
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(Arc::from);
        let admin_key: Option<Arc<str>> = cfg
            .admin_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(Arc::from);
        let replication =
            ReplicationConfig::from_env(admin_key.clone().or_else(|| api_key.clone()));
        let gateway = std::env::var_os("EMBEDROUTE_UPSTREAMS_CONFIG").and_then(|p| {
            match gateway::UpstreamGateway::from_file(std::path::Path::new(&p)) {
                Ok(gw) => {
                    tracing::info!(path = ?p, upstreams = gw.statuses().len(), "loaded upstream vLLM gateway config");
                    Some(Arc::new(gw))
                }
                Err(err) => {
                    tracing::error!(path = ?p, error = %err, "failed to load EMBEDROUTE_UPSTREAMS_CONFIG");
                    None
                }
            }
        });
        let tenants = std::env::var_os("EMBEDROUTE_TENANTS_CONFIG").and_then(|p| {
            match tenant::TenantRegistry::from_file(std::path::Path::new(&p)) {
                Ok(reg) => {
                    tracing::info!(path = ?p, tenants = reg.len(), "loaded multi-tenant key registry");
                    Some(Arc::new(reg))
                }
                Err(err) => {
                    tracing::error!(path = ?p, error = %err, "failed to load EMBEDROUTE_TENANTS_CONFIG");
                    None
                }
            }
        });
        let ha_lease = ha::LeaseElector::from_env().map(Arc::new);
        let redact_pii = std::env::var("EMBEDROUTE_REDACT_PII")
            .ok()
            .is_some_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            });
        Self {
            request_timeout: cfg
                .request_timeout_ms
                .filter(|&ms| ms > 0)
                .map(Duration::from_millis),
            inflight: cfg
                .max_inflight
                .filter(|&cap| cap > 0)
                .map(|cap| Arc::new(Semaphore::new(cap))),
            api_key,
            admin_key,
            rate_limiter: cfg
                .rate_limit_rps
                .filter(|&r| r > 0.0 && r.is_finite())
                .map(TokenBucketLimiter::new),
            cors_origins: cfg
                .cors_origins
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(Arc::from),
            replication,
            replication_lag_generations: Arc::new(AtomicU64::new(0)),
            gateway,
            tenants,
            ha_lease,
            metrics: Arc::new(metrics::GatewayMetrics::default()),
            redact_pii,
        }
    }

    pub fn replication_lag_generations(&self) -> u64 {
        self.replication_lag_generations.load(Ordering::Relaxed)
    }
}

pub fn verify_bearer(expected: Option<&str>, header_val: Option<&str>) -> bool {
    let Some(exp) = expected else {
        return true;
    };
    let Some(raw) = header_val else {
        return false;
    };
    let token = raw
        .strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .unwrap_or(raw)
        .trim();
    let a = token.as_bytes();
    let b = exp.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn encode_f32_base64(values: &[f32]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub http_addr: String,
    pub grpc_addr: String,
    pub model_path: PathBuf,
    pub vocab_path: PathBuf,
    pub routes_path: PathBuf,
    pub config_path: Option<PathBuf>,
    pub arch: Option<String>,
    pub precision: String,
    pub pooling: Option<PoolingStrategy>,
    pub max_seq_len: usize,
    pub force_cpu: bool,
    pub model_name: String,
    pub batch_max_size: usize,
    pub batch_window_ms: u64,
    #[serde(default)]
    pub query_prefix: Option<String>,
    #[serde(default)]
    pub document_prefix: Option<String>,
    #[serde(default)]
    pub exact_cache_capacity: Option<usize>,
    #[serde(default)]
    pub semantic_cache_capacity: Option<usize>,
    #[serde(default)]
    pub semantic_cache_threshold: Option<f32>,
    #[serde(default)]
    pub route_index_path: Option<PathBuf>,
    #[serde(default)]
    pub route_state_path: Option<PathBuf>,
    #[serde(default)]
    pub max_inflight: Option<usize>,
    #[serde(default)]
    pub request_timeout_ms: Option<u64>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub admin_key: Option<String>,
    #[serde(default)]
    pub ivf_clusters: Option<usize>,
    #[serde(default)]
    pub ivf_nprobe: Option<usize>,
    #[serde(default)]
    pub models_config_path: Option<PathBuf>,
    #[serde(default)]
    pub batch_max_tokens: Option<usize>,
    #[serde(default)]
    pub max_loaded_models: Option<usize>,
    #[serde(default)]
    pub hybrid_alpha: Option<f32>,
    #[serde(default)]
    pub rate_limit_rps: Option<f64>,
    #[serde(default)]
    pub cors_origins: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelEntrySpec {
    pub id: String,
    pub model_path: PathBuf,
    #[serde(default)]
    pub vocab_path: Option<PathBuf>,
    #[serde(default)]
    pub config_path: Option<PathBuf>,
    #[serde(default)]
    pub arch: Option<String>,
    #[serde(default)]
    pub precision: Option<String>,
    #[serde(default)]
    pub pooling: Option<PoolingStrategy>,
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub force_cpu: Option<bool>,
    #[serde(default)]
    pub adapter: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoadedModelInfo {
    pub id: String,
    pub arch: &'static str,
    pub precision: &'static str,
    pub dim: usize,
    pub is_default: bool,
    pub supports_chat: bool,
    pub weight_bytes: Option<usize>,
}

#[derive(Clone)]
pub struct ModelRegistry {
    default_id: Arc<RwLock<String>>,
    models: Arc<RwLock<HashMap<String, Arc<backend::BertEmbedder>>>>,
    lru_order: Arc<Mutex<VecDeque<String>>>,
    max_models: Option<usize>,
}

impl ModelRegistry {
    pub fn new(default_embedder: Arc<backend::BertEmbedder>) -> Self {
        Self::with_capacity(default_embedder, None)
    }

    pub fn with_capacity(
        default_embedder: Arc<backend::BertEmbedder>,
        max_models: Option<usize>,
    ) -> Self {
        let id = default_embedder.model_name().to_string();
        let mut map = HashMap::new();
        map.insert(id.clone(), default_embedder);
        let mut lru = VecDeque::new();
        lru.push_back(id.clone());
        Self {
            default_id: Arc::new(RwLock::new(id)),
            models: Arc::new(RwLock::new(map)),
            lru_order: Arc::new(Mutex::new(lru)),
            max_models: max_models.filter(|&c| c > 0),
        }
    }

    fn touch_lru(&self, id: &str) {
        if let Ok(mut q) = self.lru_order.lock() {
            q.retain(|existing| existing != id);
            q.push_back(id.to_string());
        }
    }

    pub fn register(
        &self,
        id: impl Into<String>,
        embedder: Arc<backend::BertEmbedder>,
    ) -> Result<(), ServerError> {
        let key = id.into();
        let mut map = self
            .models
            .write()
            .map_err(|_| ServerError::RouterPoisoned)?;
        let default_id = self
            .default_id
            .read()
            .map_err(|_| ServerError::RouterPoisoned)?
            .clone();
        map.insert(key.clone(), embedder);
        let mut q = self
            .lru_order
            .lock()
            .map_err(|_| ServerError::RouterPoisoned)?;
        q.retain(|existing| existing != &key);
        q.push_back(key.clone());
        if let Some(cap) = self.max_models {
            while map.len() > cap {
                let Some(pos) = q
                    .iter()
                    .position(|cand| *cand != default_id && *cand != key)
                else {
                    break;
                };
                if let Some(evicted) = q.remove(pos) {
                    map.remove(&evicted);
                }
            }
        }
        Ok(())
    }

    pub fn unregister(&self, id: &str) -> Result<bool, ServerError> {
        let default_id = self
            .default_id
            .read()
            .map_err(|_| ServerError::RouterPoisoned)?
            .clone();
        if id == default_id {
            return Err(embedroute_core::CoreError::InvalidConfig(
                "cannot unload the default active model".to_string(),
            )
            .into());
        }
        let mut map = self
            .models
            .write()
            .map_err(|_| ServerError::RouterPoisoned)?;
        let existed = map.remove(id).is_some();
        if existed && let Ok(mut q) = self.lru_order.lock() {
            q.retain(|existing| existing != id);
        }
        Ok(existed)
    }

    pub fn resolve(&self, model: Option<&str>) -> Option<Arc<backend::BertEmbedder>> {
        let map = self.models.read().ok()?;
        let trimmed = model.map(str::trim).filter(|s| !s.is_empty());
        if let Some(id) = trimmed {
            let found = map.get(id).cloned();
            drop(map);
            if found.is_some() {
                self.touch_lru(id);
            }
            return found;
        }
        let default_id = self.default_id.read().ok()?;
        map.get(&*default_id)
            .cloned()
            .or_else(|| map.values().next().cloned())
    }

    pub fn default_embedder(&self) -> Arc<backend::BertEmbedder> {
        self.resolve(None)
            .expect("model registry contains at least default embedder")
    }

    pub fn list(&self) -> Vec<String> {
        let Ok(map) = self.models.read() else {
            return Vec::new();
        };
        let mut ids: Vec<String> = map.keys().cloned().collect();
        ids.sort();
        ids
    }

    pub fn details(&self) -> Vec<LoadedModelInfo> {
        let Ok(map) = self.models.read() else {
            return Vec::new();
        };
        let default_id = self
            .default_id
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let mut out: Vec<LoadedModelInfo> = map
            .iter()
            .map(|(id, emb)| LoadedModelInfo {
                id: id.clone(),
                arch: emb.arch_kind(),
                precision: emb.precision_kind(),
                dim: emb.dim(),
                is_default: id == &default_id,
                supports_chat: emb.supports_chat(),
                weight_bytes: emb.weight_bytes(),
            })
            .collect();
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    pub fn register_manifest_file(
        &self,
        base: &ServerConfig,
        path: &std::path::Path,
    ) -> Result<usize, ServerError> {
        let raw = std::fs::read(path)?;
        let specs: Vec<ModelEntrySpec> = serde_json::from_slice(&raw)?;
        let mut loaded = 0_usize;
        for spec in &specs {
            let emb = build_embedder_from_spec(Some(base), spec)?;
            self.register(spec.id.clone(), emb)?;
            loaded += 1;
        }
        Ok(loaded)
    }
}

pub fn deterministic_vision_pixels(channels: usize, image_size: usize) -> Vec<f32> {
    let len = channels
        .saturating_mul(image_size)
        .saturating_mul(image_size);
    (0..len).map(|i| ((i % 29) as f32) * 0.04 - 0.56).collect()
}

fn is_vision_arch_tag(tag: &str) -> bool {
    matches!(
        tag,
        "vit" | "siglip" | "siglip_vision_model" | "clip" | "clip_vision_model"
    ) || tag.starts_with("vit_")
}

pub fn inspect_checkpoint_arch(
    model_path: &std::path::Path,
    config_path: Option<&std::path::Path>,
    arch_override: Option<&str>,
) -> (&'static str, String) {
    if let Some(raw) = arch_override.map(str::trim).filter(|s| !s.is_empty()) {
        let low = raw.to_ascii_lowercase();
        if is_vision_arch_tag(&low) {
            return ("vision", low);
        }
        return ("text", low);
    }

    let cfg_path = config_path
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| model_path.with_file_name("config.json"));
    if let Ok(raw) = std::fs::read_to_string(&cfg_path)
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        let model_type = v
            .get("model_type")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .unwrap_or("")
            .to_ascii_lowercase();
        let has_tokenizer = model_path.with_file_name("tokenizer.json").is_file()
            || model_path.with_file_name("vocab.txt").is_file();
        if is_vision_arch_tag(&model_type)
            || (v.get("vision_config").is_some() && v.get("vocab_size").is_none() && !has_tokenizer)
        {
            let arch = if model_type.is_empty() {
                "vit".to_string()
            } else {
                model_type
            };
            return ("vision", arch);
        }
        if !model_type.is_empty() {
            return ("text", model_type);
        }
    }

    ("text", "bert".to_string())
}

pub fn build_embedder_from_spec(
    base: Option<&ServerConfig>,
    spec: &ModelEntrySpec,
) -> Result<Arc<backend::BertEmbedder>, ServerError> {
    let (kind, arch) = inspect_checkpoint_arch(
        &spec.model_path,
        spec.config_path.as_deref(),
        spec.arch.as_deref(),
    );
    if kind == "vision" {
        return Err(embedroute_core::CoreError::InvalidConfig(format!(
            "checkpoint uses vision architecture ('{arch}'); load it via Vision Studio (/vision -> POST /v1/vision/models/load)"
        ))
        .into());
    }
    let vocab_path = if let Some(p) = &spec.vocab_path {
        p.clone()
    } else if spec.model_path.with_file_name("tokenizer.json").is_file() {
        spec.model_path.with_file_name("tokenizer.json")
    } else if spec.model_path.with_file_name("vocab.txt").is_file() {
        spec.model_path.with_file_name("vocab.txt")
    } else if let Some(b) = base {
        b.vocab_path.clone()
    } else {
        return Err(embedroute_core::CoreError::InvalidConfig(
            "vocab_path is required when tokenizer.json/vocab.txt is absent".to_string(),
        )
        .into());
    };
    let entry_cfg = ServerConfig {
        http_addr: base.map_or_else(|| "0.0.0.0:8080".to_string(), |b| b.http_addr.clone()),
        grpc_addr: base.map_or_else(|| "0.0.0.0:50051".to_string(), |b| b.grpc_addr.clone()),
        model_path: spec.model_path.clone(),
        vocab_path,
        routes_path: base.map_or_else(PathBuf::new, |b| b.routes_path.clone()),
        config_path: spec.config_path.clone(),
        arch: spec.arch.clone(),
        precision: spec
            .precision
            .clone()
            .unwrap_or_else(|| base.map_or_else(|| "f32".to_string(), |b| b.precision.clone())),
        pooling: spec.pooling.or_else(|| base.and_then(|b| b.pooling)),
        max_seq_len: spec
            .max_seq_len
            .unwrap_or_else(|| base.map_or(128, |b| b.max_seq_len)),
        force_cpu: spec
            .force_cpu
            .unwrap_or_else(|| base.is_some_and(|b| b.force_cpu)),
        model_name: spec.id.clone(),
        batch_max_size: base.map_or(32, |b| b.batch_max_size),
        batch_window_ms: base.map_or(2, |b| b.batch_window_ms),
        query_prefix: None,
        document_prefix: None,
        exact_cache_capacity: None,
        semantic_cache_capacity: None,
        semantic_cache_threshold: None,
        route_index_path: None,
        route_state_path: None,
        max_inflight: None,
        request_timeout_ms: None,
        api_key: None,
        admin_key: None,
        ivf_clusters: None,
        ivf_nprobe: None,
        models_config_path: None,
        batch_max_tokens: base.and_then(|b| b.batch_max_tokens),
        max_loaded_models: None,
        hybrid_alpha: base.and_then(|b| b.hybrid_alpha),
        rate_limit_rps: None,
        cors_origins: None,
    };
    Ok(Arc::new(build_embedder_from_config_with_adapter(
        &entry_cfg,
        spec.adapter.as_deref(),
    )?))
}

#[derive(Debug, Clone, Serialize)]
pub struct VisionModelInfo {
    pub id: String,
    pub arch: &'static str,
    pub precision: &'static str,
    pub image_size: usize,
    pub patch_size: usize,
    pub num_channels: usize,
    pub output_dim: usize,
}

#[derive(Clone, Default)]
pub struct VisionRegistry {
    models: Arc<RwLock<HashMap<String, Arc<backend::VisionEmbedder>>>>,
}

impl VisionRegistry {
    pub fn register(
        &self,
        id: impl Into<String>,
        embedder: Arc<backend::VisionEmbedder>,
    ) -> Result<(), ServerError> {
        let mut map = self
            .models
            .write()
            .map_err(|_| ServerError::RouterPoisoned)?;
        map.insert(id.into(), embedder);
        Ok(())
    }

    pub fn resolve(&self, model: Option<&str>) -> Option<Arc<backend::VisionEmbedder>> {
        let map = self.models.read().ok()?;
        let trimmed = model.map(str::trim).filter(|s| !s.is_empty());
        if let Some(id) = trimmed {
            return map.get(id).cloned();
        }
        let mut ids: Vec<&String> = map.keys().collect();
        ids.sort();
        ids.first().and_then(|k| map.get(*k).cloned())
    }

    pub fn details(&self) -> Vec<VisionModelInfo> {
        let Ok(map) = self.models.read() else {
            return Vec::new();
        };
        let mut out: Vec<VisionModelInfo> = map
            .iter()
            .map(|(id, emb)| VisionModelInfo {
                id: id.clone(),
                arch: emb.arch_kind(),
                precision: emb.precision_kind(),
                image_size: emb.image_size(),
                patch_size: emb.patch_size(),
                num_channels: emb.num_channels(),
                output_dim: emb.output_dim(),
            })
            .collect();
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionEntrySpec {
    pub id: String,
    pub model_path: PathBuf,
    #[serde(default)]
    pub config_path: Option<PathBuf>,
    #[serde(default)]
    pub precision: Option<String>,
    #[serde(default)]
    pub force_cpu: Option<bool>,
    #[serde(default)]
    pub adapter: Option<String>,
}

pub fn build_vision_embedder_from_spec(
    spec: &VisionEntrySpec,
) -> Result<Arc<backend::VisionEmbedder>, ServerError> {
    let cfg_path = spec
        .config_path
        .clone()
        .unwrap_or_else(|| spec.model_path.with_file_name("config.json"));
    let cfg = VitConfig::from_hf_config_file(&cfg_path)?;
    let weights = VitWeights::from_safetensors_file(&spec.model_path, cfg)?;
    let precision = parse_weight_precision(spec.precision.as_deref().unwrap_or("f32"))?;
    let emb = backend::VisionEmbedder::from_vit_weights_with_adapter(
        weights,
        &spec.id,
        precision,
        spec.force_cpu.unwrap_or(false),
        spec.adapter.as_deref(),
    )?;
    Ok(Arc::new(emb))
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkRow {
    pub model: String,
    pub adapter: String,
    pub backend: String,
    pub precision: String,
    pub batch_size: usize,
    pub iters: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub vec_per_sec: f64,
    pub speedup_vs_cpu: Option<f64>,
    pub cosine_similarity: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkSuiteReport {
    pub model: String,
    pub dim: usize,
    pub adapter: String,
    pub rows: Vec<BenchmarkRow>,
    pub markdown: String,
}

fn collect_latency_stats(
    batch_size: usize,
    iters: usize,
    warmup: usize,
    mut step: impl FnMut() -> Result<(), ServerError>,
) -> Result<(f64, f64, f64), ServerError> {
    let iters = iters.max(1);
    let bs = batch_size.max(1);
    for _ in 0..warmup {
        step()?;
    }
    let mut times_ms = Vec::with_capacity(iters);
    let wall_t0 = std::time::Instant::now();
    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        step()?;
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_secs = wall_t0.elapsed().as_secs_f64().max(1e-9);
    times_ms.sort_by(f64::total_cmp);
    let p50 = times_ms[times_ms.len() / 2];
    let p95 = times_ms[(times_ms.len() * 95 / 100).min(times_ms.len() - 1)];
    let throughput = ((iters * bs) as f64) / total_secs;
    Ok((p50, p95, throughput))
}

fn measure_batch_latency(
    embedder: &backend::BertEmbedder,
    batch_size: usize,
    iters: usize,
) -> Result<(f64, f64, f64), ServerError> {
    const SAMPLES: [&str; 4] = [
        "Compile hardware-agnostic WGSL compute shaders on Vulkan and Metal.",
        "Semantic caching and clustered IVF routing for low-latency LLM gateways.",
        "Group-wise INT4 weight compression with PagedAttention KV-cache reuse.",
        "Reset billing subscription invoice and update corporate card details.",
    ];
    let inputs: Vec<&str> = (0..batch_size.max(1))
        .map(|i| SAMPLES[i % SAMPLES.len()])
        .collect();
    collect_latency_stats(batch_size, iters, 2, || {
        embedder
            .embed_batch(&inputs)
            .map(|_| ())
            .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()).into())
    })
}

fn format_benchmark_markdown(rows: &[BenchmarkRow]) -> String {
    let mut out = String::from(
        "| Precision | Batch | p50 (ms) | p95 (ms) | Throughput (vec/s) | vs CPU | Cos |\n\
         | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for r in rows {
        let speedup = r
            .speedup_vs_cpu
            .map_or_else(|| "-".to_string(), |s| format!("{s:.2}x"));
        let cos = r
            .cosine_similarity
            .map_or_else(|| "-".to_string(), |c| format!("{c:.5}"));
        out.push_str(&format!(
            "| `{}` | `{}` | `{:.2}` | `{:.2}` | `{:.1}` | `{}` | `{}` |\n",
            r.precision, r.batch_size, r.p50_ms, r.p95_ms, r.vec_per_sec, speedup, cos
        ));
    }
    out
}

fn run_vision_benchmark_matrix(
    base: Option<&ServerConfig>,
    spec: &ModelEntrySpec,
    precisions: &[String],
    _batch_sizes: &[usize],
    iters: usize,
    include_cpu: bool,
) -> Result<BenchmarkSuiteReport, ServerError> {
    const VISION_BATCH: usize = 1;
    let cpu_spec = VisionEntrySpec {
        id: spec.id.clone(),
        model_path: spec.model_path.clone(),
        config_path: spec.config_path.clone(),
        precision: Some("f32".to_string()),
        force_cpu: Some(true),
        adapter: None,
    };
    let cpu_ref = build_vision_embedder_from_spec(&cpu_spec)?;
    let pixels = deterministic_vision_pixels(cpu_ref.num_channels(), cpu_ref.image_size());
    let cpu_vec = cpu_ref
        .embed_image(&pixels)
        .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()))?;

    let mut cpu_p50 = None;
    let mut rows = Vec::new();
    if include_cpu {
        let (p50, p95, throughput) = collect_latency_stats(VISION_BATCH, 1, 0, || {
            cpu_ref
                .embed_image(&pixels)
                .map(|_| ())
                .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()).into())
        })?;
        cpu_p50 = Some(p50);
        rows.push(BenchmarkRow {
            model: cpu_ref.model_name().to_string(),
            adapter: "cpu_reference".to_string(),
            backend: "cpu".to_string(),
            precision: "cpu_f32".to_string(),
            batch_size: VISION_BATCH,
            iters: 1,
            p50_ms: p50,
            p95_ms: p95,
            vec_per_sec: throughput,
            speedup_vs_cpu: Some(1.0),
            cosine_similarity: Some(1.0),
        });
    }

    let mut dim = cpu_ref.output_dim();
    let mut adapter = cpu_ref.adapter_name().to_string();
    let force_cpu = spec
        .force_cpu
        .unwrap_or_else(|| base.is_some_and(|b| b.force_cpu));
    let gpu_iters = iters.clamp(1, 3);

    for prec in precisions {
        let gpu_spec = VisionEntrySpec {
            id: spec.id.clone(),
            model_path: spec.model_path.clone(),
            config_path: spec.config_path.clone(),
            precision: Some(prec.clone()),
            force_cpu: Some(force_cpu),
            adapter: spec.adapter.clone(),
        };
        let Ok(emb) = build_vision_embedder_from_spec(&gpu_spec) else {
            continue;
        };
        dim = emb.output_dim();
        adapter = emb.adapter_name().to_string();
        let gpu_vec = emb
            .embed_image(&pixels)
            .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()))?;
        let cos: f32 = cpu_vec.iter().zip(gpu_vec.iter()).map(|(a, b)| a * b).sum();
        let (p50, p95, throughput) = collect_latency_stats(VISION_BATCH, gpu_iters, 0, || {
            emb.embed_image(&pixels)
                .map(|_| ())
                .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()).into())
        })?;
        let speedup = cpu_p50.map(|cpu_ms| cpu_ms / p50.max(1e-6));
        rows.push(BenchmarkRow {
            model: emb.model_name().to_string(),
            adapter: emb.adapter_name().to_string(),
            backend: if force_cpu { "cpu" } else { "gpu" }.to_string(),
            precision: emb.precision_kind().to_string(),
            batch_size: VISION_BATCH,
            iters: gpu_iters,
            p50_ms: p50,
            p95_ms: p95,
            vec_per_sec: throughput,
            speedup_vs_cpu: speedup,
            cosine_similarity: Some(cos),
        });
    }

    let markdown = format_benchmark_markdown(&rows);
    Ok(BenchmarkSuiteReport {
        model: spec.id.clone(),
        dim,
        adapter,
        rows,
        markdown,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalBenchmarkRow {
    pub model: String,
    pub adapter: String,
    pub backend: String,
    pub precision: String,
    pub mode: String,
    pub documents: usize,
    pub queries: usize,
    pub iters: usize,
    pub recall_at_1: f64,
    pub recall_at_5: f64,
    pub recall_at_10: f64,
    pub ndcg_at_10: f64,
    pub mrr: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub queries_per_sec: f64,
    pub weight_bytes: Option<usize>,
    pub index_bytes: usize,
    pub process_rss_bytes: Option<u64>,
    #[serde(default)]
    pub scratch_bytes: Option<u64>,
    #[serde(default)]
    pub kv_cache_bytes: Option<u64>,
    #[serde(default)]
    pub peak_vram_estimate_bytes: Option<u64>,
    #[serde(default)]
    pub rerank: RetrievalRerankStrategy,
    #[serde(default)]
    pub rerank_top_k: Option<usize>,
    #[serde(default)]
    pub stages: Vec<RetrievalStageReport>,
}

fn retrieval_memory_breakdown(
    embedder: &backend::BertEmbedder,
) -> (Option<u64>, Option<u64>, Option<u64>) {
    match embedder.memory_breakdown() {
        Some(bd) => (
            Some(bd.scratch_bytes),
            Some(bd.kv_cache_bytes),
            Some(bd.peak_vram_estimate_bytes()),
        ),
        None => (None, None, None),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalBenchmarkReport {
    pub model: String,
    pub dim: usize,
    pub adapter: String,
    pub rows: Vec<RetrievalBenchmarkRow>,
    pub markdown: String,
}

struct CachedMaxSimReranker<'a> {
    embedder: &'a backend::BertEmbedder,
    cache: Mutex<HashMap<String, Vec<f32>>>,
}

impl<'a> CachedMaxSimReranker<'a> {
    fn new(embedder: &'a backend::BertEmbedder) -> Self {
        Self {
            embedder,
            cache: Mutex::new(HashMap::new()),
        }
    }

    fn get_or_encode(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, RouterError> {
        let mut missing_texts: Vec<&str> = Vec::new();
        {
            let guard = self.cache.lock().map_err(|_| RouterError::CachePoisoned)?;
            for &text in texts {
                if !guard.contains_key(text) && !missing_texts.contains(&text) {
                    missing_texts.push(text);
                }
            }
        }
        if !missing_texts.is_empty() {
            let encoded = self.embedder.encode_hidden_norm(&missing_texts)?;
            let mut guard = self.cache.lock().map_err(|_| RouterError::CachePoisoned)?;
            for (text, vec) in missing_texts.into_iter().zip(encoded) {
                guard.insert(text.to_string(), vec);
            }
        }
        let guard = self.cache.lock().map_err(|_| RouterError::CachePoisoned)?;
        Ok(texts
            .iter()
            .map(|&t| guard.get(t).cloned().unwrap_or_default())
            .collect())
    }
}

impl RetrievalReranker for CachedMaxSimReranker<'_> {
    fn rerank_candidates(
        &self,
        query: &str,
        documents: &[String],
        top_k: usize,
        strategy: RetrievalRerankStrategy,
    ) -> Result<Vec<(usize, f32)>, RouterError> {
        if strategy != RetrievalRerankStrategy::MaxSim {
            return self
                .embedder
                .rerank_candidates(query, documents, top_k, strategy);
        }
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let mut all_texts = Vec::with_capacity(documents.len() + 1);
        all_texts.push(query);
        for d in documents {
            all_texts.push(d.as_str());
        }
        let encoded = self.get_or_encode(&all_texts)?;
        let q_toks = &encoded[0];
        let doc_refs: Vec<&[f32]> = encoded[1..].iter().map(Vec::as_slice).collect();
        let scores = self.embedder.score_maxsim_preencoded(q_toks, &doc_refs)?;
        let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(top_k);
        Ok(ranked)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_retrieval_benchmark(
    base: Option<&ServerConfig>,
    spec: &ModelEntrySpec,
    precisions: &[String],
    modes: &[RetrievalMode],
    corpus: &RetrievalCorpus,
    iters: usize,
    include_cpu: bool,
    rerank: RetrievalRerankStrategy,
    rerank_top_k: usize,
) -> Result<RetrievalBenchmarkReport, ServerError> {
    let mut rows = Vec::new();
    let mut dim = 0;
    let mut adapter = "cpu_reference".to_string();
    let effective_rerank_top_k = if rerank == RetrievalRerankStrategy::None {
        None
    } else {
        Some(rerank_top_k.clamp(1, corpus.documents.len().max(1)))
    };
    let rerank_k = effective_rerank_top_k.unwrap_or(0);

    if include_cpu {
        let mut cpu_spec = spec.clone();
        cpu_spec.precision = Some("f32".to_string());
        cpu_spec.force_cpu = Some(true);
        let cpu_emb = build_embedder_from_spec(base, &cpu_spec)?;
        dim = cpu_emb.dim();
        let cpu_cached_maxsim = (rerank == RetrievalRerankStrategy::MaxSim)
            .then(|| CachedMaxSimReranker::new(&cpu_emb));
        let cpu_reranker: Option<&dyn RetrievalReranker> = match rerank {
            RetrievalRerankStrategy::None => None,
            RetrievalRerankStrategy::MaxSim => cpu_cached_maxsim
                .as_ref()
                .map(|r| r as &dyn RetrievalReranker),
            RetrievalRerankStrategy::CrossEncoder => Some(&*cpu_emb as &dyn RetrievalReranker),
        };
        for &mode in modes {
            let out = evaluate_retrieval_corpus_with_reranker(
                &*cpu_emb,
                corpus,
                mode,
                iters.min(5),
                cpu_reranker,
                rerank,
                rerank_k,
            )?;
            let (scratch_bytes, kv_cache_bytes, peak_vram_estimate_bytes) =
                retrieval_memory_breakdown(&cpu_emb);
            rows.push(RetrievalBenchmarkRow {
                model: cpu_emb.model_name().to_string(),
                adapter: "cpu_reference".to_string(),
                backend: "cpu".to_string(),
                precision: "cpu_f32".to_string(),
                mode: out.mode,
                documents: out.documents,
                queries: out.queries,
                iters: out.iters,
                recall_at_1: out.quality.recall_at_1,
                recall_at_5: out.quality.recall_at_5,
                recall_at_10: out.quality.recall_at_10,
                ndcg_at_10: out.quality.ndcg_at_10,
                mrr: out.quality.mrr,
                p50_ms: out.p50_ms,
                p95_ms: out.p95_ms,
                queries_per_sec: out.queries_per_sec,
                weight_bytes: cpu_emb.weight_bytes(),
                index_bytes: out.index_bytes,
                process_rss_bytes: out.process_rss_bytes,
                scratch_bytes,
                kv_cache_bytes,
                peak_vram_estimate_bytes,
                rerank,
                rerank_top_k: effective_rerank_top_k,
                stages: out.stages,
            });
        }
    }

    let force_cpu = spec
        .force_cpu
        .unwrap_or_else(|| base.is_some_and(|b| b.force_cpu));
    for prec in precisions {
        let mut gpu_spec = spec.clone();
        gpu_spec.precision = Some(prec.clone());
        gpu_spec.force_cpu = Some(force_cpu);
        let Ok(emb) = build_embedder_from_spec(base, &gpu_spec) else {
            continue;
        };
        dim = emb.dim();
        adapter = emb.adapter_name().to_string();
        let emb_cached_maxsim =
            (rerank == RetrievalRerankStrategy::MaxSim).then(|| CachedMaxSimReranker::new(&emb));
        let emb_reranker: Option<&dyn RetrievalReranker> = match rerank {
            RetrievalRerankStrategy::None => None,
            RetrievalRerankStrategy::MaxSim => emb_cached_maxsim
                .as_ref()
                .map(|r| r as &dyn RetrievalReranker),
            RetrievalRerankStrategy::CrossEncoder => Some(&*emb as &dyn RetrievalReranker),
        };
        for &mode in modes {
            let out = evaluate_retrieval_corpus_with_reranker(
                &*emb,
                corpus,
                mode,
                iters,
                emb_reranker,
                rerank,
                rerank_k,
            )?;
            let (scratch_bytes, kv_cache_bytes, peak_vram_estimate_bytes) =
                retrieval_memory_breakdown(&emb);
            rows.push(RetrievalBenchmarkRow {
                model: emb.model_name().to_string(),
                adapter: emb.adapter_name().to_string(),
                backend: emb.backend_kind().to_string(),
                precision: emb.precision_kind().to_string(),
                mode: out.mode,
                documents: out.documents,
                queries: out.queries,
                iters: out.iters,
                recall_at_1: out.quality.recall_at_1,
                recall_at_5: out.quality.recall_at_5,
                recall_at_10: out.quality.recall_at_10,
                ndcg_at_10: out.quality.ndcg_at_10,
                mrr: out.quality.mrr,
                p50_ms: out.p50_ms,
                p95_ms: out.p95_ms,
                queries_per_sec: out.queries_per_sec,
                weight_bytes: emb.weight_bytes(),
                index_bytes: out.index_bytes,
                process_rss_bytes: out.process_rss_bytes,
                scratch_bytes,
                kv_cache_bytes,
                peak_vram_estimate_bytes,
                rerank,
                rerank_top_k: effective_rerank_top_k,
                stages: out.stages,
            });
        }
    }

    let markdown = format_retrieval_markdown(&rows);
    Ok(RetrievalBenchmarkReport {
        model: spec.id.clone(),
        dim,
        adapter,
        rows,
        markdown,
    })
}

fn format_retrieval_markdown(rows: &[RetrievalBenchmarkRow]) -> String {
    let mut out = String::from(
        "| Backend | Precision | Mode | Rerank | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR | dR@1 | dNDCG@10 | dMRR | p50 (ms) | p95 (ms) | q/s | Weights (MB) | Index (KB) |\n\
         | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for r in rows {
        let weights_mb = r
            .weight_bytes
            .map(|b| format!("{:.2}", b as f64 / (1024.0 * 1024.0)))
            .unwrap_or_else(|| "n/a".to_string());
        let rerank_label = match (r.rerank, r.rerank_top_k) {
            (RetrievalRerankStrategy::None, _) => "none".to_string(),
            (strategy, Some(k)) => format!("{}@{k}", strategy.as_str()),
            (strategy, None) => strategy.as_str().to_string(),
        };
        let (dr1, dndcg10, dmrr) = if let Some(stage2) = r.stages.get(1) {
            (
                format!("{:+.3}", stage2.delta_vs_first_stage.recall_at_1),
                format!("{:+.3}", stage2.delta_vs_first_stage.ndcg_at_10),
                format!("{:+.3}", stage2.delta_vs_first_stage.mrr),
            )
        } else {
            ("n/a".to_string(), "n/a".to_string(), "n/a".to_string())
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {} | {} | {} | {:.2} | {:.2} | {:.1} | {} | {:.1} |\n",
            r.backend,
            r.precision,
            r.mode,
            rerank_label,
            r.recall_at_1,
            r.recall_at_5,
            r.recall_at_10,
            r.ndcg_at_10,
            r.mrr,
            dr1,
            dndcg10,
            dmrr,
            r.p50_ms,
            r.p95_ms,
            r.queries_per_sec,
            weights_mb,
            r.index_bytes as f64 / 1024.0,
        ));
    }
    out
}

pub fn run_benchmark_matrix(
    base: Option<&ServerConfig>,
    spec: &ModelEntrySpec,
    precisions: &[String],
    batch_sizes: &[usize],
    iters: usize,
    include_cpu: bool,
) -> Result<BenchmarkSuiteReport, ServerError> {
    if inspect_checkpoint_arch(
        &spec.model_path,
        spec.config_path.as_deref(),
        spec.arch.as_deref(),
    )
    .0 == "vision"
    {
        return run_vision_benchmark_matrix(
            base,
            spec,
            precisions,
            batch_sizes,
            iters,
            include_cpu,
        );
    }
    const PARITY_PROMPT: &str = "EmbedRoute cross-hardware telemetry verification prompt";
    let mut cpu_spec = spec.clone();
    cpu_spec.precision = Some("f32".to_string());
    cpu_spec.force_cpu = Some(true);
    let cpu_ref = build_embedder_from_spec(base, &cpu_spec)?;
    let cpu_vec = cpu_ref
        .embed(PARITY_PROMPT)
        .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()))?;

    let mut cpu_p50_by_batch = HashMap::new();
    let mut rows = Vec::new();
    if include_cpu {
        for &bs in batch_sizes {
            let (p50, p95, throughput) = measure_batch_latency(&cpu_ref, bs, iters.min(5))?;
            cpu_p50_by_batch.insert(bs, p50);
            rows.push(BenchmarkRow {
                model: cpu_ref.model_name().to_string(),
                adapter: "cpu_reference".to_string(),
                backend: "cpu".to_string(),
                precision: "cpu_f32".to_string(),
                batch_size: bs,
                iters: iters.min(5),
                p50_ms: p50,
                p95_ms: p95,
                vec_per_sec: throughput,
                speedup_vs_cpu: Some(1.0),
                cosine_similarity: Some(1.0),
            });
        }
    }

    let mut dim = cpu_ref.dim();
    let mut adapter = cpu_ref.adapter_name().to_string();
    let force_cpu = spec
        .force_cpu
        .unwrap_or_else(|| base.is_some_and(|b| b.force_cpu));

    for prec in precisions {
        let mut gpu_spec = spec.clone();
        gpu_spec.precision = Some(prec.clone());
        gpu_spec.force_cpu = Some(force_cpu);
        let Ok(emb) = build_embedder_from_spec(base, &gpu_spec) else {
            continue;
        };
        dim = emb.dim();
        adapter = emb.adapter_name().to_string();
        let gpu_vec = emb
            .embed(PARITY_PROMPT)
            .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()))?;
        let cos: f32 = cpu_vec.iter().zip(gpu_vec.iter()).map(|(a, b)| a * b).sum();
        for &bs in batch_sizes {
            let (p50, p95, throughput) = measure_batch_latency(&emb, bs, iters)?;
            let speedup = cpu_p50_by_batch
                .get(&bs)
                .map(|cpu_ms| cpu_ms / p50.max(1e-6));
            rows.push(BenchmarkRow {
                model: emb.model_name().to_string(),
                adapter: emb.adapter_name().to_string(),
                backend: emb.backend_kind().to_string(),
                precision: emb.precision_kind().to_string(),
                batch_size: bs,
                iters,
                p50_ms: p50,
                p95_ms: p95,
                vec_per_sec: throughput,
                speedup_vs_cpu: speedup,
                cosine_similarity: Some(cos),
            });
        }
    }

    let markdown = format_benchmark_markdown(&rows);
    Ok(BenchmarkSuiteReport {
        model: spec.id.clone(),
        dim,
        adapter,
        rows,
        markdown,
    })
}

#[derive(Debug, Deserialize)]
pub struct RoutesManifest {
    #[serde(default)]
    pub generation: Option<u64>,
    pub fallback_route: Option<String>,
    pub exact_cache_capacity: Option<usize>,
    pub semantic_cache_capacity: Option<usize>,
    pub semantic_cache_threshold: Option<f32>,
    #[serde(default)]
    pub query_prefix: Option<String>,
    #[serde(default)]
    pub document_prefix: Option<String>,
    #[serde(default)]
    pub ivf_clusters: Option<usize>,
    #[serde(default)]
    pub ivf_nprobe: Option<usize>,
    #[serde(default)]
    pub hybrid_alpha: Option<f32>,
    pub routes: Vec<RouteDefinition>,
}

pub fn apply_matryoshka(
    vectors: Vec<Vec<f32>>,
    dimensions: Option<usize>,
    model_dim: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let Some(target) = dimensions else {
        return Ok(vectors);
    };
    if target == 0 || target > model_dim {
        return Err(format!(
            "dimensions {target} must be between 1 and model dimension {model_dim}"
        ));
    }
    Ok(vectors
        .into_iter()
        .map(|v| {
            if target == v.len() {
                v
            } else {
                embedroute_core::l2_normalize_cpu(&v[..target])
            }
        })
        .collect())
}

pub fn parse_weight_precision(raw: &str) -> Result<WeightPrecision, ServerError> {
    if raw.eq_ignore_ascii_case("f16_hw") || raw.eq_ignore_ascii_case("f16_auto") {
        Ok(WeightPrecision::F16Auto)
    } else if raw.eq_ignore_ascii_case("f16") || raw.eq_ignore_ascii_case("f16_packed") {
        Ok(WeightPrecision::F16Packed)
    } else if raw.eq_ignore_ascii_case("i8") || raw.eq_ignore_ascii_case("i8_packed") {
        Ok(WeightPrecision::I8Packed)
    } else if raw.eq_ignore_ascii_case("i4") || raw.eq_ignore_ascii_case("i4_packed") {
        Ok(WeightPrecision::I4Packed)
    } else if raw.eq_ignore_ascii_case("f32") || raw.is_empty() {
        Ok(WeightPrecision::F32)
    } else {
        Err(embedroute_core::CoreError::InvalidConfig(format!(
            "unsupported precision '{raw}', expected 'f32', 'f16', 'f16_hw', 'i8', or 'i4'"
        ))
        .into())
    }
}

pub fn resolve_model_config(cfg: &ServerConfig) -> Result<ModelConfig, ServerError> {
    if let Some(config_path) = &cfg.config_path {
        return Ok(ModelConfig::from_hf_config_file(config_path, cfg.pooling)?);
    }
    let sibling = cfg.model_path.with_file_name("config.json");
    if sibling.is_file() {
        return Ok(ModelConfig::from_hf_config_file(sibling, cfg.pooling)?);
    }
    let is_nomic = cfg
        .arch
        .as_deref()
        .is_some_and(|a| a.to_ascii_lowercase().contains("nomic"));
    if is_nomic {
        let mut nc = NomicConfig::nomic_embed_text_v1_5();
        if let Some(p) = cfg.pooling {
            nc.pooling = p;
        }
        Ok(ModelConfig::Nomic(nc))
    } else if cfg
        .arch
        .as_deref()
        .is_some_and(|a| a.to_ascii_lowercase().contains("modernbert"))
    {
        let mut mc = ModernBertConfig::modern_bert_base();
        if let Some(p) = cfg.pooling {
            mc.pooling = p;
        }
        Ok(ModelConfig::ModernBert(mc))
    } else if cfg.arch.as_deref().is_some_and(|a| {
        let l = a.to_ascii_lowercase();
        l.contains("qwen") || l.contains("llama") || l.contains("mistral") || l.contains("causal")
    }) {
        let mut mc = ModernBertConfig::modern_bert_base();
        mc.is_causal = true;
        mc.pooling = cfg.pooling.unwrap_or(PoolingStrategy::LastToken);
        Ok(ModelConfig::ModernBert(mc))
    } else if cfg
        .arch
        .as_deref()
        .is_some_and(|a| a.to_ascii_lowercase().contains("roberta"))
    {
        let mut bc = BertConfig::bge_small_en_v1_5();
        bc.max_position_embeddings = 514;
        bc.type_vocab_size = 1;
        bc.position_offset = 2;
        bc.pooling = cfg.pooling.unwrap_or(PoolingStrategy::Mean);
        Ok(ModelConfig::Bert(bc))
    } else {
        let mut bc = BertConfig::bge_small_en_v1_5();
        if let Some(p) = cfg.pooling {
            bc.pooling = p;
        }
        Ok(ModelConfig::Bert(bc))
    }
}

fn path_is_gguf(path: &std::path::Path) -> bool {
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return true;
    }
    if let Ok(mut file) = std::fs::File::open(path) {
        use std::io::Read;
        let mut magic = [0_u8; 4];
        if file.read_exact(&mut magic).is_ok() {
            return is_gguf_bytes(&magic);
        }
    }
    false
}

pub fn load_model_weights_auto(cfg: &ServerConfig) -> Result<ModelWeights, ServerError> {
    if path_is_gguf(&cfg.model_path) {
        let override_cfg = if let Some(config_path) = &cfg.config_path {
            match ModelConfig::from_hf_config_file(config_path, cfg.pooling)? {
                ModelConfig::ModernBert(c) => Some(c),
                _ => None,
            }
        } else {
            let sibling = cfg.model_path.with_file_name("config.json");
            if sibling.is_file() {
                match ModelConfig::from_hf_config_file(sibling, cfg.pooling)? {
                    ModelConfig::ModernBert(c) => Some(c),
                    _ => None,
                }
            } else {
                None
            }
        };
        let mut mb = load_modernbert_from_gguf_file(&cfg.model_path, override_cfg)?;
        if let Some(p) = cfg.pooling {
            mb.config.pooling = p;
        }
        return Ok(ModelWeights::ModernBert(Box::new(mb)));
    }
    let model_config = resolve_model_config(cfg)?;
    Ok(ModelWeights::from_safetensors_file(
        &cfg.model_path,
        model_config,
    )?)
}

pub fn load_server_components_auto(
    cfg: &ServerConfig,
) -> Result<(Arc<SemanticRouter>, Arc<backend::BertEmbedder>), ServerError> {
    let precision = parse_weight_precision(&cfg.precision)?;
    let weights = load_model_weights_auto(cfg)?;
    build_components_with_weights(cfg, weights, precision)
}

pub fn load_server_components(
    cfg: &ServerConfig,
    bert_config: BertConfig,
) -> Result<(Arc<SemanticRouter>, Arc<backend::BertEmbedder>), ServerError> {
    let precision = parse_weight_precision(&cfg.precision)?;
    let weights =
        ModelWeights::from_safetensors_file(&cfg.model_path, ModelConfig::Bert(bert_config))?;
    build_components_with_weights(cfg, weights, precision)
}

pub fn build_router_from_manifest(
    embedder: &Arc<backend::BertEmbedder>,
    manifest: RoutesManifest,
) -> Result<(Arc<SemanticRouter>, bool), ServerError> {
    build_router_from_manifest_with_index(embedder, manifest, None)
}

pub fn build_route_store_from_manifest(
    embedder: &Arc<backend::BertEmbedder>,
    manifest: RoutesManifest,
    state_path: Option<PathBuf>,
) -> Result<Arc<RouteStore>, ServerError> {
    let router_cfg = RouterConfig {
        fallback_route: manifest
            .fallback_route
            .unwrap_or_else(|| "fallback".to_string()),
        exact_cache_capacity: manifest.exact_cache_capacity.unwrap_or(1024),
        normalize_cache_keys: true,
        query_prefix: manifest.query_prefix,
        document_prefix: manifest.document_prefix,
        ivf_clusters: manifest.ivf_clusters.unwrap_or(0),
        ivf_nprobe: manifest.ivf_nprobe.unwrap_or(0),
        hybrid_alpha: manifest.hybrid_alpha.unwrap_or(0.0),
    };
    let mut store = match state_path {
        Some(path) => RouteStore::load_or_new(embedder.clone(), router_cfg, path)?,
        None => RouteStore::new(embedder.clone(), router_cfg, None),
    };
    if let Some(sem_cap) = manifest.semantic_cache_capacity.filter(|&c| c > 0) {
        let threshold = manifest.semantic_cache_threshold.unwrap_or(0.96);
        store = store.with_semantic_cache(sem_cap, threshold)?;
    }
    let scorer_embedder = embedder.clone();
    store = store.with_matrix_scorer_factory(Arc::new(move |matrix, num_utt| {
        scorer_embedder.create_cosine_scorer(matrix, num_utt)
    }))?;
    let seed_gen = Generation(manifest.generation.unwrap_or(1));
    store.seed_if_empty(manifest.routes, seed_gen)?;
    Ok(Arc::new(store))
}

pub fn build_router_from_manifest_with_index(
    embedder: &Arc<backend::BertEmbedder>,
    manifest: RoutesManifest,
    index_path: Option<&std::path::Path>,
) -> Result<(Arc<SemanticRouter>, bool), ServerError> {
    let router_cfg = RouterConfig {
        fallback_route: manifest
            .fallback_route
            .unwrap_or_else(|| "fallback".to_string()),
        exact_cache_capacity: manifest.exact_cache_capacity.unwrap_or(1024),
        normalize_cache_keys: true,
        query_prefix: manifest.query_prefix,
        document_prefix: manifest.document_prefix,
        ivf_clusters: manifest.ivf_clusters.unwrap_or(0),
        ivf_nprobe: manifest.ivf_nprobe.unwrap_or(0),
        hybrid_alpha: manifest.hybrid_alpha.unwrap_or(0.0),
    };
    let (mut router, _) = SemanticRouter::from_index_or_build(
        embedder.clone(),
        manifest.routes,
        router_cfg,
        index_path,
        embedder.model_name(),
    )?;
    if let Some(sem_cap) = manifest.semantic_cache_capacity.filter(|&c| c > 0) {
        let threshold = manifest.semantic_cache_threshold.unwrap_or(0.96);
        router = router.with_semantic_cache(sem_cap, threshold)?;
    }
    let mut uses_gpu_scorer = false;
    if router.num_utterances() >= 64
        && let Some(scorer) =
            embedder.create_cosine_scorer(router.utterance_matrix(), router.num_utterances())
    {
        router = router.with_matrix_scorer(scorer);
        uses_gpu_scorer = true;
    }

    Ok((Arc::new(router), uses_gpu_scorer))
}

fn build_embedder_from_config_with_adapter(
    cfg: &ServerConfig,
    adapter_selector: Option<&str>,
) -> Result<backend::BertEmbedder, ServerError> {
    let precision = parse_weight_precision(&cfg.precision)?;
    let weights = load_model_weights_auto(cfg)?;
    build_embedder_with_weights_and_adapter(cfg, weights, precision, adapter_selector)
}

fn build_embedder_with_weights(
    cfg: &ServerConfig,
    weights: ModelWeights,
    precision: WeightPrecision,
) -> Result<backend::BertEmbedder, ServerError> {
    build_embedder_with_weights_and_adapter(cfg, weights, precision, None)
}

fn build_embedder_with_weights_and_adapter(
    cfg: &ServerConfig,
    weights: ModelWeights,
    precision: WeightPrecision,
    adapter_selector: Option<&str>,
) -> Result<backend::BertEmbedder, ServerError> {
    let tokenizer = Arc::new(AnyTokenizer::from_file(&cfg.vocab_path)?);
    let mb_ref = match &weights {
        ModelWeights::ModernBert(mb) => Some((**mb).clone()),
        _ => None,
    };
    let mut raw_embedder = backend::BertEmbedder::from_model_weights_with_adapter(
        weights,
        tokenizer,
        cfg.max_seq_len,
        &cfg.model_name,
        precision,
        cfg.force_cpu,
        adapter_selector,
    )?
    .with_continuous_batching(
        cfg.batch_max_size,
        cfg.batch_max_tokens.unwrap_or(4096),
        cfg.batch_window_ms,
    );
    if !path_is_gguf(&cfg.model_path)
        && let Ok(Some(head)) =
            RerankHead::from_safetensors_file(&cfg.model_path, raw_embedder.dim())
    {
        raw_embedder = raw_embedder.with_rerank_head(head);
    }
    if !cfg.force_cpu
        && let Some(mb) = &mb_ref
        && mb.config.is_causal
    {
        if let Ok(raw_adapters) = std::env::var("EMBEDROUTE_ADAPTERS") {
            let selectors: Vec<&str> = raw_adapters
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if selectors.len() >= 2 {
                raw_embedder = raw_embedder.with_pipeline_adapters(mb, precision, &selectors)?;
            }
        }
        if let Some(draft_path) = std::env::var_os("EMBEDROUTE_DRAFT_MODEL").map(PathBuf::from) {
            let mut draft_cfg = cfg.clone();
            draft_cfg.model_path = draft_path;
            draft_cfg.config_path = None;
            if let Ok(ModelWeights::ModernBert(draft_mb)) = load_model_weights_auto(&draft_cfg) {
                raw_embedder = raw_embedder.with_draft_weights(&draft_mb, 4, precision)?;
            }
        }
    }
    Ok(raw_embedder)
}

fn build_components_with_weights(
    cfg: &ServerConfig,
    weights: ModelWeights,
    precision: WeightPrecision,
) -> Result<(Arc<SemanticRouter>, Arc<backend::BertEmbedder>), ServerError> {
    let embedder = Arc::new(build_embedder_with_weights(cfg, weights, precision)?);

    let manifest_bytes = std::fs::read(&cfg.routes_path)?;
    let mut manifest: RoutesManifest = serde_json::from_slice(&manifest_bytes)?;
    if cfg.query_prefix.is_some() {
        manifest.query_prefix = cfg.query_prefix.clone();
    }
    if cfg.document_prefix.is_some() {
        manifest.document_prefix = cfg.document_prefix.clone();
    }
    if cfg.exact_cache_capacity.is_some() {
        manifest.exact_cache_capacity = cfg.exact_cache_capacity;
    }
    if cfg.semantic_cache_capacity.is_some() {
        manifest.semantic_cache_capacity = cfg.semantic_cache_capacity;
    }
    if cfg.semantic_cache_threshold.is_some() {
        manifest.semantic_cache_threshold = cfg.semantic_cache_threshold;
    }
    if cfg.ivf_clusters.is_some() {
        manifest.ivf_clusters = cfg.ivf_clusters;
    }
    if cfg.ivf_nprobe.is_some() {
        manifest.ivf_nprobe = cfg.ivf_nprobe;
    }
    if cfg.hybrid_alpha.is_some() {
        manifest.hybrid_alpha = cfg.hybrid_alpha;
    }
    let (router, _) = build_router_from_manifest_with_index(
        &embedder,
        manifest,
        cfg.route_index_path.as_deref(),
    )?;

    Ok((router, embedder))
}

pub async fn serve_dual(
    http_addr: SocketAddr,
    grpc_addr: SocketAddr,
    router: Arc<SemanticRouter>,
    embedder: Arc<backend::BertEmbedder>,
) -> Result<(), ServerError> {
    serve_dual_with_routes_path(http_addr, grpc_addr, router, embedder, None).await
}

pub async fn serve_dual_with_routes_path(
    http_addr: SocketAddr,
    grpc_addr: SocketAddr,
    router: Arc<SemanticRouter>,
    embedder: Arc<backend::BertEmbedder>,
    routes_path: Option<PathBuf>,
) -> Result<(), ServerError> {
    serve_dual_with_runtime(
        http_addr,
        grpc_addr,
        router,
        embedder,
        routes_path,
        ServerRuntime::default(),
    )
    .await
}

pub async fn serve_dual_with_runtime(
    http_addr: SocketAddr,
    grpc_addr: SocketAddr,
    router: Arc<SemanticRouter>,
    embedder: Arc<backend::BertEmbedder>,
    routes_path: Option<PathBuf>,
    runtime: ServerRuntime,
) -> Result<(), ServerError> {
    let registry = ModelRegistry::new(embedder);
    serve_dual_with_registry(http_addr, grpc_addr, router, registry, routes_path, runtime).await
}

pub async fn serve_dual_with_registry(
    http_addr: SocketAddr,
    grpc_addr: SocketAddr,
    router: Arc<SemanticRouter>,
    registry: ModelRegistry,
    routes_path: Option<PathBuf>,
    runtime: ServerRuntime,
) -> Result<(), ServerError> {
    serve_dual_with_config(
        http_addr,
        grpc_addr,
        router,
        registry,
        routes_path,
        runtime,
        None,
    )
    .await
}

pub async fn serve_dual_with_config(
    http_addr: SocketAddr,
    grpc_addr: SocketAddr,
    router: Arc<SemanticRouter>,
    registry: ModelRegistry,
    routes_path: Option<PathBuf>,
    runtime: ServerRuntime,
    base_config: Option<Arc<ServerConfig>>,
) -> Result<(), ServerError> {
    let http_listener = tokio::net::TcpListener::bind(http_addr).await?;
    let grpc_listener = tokio::net::TcpListener::bind(grpc_addr).await?;

    let embedder = registry.default_embedder();
    let (hot_router, route_store) = if let Some(cfg) = base_config.as_deref()
        && let Some(state_path) = cfg.route_state_path.clone()
        && let Some(rp) = routes_path.as_deref()
    {
        let manifest_bytes = std::fs::read(rp)?;
        let mut manifest: RoutesManifest = serde_json::from_slice(&manifest_bytes)?;
        if cfg.query_prefix.is_some() {
            manifest.query_prefix = cfg.query_prefix.clone();
        }
        if cfg.document_prefix.is_some() {
            manifest.document_prefix = cfg.document_prefix.clone();
        }
        if cfg.exact_cache_capacity.is_some() {
            manifest.exact_cache_capacity = cfg.exact_cache_capacity;
        }
        if cfg.semantic_cache_capacity.is_some() {
            manifest.semantic_cache_capacity = cfg.semantic_cache_capacity;
        }
        if cfg.semantic_cache_threshold.is_some() {
            manifest.semantic_cache_threshold = cfg.semantic_cache_threshold;
        }
        if cfg.ivf_clusters.is_some() {
            manifest.ivf_clusters = cfg.ivf_clusters;
        }
        if cfg.ivf_nprobe.is_some() {
            manifest.ivf_nprobe = cfg.ivf_nprobe;
        }
        if cfg.hybrid_alpha.is_some() {
            manifest.hybrid_alpha = cfg.hybrid_alpha;
        }
        let store = build_route_store_from_manifest(&embedder, manifest, Some(state_path))?;
        let hr = HotRouter::with_generation(store.current_router()?, store.active_generation()?.0);
        (hr, Some(store))
    } else {
        (HotRouter::new(router), None)
    };
    let mut app_state = http::AppState::new(hot_router.clone(), embedder)
        .with_registry(registry.clone())
        .with_runtime(runtime.clone());
    let repl_task = if let Some(store) = route_store {
        app_state = app_state.with_route_store(store.clone());
        runtime.replication.clone().map(|repl_cfg| {
            spawn_replication_loop(
                repl_cfg,
                store,
                hot_router.clone(),
                runtime.replication_lag_generations.clone(),
            )
        })
    } else {
        None
    };
    let ha_task = runtime.ha_lease.clone().map(|lease| {
        let renew_every = Duration::from_millis((lease.ttl_ms() / 3).max(200));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(renew_every);
            loop {
                ticker.tick().await;
                if let Err(err) = lease.refresh_async().await {
                    tracing::warn!(error = %err, "HA lease refresh failed");
                }
            }
        })
    });
    app_state.routes_path = routes_path;
    if let Some(cfg) = base_config {
        app_state = app_state.with_base_config(cfg);
    }
    let app = http::build_http_router(app_state);
    let grpc_svc =
        grpc::EmbedRouteGrpcService::new(hot_router.clone(), registry.default_embedder())
            .with_registry(registry)
            .with_runtime(runtime);
    let grpc_health = grpc::GrpcHealthService::new(hot_router);

    let http_task = async move {
        axum::serve(http_listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
            .map_err(ServerError::Io)
    };
    let grpc_task = async move {
        TonicServer::builder()
            .add_service(grpc_svc)
            .add_service(grpc_health)
            .serve_with_incoming_shutdown(TcpIncoming::from(grpc_listener), shutdown_signal())
            .await
            .map_err(ServerError::Tonic)
    };

    let result = tokio::try_join!(http_task, grpc_task);
    if let Some(task) = repl_task {
        task.abort();
    }
    if let Some(task) = ha_task {
        task.abort();
    }
    result?;
    Ok(())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        let terminate = async {
            if let Ok(mut sig) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            {
                let _ = sig.recv().await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        tokio::select! {
            _ = ctrl_c => {},
            _ = terminate => {},
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_f32_base64_and_verifies_bearer() {
        let encoded = encode_f32_base64(&[1.0]);
        assert_eq!(encoded, "AACAPw==");
        assert!(verify_bearer(Some("secret-123"), Some("Bearer secret-123")));
        assert!(verify_bearer(Some("secret-123"), Some("bearer secret-123")));
        assert!(!verify_bearer(Some("secret-123"), Some("Bearer wrong")));
        assert!(!verify_bearer(Some("secret-123"), None));
        assert!(verify_bearer(None, None));
    }

    #[test]
    fn retrieval_benchmark_row_serializes_memory_breakdown_fields() {
        let row = RetrievalBenchmarkRow {
            model: "test-model".to_string(),
            adapter: "test-adapter".to_string(),
            backend: "gpu".to_string(),
            precision: "f32".to_string(),
            mode: "dense".to_string(),
            documents: 10,
            queries: 4,
            iters: 3,
            recall_at_1: 0.5,
            recall_at_5: 0.75,
            recall_at_10: 1.0,
            ndcg_at_10: 0.8,
            mrr: 0.65,
            p50_ms: 1.2,
            p95_ms: 2.3,
            queries_per_sec: 100.0,
            weight_bytes: Some(4096),
            index_bytes: 512,
            process_rss_bytes: Some(8192),
            scratch_bytes: Some(1024),
            kv_cache_bytes: Some(2048),
            peak_vram_estimate_bytes: Some(7168),
            rerank: RetrievalRerankStrategy::None,
            rerank_top_k: None,
            stages: Vec::new(),
        };
        let value = serde_json::to_value(&row).expect("serialize RetrievalBenchmarkRow");
        assert_eq!(
            value.get("scratch_bytes").and_then(|v| v.as_u64()),
            Some(1024)
        );
        assert_eq!(
            value.get("kv_cache_bytes").and_then(|v| v.as_u64()),
            Some(2048)
        );
        assert_eq!(
            value
                .get("peak_vram_estimate_bytes")
                .and_then(|v| v.as_u64()),
            Some(7168)
        );
        let roundtrip: RetrievalBenchmarkRow =
            serde_json::from_value(value).expect("deserialize RetrievalBenchmarkRow");
        assert_eq!(roundtrip.scratch_bytes, Some(1024));
        assert_eq!(roundtrip.kv_cache_bytes, Some(2048));
        assert_eq!(roundtrip.peak_vram_estimate_bytes, Some(7168));
    }

    mod replication_tests {
        use std::sync::atomic::AtomicUsize;

        use embedroute_core::ModernBertWeights;
        use embedroute_router::RouterError;
        use safetensors::tensor::{Dtype, TensorView, serialize};

        use super::*;

        struct KeywordEmbedder;

        impl TextEmbedder for KeywordEmbedder {
            fn dim(&self) -> usize {
                3
            }

            fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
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

        fn dummy_bert_embedder() -> Arc<backend::BertEmbedder> {
            let hf_cfg_json = r#"{
                "model_type": "qwen2",
                "vocab_size": 8,
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": 8,
                "max_position_embeddings": 16,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": true
            }"#;
            let cfg = match ModelConfig::from_hf_config_str(hf_cfg_json, None).unwrap() {
                ModelConfig::ModernBert(c) => c,
                _ => panic!("expected ModernBertConfig"),
            };
            let h = cfg.hidden_size;
            let inter = cfg.intermediate_size;
            let raw: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
                (
                    "model.embed_tokens.weight".into(),
                    vec![cfg.vocab_size, h],
                    vec![0.01; cfg.vocab_size * h],
                ),
                ("model.norm.weight".into(), vec![h], vec![1.0; h]),
                (
                    "model.layers.0.input_layernorm.weight".into(),
                    vec![h],
                    vec![1.0; h],
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight".into(),
                    vec![h, h],
                    vec![0.01; h * h],
                ),
                (
                    "model.layers.0.self_attn.q_proj.bias".into(),
                    vec![h],
                    vec![0.0; h],
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight".into(),
                    vec![h, h],
                    vec![0.01; h * h],
                ),
                (
                    "model.layers.0.self_attn.k_proj.bias".into(),
                    vec![h],
                    vec![0.0; h],
                ),
                (
                    "model.layers.0.self_attn.v_proj.weight".into(),
                    vec![h, h],
                    vec![0.01; h * h],
                ),
                (
                    "model.layers.0.self_attn.v_proj.bias".into(),
                    vec![h],
                    vec![0.0; h],
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight".into(),
                    vec![h, h],
                    vec![0.01; h * h],
                ),
                (
                    "model.layers.0.post_attention_layernorm.weight".into(),
                    vec![h],
                    vec![1.0; h],
                ),
                (
                    "model.layers.0.mlp.gate_proj.weight".into(),
                    vec![inter, h],
                    vec![0.01; inter * h],
                ),
                (
                    "model.layers.0.mlp.up_proj.weight".into(),
                    vec![inter, h],
                    vec![0.01; inter * h],
                ),
                (
                    "model.layers.0.mlp.down_proj.weight".into(),
                    vec![h, inter],
                    vec![0.01; h * inter],
                ),
            ];
            let byte_entries: Vec<(String, Vec<usize>, Vec<u8>)> = raw
                .into_iter()
                .map(|(n, s, v)| (n, s, v.into_iter().flat_map(f32::to_le_bytes).collect()))
                .collect();
            let mut tensors = HashMap::new();
            for (n, s, b) in &byte_entries {
                tensors.insert(
                    n.clone(),
                    TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
                );
            }
            let st_bytes = serialize(&tensors, None).unwrap();
            let weights = ModernBertWeights::from_safetensors_bytes(&st_bytes, cfg).unwrap();
            let tok_json = serde_json::json!({
                "model": {
                    "type": "WordPiece",
                    "unk_token": "[UNK]",
                    "vocab": { "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "a": 4, "b": 5, "c": 6, "d": 7 }
                }
            })
            .to_string();
            let tokenizer = Arc::new(AnyTokenizer::from_tokenizer_json_str(&tok_json).unwrap());
            Arc::new(
                backend::BertEmbedder::from_model_weights(
                    ModelWeights::ModernBert(Box::new(weights)),
                    tokenizer,
                    16,
                    "dummy-repl",
                    WeightPrecision::F32,
                    true,
                )
                .unwrap(),
            )
        }

        struct ReplicaNode {
            base_url: String,
            store: Arc<RouteStore>,
            hot_router: HotRouter,
            runtime: ServerRuntime,
            handle: tokio::task::JoinHandle<()>,
        }

        impl Drop for ReplicaNode {
            fn drop(&mut self) {
                self.handle.abort();
            }
        }

        async fn spawn_replica(
            store: Option<Arc<RouteStore>>,
            api_key: Option<&str>,
            dummy_emb: Arc<backend::BertEmbedder>,
        ) -> ReplicaNode {
            let (hot_router, fallback_store) = if let Some(s) = &store {
                (
                    HotRouter::with_generation(
                        s.current_router().unwrap(),
                        s.active_generation().unwrap().0,
                    ),
                    s.clone(),
                )
            } else {
                let s = Arc::new(RouteStore::new(
                    Arc::new(KeywordEmbedder),
                    RouterConfig::default(),
                    None,
                ));
                (HotRouter::new(s.current_router().unwrap()), s)
            };
            let runtime = ServerRuntime {
                api_key: api_key.map(Arc::from),
                ..ServerRuntime::default()
            };
            let mut app_state =
                http::AppState::new(hot_router.clone(), dummy_emb).with_runtime(runtime.clone());
            if let Some(s) = store {
                app_state = app_state.with_route_store(s);
            }
            let app = http::build_http_router(app_state);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            ReplicaNode {
                base_url: format!("http://{addr}"),
                store: fallback_store,
                hot_router,
                runtime,
                handle,
            }
        }

        fn temp_state_path(label: &str) -> (PathBuf, PathBuf) {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "embedroute_repl_{label}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let state = dir.join("routes.state.json");
            (dir, state)
        }

        fn auth_header(token: &str) -> String {
            format!("Bearer {token}")
        }

        #[tokio::test]
        async fn replication_fences_out_of_order_writes_and_invalidates_l1_l15_caches() {
            let dummy_emb = dummy_bert_embedder();
            let (p_dir, p_state) = temp_state_path("primary_fence");
            let (r_dir, r_state) = temp_state_path("replica_fence");

            let primary_store = Arc::new(
                RouteStore::load_or_new(
                    Arc::new(KeywordEmbedder),
                    RouterConfig::default(),
                    p_state,
                )
                .unwrap()
                .with_semantic_cache(16, 0.95)
                .unwrap(),
            );
            let replica_store = Arc::new(
                RouteStore::load_or_new(
                    Arc::new(KeywordEmbedder),
                    RouterConfig::default(),
                    r_state,
                )
                .unwrap()
                .with_semantic_cache(16, 0.95)
                .unwrap(),
            );

            let token = "repl-secret";
            let primary = spawn_replica(Some(primary_store), Some(token), dummy_emb.clone()).await;
            let replica = spawn_replica(Some(replica_store), Some(token), dummy_emb).await;
            let client = build_replication_client().unwrap();

            // Auth check: unauthenticated requests to /v1/routes/log and /v1/routes/replicate fail with 401.
            let unauth_log = client
                .get(format!("{}/v1/routes/log?since_gen=0", primary.base_url))
                .send()
                .await
                .unwrap();
            assert_eq!(unauth_log.status(), reqwest::StatusCode::UNAUTHORIZED);
            let unauth_repl = client
                .post(format!("{}/v1/routes/replicate", replica.base_url))
                .header(::http::header::CONTENT_TYPE, "application/json")
                .body(r#"{"mutations":[]}"#)
                .send()
                .await
                .unwrap();
            assert_eq!(unauth_repl.status(), reqwest::StatusCode::UNAUTHORIZED);

            // Push out-of-order batch directly to primary via POST /v1/routes/replicate: gen 2 then stale gen 1.
            let batch = http::ReplicateRoutesRequest {
                mutations: vec![
                    RouteMutation::Upsert {
                        generation: Generation(2),
                        route: RouteDefinition {
                            name: "billing".to_string(),
                            utterances: vec!["compile wgsl shader".to_string()],
                            threshold: 0.8,
                        },
                    },
                    RouteMutation::Upsert {
                        generation: Generation(1),
                        route: RouteDefinition {
                            name: "billing".to_string(),
                            utterances: vec!["check my invoice".to_string()],
                            threshold: 0.8,
                        },
                    },
                ],
            };
            let push_resp = client
                .post(format!("{}/v1/routes/replicate", primary.base_url))
                .header(::http::header::AUTHORIZATION, auth_header(token))
                .header(::http::header::CONTENT_TYPE, "application/json")
                .body(serde_json::to_vec(&batch).unwrap())
                .send()
                .await
                .unwrap();
            assert_eq!(push_resp.status(), reqwest::StatusCode::OK);
            let push_body: http::ReplicateRoutesResponse =
                serde_json::from_slice(&push_resp.bytes().await.unwrap()).unwrap();
            assert_eq!(push_body.active_generation, Generation(2));
            assert!(push_body.outcomes[0].applied);
            assert!(!push_body.outcomes[1].applied);

            // Pull into replica and warm L1 + L1.5 caches on replica.
            let repl_cfg = ReplicationConfig {
                control_plane_url: primary.base_url.clone(),
                interval: Duration::from_millis(50),
                bearer_token: Some(Arc::from(token)),
            };
            let synced = sync_replica_once(
                &client,
                &repl_cfg,
                &replica.store,
                &replica.hot_router,
                &replica.runtime.replication_lag_generations,
            )
            .await
            .unwrap();
            assert_eq!(
                synced,
                ReplicationSyncOutcome::AppliedDelta {
                    applied_count: 1,
                    active_generation: Generation(2),
                }
            );
            assert_eq!(replica.runtime.replication_lag_generations(), 0);

            let r_before = replica.hot_router.current().unwrap();
            let first = r_before.route("gpu shader task").unwrap();
            assert!(first.matched);
            assert_eq!(first.route, "billing");
            let l1_hit = r_before.route("gpu shader task").unwrap();
            assert!(l1_hit.cache_hit);
            let l1_5_hit = r_before.route("another gpu pipeline").unwrap();
            assert!(l1_5_hit.cache_hit);
            assert!(!r_before.route("check my invoice").unwrap().matched);

            // Delete route on primary at gen 3 via POST /v1/routes/mutate.
            let del = RouteMutation::Delete {
                generation: Generation(3),
                name: "billing".to_string(),
            };
            let del_resp = client
                .post(format!("{}/v1/routes/mutate", primary.base_url))
                .header(::http::header::AUTHORIZATION, auth_header(token))
                .header(::http::header::CONTENT_TYPE, "application/json")
                .body(serde_json::to_vec(&del).unwrap())
                .send()
                .await
                .unwrap();
            assert_eq!(del_resp.status(), reqwest::StatusCode::OK);

            // Sync tombstone delete to replica; L1 and L1.5 caches must be cleared.
            let synced_del = sync_replica_once(
                &client,
                &repl_cfg,
                &replica.store,
                &replica.hot_router,
                &replica.runtime.replication_lag_generations,
            )
            .await
            .unwrap();
            assert_eq!(
                synced_del,
                ReplicationSyncOutcome::AppliedDelta {
                    applied_count: 1,
                    active_generation: Generation(3),
                }
            );
            let r_after = replica.hot_router.current().unwrap();
            let stats_after = r_after.stats().unwrap();
            assert_eq!(stats_after.l1_entries, 0);
            assert_eq!(stats_after.l1_5_entries, 0);
            let after_exact = r_after.route("gpu shader task").unwrap();
            assert!(!after_exact.matched);
            assert!(!after_exact.cache_hit);
            assert_eq!(after_exact.route, "fallback");
            let after_sem = r_after.route("another gpu pipeline").unwrap();
            assert!(!after_sem.matched);
            assert_eq!(after_sem.route, "fallback");
            let stats_post = r_after.stats().unwrap();
            assert_eq!(stats_post.l1_hits, 0);
            assert_eq!(stats_post.l1_5_hits, 1);

            // Stale upsert pushed to replica must NOT resurrect tombstoned route.
            let stale_push = http::ReplicateRoutesRequest {
                mutations: vec![RouteMutation::Upsert {
                    generation: Generation(2),
                    route: RouteDefinition {
                        name: "billing".to_string(),
                        utterances: vec!["compile wgsl shader".to_string()],
                        threshold: 0.8,
                    },
                }],
            };
            let stale_resp = client
                .post(format!("{}/v1/routes/replicate", replica.base_url))
                .header(::http::header::AUTHORIZATION, auth_header(token))
                .header(::http::header::CONTENT_TYPE, "application/json")
                .body(serde_json::to_vec(&stale_push).unwrap())
                .send()
                .await
                .unwrap();
            let stale_body: http::ReplicateRoutesResponse =
                serde_json::from_slice(&stale_resp.bytes().await.unwrap()).unwrap();
            assert!(!stale_body.outcomes[0].applied);
            assert!(
                !replica
                    .hot_router
                    .current()
                    .unwrap()
                    .route("gpu shader task")
                    .unwrap()
                    .matched
            );

            // Verify /metrics exposes embedroute_replication_lag_generations.
            replica
                .runtime
                .replication_lag_generations
                .store(7, Ordering::Release);
            let metrics_text = client
                .get(format!("{}/metrics", replica.base_url))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap();
            assert!(metrics_text.contains("embedroute_replication_lag_generations 7"));

            let _ = std::fs::remove_dir_all(&p_dir);
            let _ = std::fs::remove_dir_all(&r_dir);
        }

        #[tokio::test]
        async fn replication_410_gone_watermark_snapshot_sync_and_restart_catchup() {
            let dummy_emb = dummy_bert_embedder();
            let (p_dir, p_state) = temp_state_path("primary_gc");
            let (r_dir, r_state) = temp_state_path("replica_gc");

            let primary_store = Arc::new(
                RouteStore::load_or_new(
                    Arc::new(KeywordEmbedder),
                    RouterConfig::default(),
                    p_state,
                )
                .unwrap()
                .with_wal_compact_every(100),
            );
            let replica_store = Arc::new(
                RouteStore::load_or_new(
                    Arc::new(KeywordEmbedder),
                    RouterConfig::default(),
                    r_state.clone(),
                )
                .unwrap(),
            );

            // Replica initially syncs gen 1 ("old_route").
            primary_store
                .apply(RouteMutation::Upsert {
                    generation: Generation(1),
                    route: RouteDefinition {
                        name: "old_route".to_string(),
                        utterances: vec!["check my invoice".to_string()],
                        threshold: 0.8,
                    },
                })
                .unwrap();

            let primary = spawn_replica(Some(primary_store.clone()), None, dummy_emb.clone()).await;
            let replica = spawn_replica(Some(replica_store), None, dummy_emb.clone()).await;
            let client = build_replication_client().unwrap();
            let repl_cfg = ReplicationConfig {
                control_plane_url: primary.base_url.clone(),
                interval: Duration::from_millis(50),
                bearer_token: None,
            };

            sync_replica_once(
                &client,
                &repl_cfg,
                &replica.store,
                &replica.hot_router,
                &replica.runtime.replication_lag_generations,
            )
            .await
            .unwrap();
            assert_eq!(replica.store.active_generation().unwrap(), Generation(1));
            assert!(
                replica
                    .hot_router
                    .current()
                    .unwrap()
                    .route("check my invoice")
                    .unwrap()
                    .matched
            );

            // Simulate replica going offline (drop node + store), then restart from disk later.
            drop(replica);

            // Primary deletes "old_route" at gen 2, adds "gpu_route" at gen 3, compacts tombstones at watermark 2.
            primary_store
                .apply(RouteMutation::Delete {
                    generation: Generation(2),
                    name: "old_route".to_string(),
                })
                .unwrap();
            primary_store
                .apply(RouteMutation::Upsert {
                    generation: Generation(3),
                    route: RouteDefinition {
                        name: "gpu_route".to_string(),
                        utterances: vec!["compile wgsl shader".to_string()],
                        threshold: 0.8,
                    },
                })
                .unwrap();
            let removed = primary_store.compact_tombstones(Generation(2)).unwrap();
            assert_eq!(removed, 1);

            // Raw GET /v1/routes/log?since_gen=1 must return 410 Gone with snapshot.
            let gone_resp = client
                .get(format!("{}/v1/routes/log?since_gen=1", primary.base_url))
                .send()
                .await
                .unwrap();
            assert_eq!(gone_resp.status(), reqwest::StatusCode::GONE);
            let gone_body: http::RouteLogResponse =
                serde_json::from_slice(&gone_resp.bytes().await.unwrap()).unwrap();
            assert_eq!(gone_body.tombstone_gc_watermark, Generation(2));
            assert!(gone_body.entries.is_empty());
            assert!(gone_body.snapshot.is_some());

            // Restart replica from persisted disk state; it resumes from since_gen=1 -> 410 Gone snapshot sync.
            let restarted_store = Arc::new(
                RouteStore::load_or_new(
                    Arc::new(KeywordEmbedder),
                    RouterConfig::default(),
                    r_state,
                )
                .unwrap(),
            );
            assert_eq!(restarted_store.active_generation().unwrap(), Generation(1));
            let restarted = spawn_replica(Some(restarted_store), None, dummy_emb.clone()).await;

            let snap_outcome = sync_replica_once(
                &client,
                &repl_cfg,
                &restarted.store,
                &restarted.hot_router,
                &restarted.runtime.replication_lag_generations,
            )
            .await
            .unwrap();
            assert_eq!(
                snap_outcome,
                ReplicationSyncOutcome::AppliedSnapshot {
                    active_generation: Generation(3),
                    tombstone_gc_watermark: Generation(2),
                }
            );
            assert_eq!(
                restarted.store.tombstone_gc_watermark().unwrap(),
                Generation(2)
            );
            assert_eq!(restarted.store.wal().unwrap().len_bytes(), 0);
            assert_eq!(restarted.runtime.replication_lag_generations(), 0);
            let restarted_router = restarted.hot_router.current().unwrap();
            assert!(!restarted_router.route("check my invoice").unwrap().matched);
            assert_eq!(
                restarted_router.route("gpu shader").unwrap().route,
                "gpu_route"
            );

            // Subsequent delta after snapshot sync (gen 4) replicates via 200 OK delta log.
            primary_store
                .apply(RouteMutation::Upsert {
                    generation: Generation(4),
                    route: RouteDefinition {
                        name: "billing_v2".to_string(),
                        utterances: vec!["check my invoice".to_string()],
                        threshold: 0.8,
                    },
                })
                .unwrap();
            let delta_outcome = sync_replica_once(
                &client,
                &repl_cfg,
                &restarted.store,
                &restarted.hot_router,
                &restarted.runtime.replication_lag_generations,
            )
            .await
            .unwrap();
            assert_eq!(
                delta_outcome,
                ReplicationSyncOutcome::AppliedDelta {
                    applied_count: 1,
                    active_generation: Generation(4),
                }
            );
            assert_eq!(
                restarted
                    .hot_router
                    .current()
                    .unwrap()
                    .route("check my invoice")
                    .unwrap()
                    .route,
                "billing_v2"
            );

            // Primary with snapshot compaction but unchanged watermark still replays missing records.
            primary_store.compact_snapshot().unwrap();
            let (fresh_dir, fresh_state) = temp_state_path("fresh_replica");
            let fresh_store = Arc::new(
                RouteStore::load_or_new(
                    Arc::new(KeywordEmbedder),
                    RouterConfig::default(),
                    fresh_state,
                )
                .unwrap(),
            );
            // Force a store with watermark 0 and compacted snapshot (gen 1..2 with no GC).
            let (c_dir, c_state) = temp_state_path("compacted_no_gc");
            let compacted_primary_store = Arc::new(
                RouteStore::load_or_new(
                    Arc::new(KeywordEmbedder),
                    RouterConfig::default(),
                    c_state,
                )
                .unwrap(),
            );
            compacted_primary_store
                .apply(RouteMutation::Upsert {
                    generation: Generation(1),
                    route: RouteDefinition {
                        name: "alpha".to_string(),
                        utterances: vec!["check my invoice".to_string()],
                        threshold: 0.8,
                    },
                })
                .unwrap();
            compacted_primary_store.compact_snapshot().unwrap();
            let compacted_entries = compacted_primary_store.replay_since(Generation(0)).unwrap();
            assert_eq!(compacted_entries.len(), 1);
            assert_eq!(compacted_entries[0].name(), "alpha");

            // Node without RouteStore returns 501 for /v1/routes/log and /v1/routes/replicate.
            let stateless = spawn_replica(None, None, dummy_emb).await;
            assert_eq!(
                client
                    .get(format!("{}/v1/routes/log?since_gen=0", stateless.base_url))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                reqwest::StatusCode::NOT_IMPLEMENTED
            );
            assert_eq!(
                client
                    .post(format!("{}/v1/routes/replicate", stateless.base_url))
                    .header(::http::header::CONTENT_TYPE, "application/json")
                    .body(r#"{"mutations":[]}"#)
                    .send()
                    .await
                    .unwrap()
                    .status(),
                reqwest::StatusCode::NOT_IMPLEMENTED
            );

            // WAL-less store replay_since returns active & tombstone records > since_gen.
            let mem_store =
                RouteStore::new(Arc::new(KeywordEmbedder), RouterConfig::default(), None);
            mem_store
                .apply(RouteMutation::Upsert {
                    generation: Generation(1),
                    route: RouteDefinition {
                        name: "m1".to_string(),
                        utterances: vec!["invoice".to_string()],
                        threshold: 0.8,
                    },
                })
                .unwrap();
            mem_store
                .apply(RouteMutation::Delete {
                    generation: Generation(2),
                    name: "m1".to_string(),
                })
                .unwrap();
            let mem_entries = mem_store.replay_since(Generation(0)).unwrap();
            assert_eq!(mem_entries.len(), 1);
            assert!(matches!(
                mem_entries[0],
                RouteMutation::Delete {
                    generation: Generation(2),
                    ..
                }
            ));
            assert!(mem_store.replay_since(Generation(2)).unwrap().is_empty());

            // Snapshot replace must ignore older snapshots that do not advance watermark.
            let stale_snap = embedroute_router::RouteStateSnapshot {
                generation: Generation(2),
                tombstone_gc_watermark: Generation(1),
                records: std::collections::BTreeMap::new(),
            };
            restarted.store.replace_from_snapshot(stale_snap).unwrap();
            assert_eq!(restarted.store.active_generation().unwrap(), Generation(4));
            assert_eq!(fresh_store.active_generation().unwrap(), Generation(0));

            let _ = std::fs::remove_dir_all(&p_dir);
            let _ = std::fs::remove_dir_all(&r_dir);
            let _ = std::fs::remove_dir_all(&fresh_dir);
            let _ = std::fs::remove_dir_all(&c_dir);
        }
    }
}

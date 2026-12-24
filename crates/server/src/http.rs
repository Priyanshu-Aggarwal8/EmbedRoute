use std::collections::VecDeque;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderName, HeaderValue, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use bytes::Bytes;
use embedroute_core::{SamplingParams, max_abs_diff};
use embedroute_router::{
    RouteDecision, RouteMutation, RouteStateSnapshot, RouteStateSummary, RouteStore, TextEmbedder,
};
use serde::{Deserialize, Serialize};
use tokio_stream::wrappers::ReceiverStream;

use crate::backend::BertEmbedder;
use crate::hf_hub::DownloadManager;
use crate::web_assets;
use crate::{
    HotRouter, ModelEntrySpec, ModelRegistry, RoutesManifest, ServerConfig, ServerRuntime,
    VisionEntrySpec, VisionRegistry, apply_matryoshka, build_embedder_from_spec,
    build_router_from_manifest, build_vision_embedder_from_spec, deterministic_vision_pixels,
    encode_f32_base64, inspect_checkpoint_arch, run_benchmark_matrix, run_retrieval_benchmark,
    verify_bearer,
};

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize)]
pub struct TaskEvent {
    pub seq: u64,
    pub timestamp_ms: u128,
    pub kind: String,
    pub model: String,
    pub precision: String,
    pub status: u16,
    pub latency_ms: f64,
    pub summary: String,
}

#[derive(Clone, Default)]
pub struct TaskLog {
    inner: Arc<Mutex<VecDeque<TaskEvent>>>,
    seq: Arc<AtomicU64>,
}

impl TaskLog {
    pub fn record(
        &self,
        kind: &str,
        model: &str,
        precision: &str,
        status: u16,
        latency_ms: f64,
        summary: String,
    ) {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        let event = TaskEvent {
            seq,
            timestamp_ms,
            kind: kind.to_string(),
            model: model.to_string(),
            precision: precision.to_string(),
            status,
            latency_ms,
            summary,
        };
        if let Ok(mut guard) = self.inner.lock() {
            if guard.len() >= 120 {
                guard.pop_back();
            }
            guard.push_front(event);
        }
    }

    pub fn list(&self) -> Vec<TaskEvent> {
        self.inner
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default()
    }
}

#[derive(Clone)]
pub struct AppState {
    pub router: HotRouter,
    pub route_store: Option<Arc<RouteStore>>,
    pub embedder: Arc<BertEmbedder>,
    pub registry: ModelRegistry,
    pub vision_registry: VisionRegistry,
    pub routes_path: Option<PathBuf>,
    pub runtime: ServerRuntime,
    pub base_config: Option<Arc<ServerConfig>>,
    pub tasks: TaskLog,
    pub downloads: DownloadManager,
}

impl AppState {
    pub fn new(router: impl Into<HotRouter>, embedder: Arc<BertEmbedder>) -> Self {
        let registry = ModelRegistry::new(embedder.clone());
        Self {
            router: router.into(),
            route_store: None,
            embedder,
            registry,
            vision_registry: VisionRegistry::default(),
            routes_path: None,
            runtime: ServerRuntime::default(),
            base_config: None,
            tasks: TaskLog::default(),
            downloads: DownloadManager::default(),
        }
    }

    pub fn with_route_store(mut self, store: Arc<RouteStore>) -> Self {
        self.route_store = Some(store);
        self
    }

    pub fn with_registry(mut self, registry: ModelRegistry) -> Self {
        self.embedder = registry.default_embedder();
        self.registry = registry;
        self
    }

    pub fn with_runtime(mut self, runtime: ServerRuntime) -> Self {
        self.runtime = runtime;
        self
    }

    pub fn with_base_config(mut self, cfg: Arc<ServerConfig>) -> Self {
        if !std::path::Path::new("models").is_dir()
            && let Some(models_dir) = cfg
                .model_path
                .parent()
                .and_then(|p| p.parent())
                .filter(|p| p.file_name().is_some_and(|n| n == "models"))
        {
            self.downloads = DownloadManager::new(models_dir.to_path_buf());
        }
        self.base_config = Some(cfg);
        self
    }

    pub fn with_downloads(mut self, downloads: DownloadManager) -> Self {
        self.downloads = downloads;
        self
    }
}

#[derive(Serialize)]
struct HealthResponse<'a> {
    status: &'static str,
    backend: &'static str,
    arch: &'static str,
    precision: &'static str,
    adapter: &'a str,
    model: &'a str,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Batch(Vec<String>),
}

impl EmbeddingInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Batch(v) => v,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingsRequest {
    pub input: EmbeddingInput,
    pub model: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    pub encoding_format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingValue {
    Float(Vec<f32>),
    Base64(String),
}

impl EmbeddingValue {
    pub fn len(&self) -> usize {
        match self {
            Self::Float(v) => v.len(),
            Self::Base64(s) => s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_floats(&self) -> Option<&[f32]> {
        match self {
            Self::Float(v) => Some(v),
            Self::Base64(_) => None,
        }
    }

    pub fn as_base64(&self) -> Option<&str> {
        match self {
            Self::Float(_) => None,
            Self::Base64(s) => Some(s),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EmbeddingItem {
    pub object: String,
    pub index: usize,
    pub embedding: EmbeddingValue,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct UsageStats {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EmbeddingsResponse {
    pub object: String,
    pub model: String,
    pub data: Vec<EmbeddingItem>,
    pub usage: UsageStats,
}

#[derive(Debug, Deserialize)]
pub struct RouteRequest {
    pub input: EmbeddingInput,
    pub top_k: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RouteResponse {
    Single(RouteDecision),
    Batch {
        object: String,
        data: Vec<RouteDecision>,
    },
}

#[derive(Debug, Deserialize)]
pub struct RerankRequest {
    pub model: Option<String>,
    pub query: String,
    pub documents: Vec<String>,
    #[serde(default)]
    pub top_n: Option<usize>,
    #[serde(default)]
    pub return_documents: Option<bool>,
    #[serde(default)]
    pub strategy: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RerankDocument {
    pub text: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RerankResultItem {
    pub index: usize,
    pub relevance_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocument>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RerankResponse {
    pub model: String,
    pub results: Vec<RerankResultItem>,
    pub usage: UsageStats,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub kind: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopSequences {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSequences {
    fn into_vec(self) -> Vec<String> {
        let raw = match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        };
        raw.into_iter().filter(|s| !s.is_empty()).collect()
    }
}

fn trim_at_stop(text: &str, stops: &[String]) -> String {
    let earliest = stops.iter().filter_map(|s| text.find(s.as_str())).min();
    match earliest {
        Some(idx) => text[..idx].to_string(),
        None => text.to_string(),
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionsRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSequences>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ChatUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ChatCompletionsResponse {
    pub id: String,
    pub object: String,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: ChatUsage,
}

#[derive(Serialize)]
struct ModelCard {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

#[derive(Serialize)]
struct ModelsListResponse {
    object: &'static str,
    data: Vec<ModelCard>,
}

#[derive(Serialize)]
struct ReloadRoutesResponse {
    status: &'static str,
    utterances: usize,
    gpu_scorer: bool,
    applied: bool,
    generation: u64,
    embed_ms: f64,
    accept_to_visible_ms: f64,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

pub fn build_http_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(studio_ui))
        .route("/assets/{*path}", get(studio_asset))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics))
        .route("/v1/studio/catalog", get(studio_catalog))
        .route("/v1/studio/gpu-status", get(studio_gpu_status))
        .route(
            "/v1/studio/downloads",
            get(studio_downloads).post(studio_start_download),
        )
        .route("/v1/studio/downloads/{id}", delete(studio_cancel_download))
        .route("/v1/studio/tasks", get(studio_tasks))
        .route("/v1/studio/routes", get(studio_routes))
        .route("/v1/studio/verify", post(studio_verify))
        .route("/v1/studio/bench", post(studio_bench))
        .route("/v1/studio/bench-retrieval", post(studio_bench_retrieval))
        .route("/v1/models", get(models))
        .route("/v1/models/load", post(load_model))
        .route("/v1/models/{id}", delete(unload_model))
        .route("/v1/embeddings", post(embeddings))
        .route(
            "/v1/embeddings/image",
            post(image_embeddings).layer(DefaultBodyLimit::max(32 * 1024 * 1024)),
        )
        .route("/v1/vision/models", get(vision_models))
        .route("/v1/vision/load", post(load_vision_model))
        .route("/v1/rerank", post(rerank))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/route", post(route))
        .route("/v1/routes/reload", post(reload_routes))
        .route("/v1/routes/mutate", post(mutate_route))
        .route("/v1/routes/state", get(route_state))
        .route("/v1/routes/log", get(route_log))
        .route("/v1/routes/replicate", post(replicate_routes))
        .route("/v1/gateway/upstreams", get(gateway_upstreams))
        .route("/v1/ha/status", get(ha_status))
        .fallback(get(studio_spa_fallback))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            request_context_middleware,
        ))
        .with_state(state)
}

fn attach_audit_and_cors(res: &mut Response, state: &AppState, req_id: &str) {
    let headers = res.headers_mut();
    if let Ok(val) = HeaderValue::from_str(req_id) {
        headers.insert(HeaderName::from_static("x-request-id"), val);
    }
    headers.insert(
        HeaderName::from_static("x-embedroute-version"),
        HeaderValue::from_static(env!("CARGO_PKG_VERSION")),
    );
    if let Ok(val) = HeaderValue::from_str(state.embedder.adapter_name()) {
        headers.insert(HeaderName::from_static("x-embedroute-adapter"), val);
    }
    headers.insert(
        HeaderName::from_static("x-embedroute-precision"),
        HeaderValue::from_static(state.embedder.precision_kind()),
    );
    if let Some(origin) = state.runtime.cors_origins.as_deref()
        && let Ok(val) = HeaderValue::from_str(origin)
    {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, val);
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("authorization, content-type, x-request-id"),
        );
    }
}

fn extract_error_summary(bytes: &[u8]) -> String {
    let raw = serde_json::from_slice::<serde_json::Value>(bytes)
        .ok()
        .and_then(|v| {
            v.get("error")
                .or_else(|| v.get("message"))
                .and_then(|s| s.as_str())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| String::from_utf8_lossy(bytes).trim().to_string());
    let mut out: String = raw.chars().take(240).collect();
    if raw.chars().count() > 240 {
        out.push_str("...");
    }
    if out.is_empty() {
        "empty error response".to_string()
    } else {
        out
    }
}

struct HttpErrorRecord<'a> {
    kind: &'a str,
    req_id: &'a str,
    method: &'a str,
    path: &'a str,
    status: StatusCode,
    latency_ms: f64,
    summary: &'a str,
}

fn log_and_record_http_error(state: &AppState, rec: &HttpErrorRecord<'_>) {
    if rec.status.is_server_error() {
        tracing::error!(
            request_id = %rec.req_id,
            method = %rec.method,
            path = %rec.path,
            status = rec.status.as_u16(),
            latency_ms = rec.latency_ms,
            error = %rec.summary,
            "http request failed"
        );
    } else {
        tracing::warn!(
            request_id = %rec.req_id,
            method = %rec.method,
            path = %rec.path,
            status = rec.status.as_u16(),
            latency_ms = rec.latency_ms,
            error = %rec.summary,
            "http request rejected"
        );
    }
    if rec.path.starts_with("/v1/") {
        state.tasks.record(
            rec.kind,
            state.embedder.model_name(),
            state.embedder.precision_kind(),
            rec.status.as_u16(),
            rec.latency_ms,
            format!("{} {}: {}", rec.method, rec.path, rec.summary),
        );
    }
}

async fn request_context_middleware(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let start = Instant::now();
    let req_id_name = HeaderName::from_static("x-request-id");
    let req_id = req
        .headers()
        .get(&req_id_name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 128 && s.is_ascii())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("er-{}", NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed)));

    if req.method() == axum::http::Method::OPTIONS && state.runtime.cors_origins.is_some() {
        let mut res = StatusCode::NO_CONTENT.into_response();
        attach_audit_and_cors(&mut res, &state, &req_id);
        return res;
    }

    let method = req.method().as_str().to_string();
    let path = req.uri().path().to_string();
    let is_admin_route = matches!(
        path.as_str(),
        "/v1/routes/mutate"
            | "/v1/routes/reload"
            | "/v1/routes/replicate"
            | "/v1/routes/log"
            | "/v1/models/load"
            | "/v1/vision/load"
            | "/v1/gateway/upstreams"
    ) || (method == "DELETE" && path.starts_with("/v1/models/"));

    let mut req = req;
    let auth_header = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let tenant_header = req
        .headers()
        .get("x-tenant-id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);

    if path.starts_with("/v1/") {
        if let Some(tenant_registry) = &state.runtime.tenants {
            match tenant_registry.authenticate(auth_header.as_deref()) {
                None => {
                    log_and_record_http_error(
                        &state,
                        &HttpErrorRecord {
                            kind: "unauthorized",
                            req_id: &req_id,
                            method: &method,
                            path: &path,
                            status: StatusCode::UNAUTHORIZED,
                            latency_ms: start.elapsed().as_secs_f64() * 1000.0,
                            summary: "unauthorized",
                        },
                    );
                    let mut res = (
                        StatusCode::UNAUTHORIZED,
                        Json(ErrorBody {
                            error: "unauthorized".to_string(),
                        }),
                    )
                        .into_response();
                    attach_audit_and_cors(&mut res, &state, &req_id);
                    return res;
                }
                Some((ctx, allowed)) => {
                    if is_admin_route && !ctx.is_admin {
                        let mut res = (
                            StatusCode::FORBIDDEN,
                            Json(ErrorBody {
                                error: "admin tenant required".to_string(),
                            }),
                        )
                            .into_response();
                        attach_audit_and_cors(&mut res, &state, &req_id);
                        return res;
                    }
                    if !allowed && !path.starts_with("/v1/studio/") {
                        state
                            .runtime
                            .metrics
                            .tenant_rate_limited_total
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let mut res = (
                            StatusCode::TOO_MANY_REQUESTS,
                            [(header::RETRY_AFTER, HeaderValue::from_static("1"))],
                            Json(ErrorBody {
                                error: format!("tenant '{}' rate limit exceeded", ctx.id),
                            }),
                        )
                            .into_response();
                        attach_audit_and_cors(&mut res, &state, &req_id);
                        return res;
                    }
                    req.extensions_mut()
                        .insert(TenantId(Some(Arc::from(ctx.id))));
                }
            }
        } else {
            let required_key = if is_admin_route {
                state
                    .runtime
                    .admin_key
                    .as_deref()
                    .or(state.runtime.api_key.as_deref())
            } else {
                state.runtime.api_key.as_deref()
            };
            if required_key.is_some() && !verify_bearer(required_key, auth_header.as_deref()) {
                log_and_record_http_error(
                    &state,
                    &HttpErrorRecord {
                        kind: "unauthorized",
                        req_id: &req_id,
                        method: &method,
                        path: &path,
                        status: StatusCode::UNAUTHORIZED,
                        latency_ms: start.elapsed().as_secs_f64() * 1000.0,
                        summary: "unauthorized",
                    },
                );
                let mut res = (
                    StatusCode::UNAUTHORIZED,
                    Json(ErrorBody {
                        error: "unauthorized".to_string(),
                    }),
                )
                    .into_response();
                attach_audit_and_cors(&mut res, &state, &req_id);
                return res;
            }
            let sanitized = crate::tenant::sanitize_tenant_header(tenant_header.as_deref());
            req.extensions_mut().insert(TenantId(sanitized));
        }
    }

    let is_compute_route = path.starts_with("/v1/") && !path.starts_with("/v1/studio/");
    if is_compute_route
        && let Some(limiter) = &state.runtime.rate_limiter
        && !limiter.allow()
    {
        log_and_record_http_error(
            &state,
            &HttpErrorRecord {
                kind: "rate_limited",
                req_id: &req_id,
                method: &method,
                path: &path,
                status: StatusCode::TOO_MANY_REQUESTS,
                latency_ms: start.elapsed().as_secs_f64() * 1000.0,
                summary: "rate limit exceeded",
            },
        );
        let mut res = (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::RETRY_AFTER, HeaderValue::from_static("1"))],
            Json(ErrorBody {
                error: "rate limit exceeded".to_string(),
            }),
        )
            .into_response();
        attach_audit_and_cors(&mut res, &state, &req_id);
        return res;
    }

    let mut res = next.run(req).await;
    state
        .runtime
        .metrics
        .observe_latency_ms(start.elapsed().as_secs_f64() * 1000.0);
    let status = res.status();
    if status.is_client_error() || status.is_server_error() {
        let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
        let (parts, body) = res.into_parts();
        res = match axum::body::to_bytes(body, 64 * 1024).await {
            Ok(bytes) => {
                let summary = extract_error_summary(&bytes);
                log_and_record_http_error(
                    &state,
                    &HttpErrorRecord {
                        kind: "error",
                        req_id: &req_id,
                        method: &method,
                        path: &path,
                        status,
                        latency_ms,
                        summary: &summary,
                    },
                );
                Response::from_parts(parts, Body::from(bytes))
            }
            Err(err) => {
                let summary = format!("error body read truncated: {err}");
                log_and_record_http_error(
                    &state,
                    &HttpErrorRecord {
                        kind: "error",
                        req_id: &req_id,
                        method: &method,
                        path: &path,
                        status,
                        latency_ms,
                        summary: &summary,
                    },
                );
                Response::from_parts(parts, Body::empty())
            }
        };
    }
    attach_audit_and_cors(&mut res, &state, &req_id);
    res
}

async fn run_guarded<T, Fut>(
    state: &AppState,
    work: Fut,
) -> Result<T, (StatusCode, Json<ErrorBody>)>
where
    T: Send + 'static,
    Fut: Future<Output = Result<T, (StatusCode, Json<ErrorBody>)>> + Send,
{
    let _permit = match &state.runtime.inflight {
        Some(sem) => Some(sem.clone().try_acquire_owned().map_err(|_| {
            (
                StatusCode::TOO_MANY_REQUESTS,
                Json(ErrorBody {
                    error: "server inference queue is full".to_string(),
                }),
            )
        })?),
        None => None,
    };

    match state.runtime.request_timeout {
        Some(dur) => tokio::time::timeout(dur, work).await.map_err(|_| {
            (
                StatusCode::GATEWAY_TIMEOUT,
                Json(ErrorBody {
                    error: "request timed out".to_string(),
                }),
            )
        })?,
        None => work.await,
    }
}

async fn readyz(State(state): State<AppState>) -> impl IntoResponse {
    match state.router.current() {
        Ok(rt) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "status": "ready",
                "utterances": rt.num_utterances(),
                "dim": state.embedder.dim(),
            })),
        ),
        Err(err) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "not_ready",
                "error": err.to_string(),
            })),
        ),
    }
}

async fn reload_routes(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Json<ReloadRoutesResponse>, (StatusCode, Json<ErrorBody>)> {
    let accepted_at = std::time::Instant::now();
    let manifest: RoutesManifest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        let Some(path) = state.routes_path.clone() else {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: "no request body or configured routes_path to reload from".to_string(),
                }),
            ));
        };
        let bytes = std::fs::read(&path).map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?;
        serde_json::from_slice(&bytes).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
    } else {
        serde_json::from_slice(&body).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
    };

    let req_generation = manifest.generation;
    let embedder = state.embedder.clone();
    let router_handle = state.router.clone();
    let (utterances, gpu_scorer, applied, active_generation, embed_ms) =
        tokio::task::spawn_blocking(move || {
            if let Some(req_gen) = req_generation
                && req_gen <= router_handle.current_generation()?
            {
                return Ok::<_, crate::ServerError>((
                    0,
                    false,
                    false,
                    router_handle.current_generation()?,
                    0.0,
                ));
            }
            let embed_start = std::time::Instant::now();
            let (next, uses_gpu) = build_router_from_manifest(&embedder, manifest)?;
            let embed_ms = embed_start.elapsed().as_secs_f64() * 1000.0;
            let num_utt = next.num_utterances();
            let (applied, active_gen) = match req_generation {
                Some(req_gen) => router_handle.swap_if_newer(req_gen, next)?,
                None => {
                    let g = router_handle.swap(next)?;
                    (true, g)
                }
            };
            Ok::<_, crate::ServerError>((num_utt, uses_gpu, applied, active_gen, embed_ms))
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?;
    let accept_to_visible_ms = accepted_at.elapsed().as_secs_f64() * 1000.0;
    let status = if applied { "reloaded" } else { "ignored_stale" };

    tracing::info!(
        endpoint = "/v1/routes/reload",
        status,
        utterances,
        gpu_scorer,
        generation = active_generation,
        embed_ms,
        accept_to_visible_ms,
        "processed semantic route reload"
    );
    state.tasks.record(
        "routes_reload",
        state.embedder.model_name(),
        state.embedder.precision_kind(),
        200,
        accept_to_visible_ms,
        format!(
            "status={status}, gen={active_generation}, utterances={utterances}, embed_ms={embed_ms:.3}"
        ),
    );

    Ok(Json(ReloadRoutesResponse {
        status,
        utterances,
        gpu_scorer,
        applied,
        generation: active_generation,
        embed_ms,
        accept_to_visible_ms,
    }))
}

async fn mutate_route(
    State(state): State<AppState>,
    ext: Option<axum::Extension<TenantId>>,
    Json(mutation): Json<RouteMutation>,
) -> Result<Json<crate::MutationOutcome>, (StatusCode, Json<ErrorBody>)> {
    let accepted_at = std::time::Instant::now();
    let actor = ext
        .and_then(|e| e.0.0)
        .unwrap_or_else(|| Arc::from("default"));
    if let Some(lease) = &state.runtime.ha_lease {
        let ha_status = lease.current_status();
        if ha_status.role != "leader" {
            return Err((
                StatusCode::CONFLICT,
                Json(ErrorBody {
                    error: format!(
                        "node '{}' is standby (leader={:?}, epoch={}); send mutations to leader",
                        ha_status.node_id, ha_status.lease_holder, ha_status.leader_epoch
                    ),
                }),
            ));
        }
    }
    if let Some(repl) = &state.runtime.replication {
        return Err((
            StatusCode::CONFLICT,
            Json(ErrorBody {
                error: format!(
                    "this replica follows control plane '{}'; send mutations to the primary node",
                    repl.control_plane_url
                ),
            }),
        ));
    }
    let mutation_op = match &mutation {
        RouteMutation::Upsert { .. } => "upsert",
        RouteMutation::Delete { .. } => "delete",
    };
    let mutation_route = mutation.name().to_string();
    let Some(store) = state.route_store.clone() else {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorBody {
                error: "incremental route mutations require a configured RouteStore".to_string(),
            }),
        ));
    };
    let router_handle = state.router.clone();
    let mut outcome = tokio::task::spawn_blocking(move || match store.apply(mutation) {
        Ok(outcome) => {
            if outcome.applied {
                let (swapped, active_gen) =
                    crate::sync_hot_router_from_store(&store, &router_handle)?;
                let mut adjusted = outcome;
                adjusted.applied = swapped;
                adjusted.active_generation = active_gen;
                Ok::<_, crate::ServerError>(adjusted)
            } else {
                Ok::<_, crate::ServerError>(outcome)
            }
        }
        Err(err) => {
            if let Err(sync_err) = crate::sync_hot_router_from_store(&store, &router_handle) {
                tracing::warn!(
                    error = %sync_err,
                    "failed to sync hot router after route mutation error"
                );
            }
            Err(err.into())
        }
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?
    .map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    outcome.accept_to_visible_ms = accepted_at.elapsed().as_secs_f64() * 1000.0;

    tracing::info!(
        endpoint = "/v1/routes/mutate",
        audit = true,
        actor = %actor,
        op = mutation_op,
        route = %mutation_route,
        applied = outcome.applied,
        accepted_generation = outcome.accepted_generation.0,
        active_generation = outcome.active_generation.0,
        embed_ms = outcome.embed_ms,
        accept_to_visible_ms = outcome.accept_to_visible_ms,
        "processed incremental route mutation"
    );
    state.tasks.record(
        "routes_mutate",
        state.embedder.model_name(),
        state.embedder.precision_kind(),
        200,
        outcome.accept_to_visible_ms,
        format!(
            "applied={}, accepted_gen={}, active_gen={}, embed_ms={:.3}",
            outcome.applied,
            outcome.accepted_generation.0,
            outcome.active_generation.0,
            outcome.embed_ms
        ),
    );

    Ok(Json(outcome))
}

fn route_state_from_store(
    store: Option<&RouteStore>,
) -> Result<Json<RouteStateSummary>, (StatusCode, Json<ErrorBody>)> {
    let Some(store) = store else {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorBody {
                error: "route state inspection requires a configured RouteStore".to_string(),
            }),
        ));
    };
    let summary = store.snapshot_summary().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    Ok(Json(summary))
}

async fn route_state(
    State(state): State<AppState>,
) -> Result<Json<RouteStateSummary>, (StatusCode, Json<ErrorBody>)> {
    route_state_from_store(state.route_store.as_deref())
}

#[derive(Debug, Deserialize)]
pub struct RouteLogQuery {
    #[serde(default)]
    pub since_gen: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteLogResponse {
    pub active_generation: crate::Generation,
    pub tombstone_gc_watermark: crate::Generation,
    pub entries: Vec<RouteMutation>,
    pub snapshot: Option<RouteStateSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicateRoutesRequest {
    pub mutations: Vec<RouteMutation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicateRoutesResponse {
    pub outcomes: Vec<crate::MutationOutcome>,
    pub active_generation: crate::Generation,
}

async fn route_log(State(state): State<AppState>, Query(query): Query<RouteLogQuery>) -> Response {
    let Some(store) = state.route_store.clone() else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorBody {
                error: "route replication log requires a configured RouteStore".to_string(),
            }),
        )
            .into_response();
    };
    let since = crate::Generation(query.since_gen);
    let result = tokio::task::spawn_blocking(move || {
        let watermark = store.tombstone_gc_watermark()?;
        if since < watermark {
            let snapshot = store.snapshot()?;
            return Ok::<_, crate::ServerError>((
                StatusCode::GONE,
                RouteLogResponse {
                    active_generation: snapshot.generation,
                    tombstone_gc_watermark: snapshot.tombstone_gc_watermark,
                    entries: Vec::new(),
                    snapshot: Some(snapshot),
                },
            ));
        }
        let entries = store.replay_since(since)?;
        let wm_after = store.tombstone_gc_watermark()?;
        if since < wm_after {
            let snapshot = store.snapshot()?;
            return Ok((
                StatusCode::GONE,
                RouteLogResponse {
                    active_generation: snapshot.generation,
                    tombstone_gc_watermark: snapshot.tombstone_gc_watermark,
                    entries: Vec::new(),
                    snapshot: Some(snapshot),
                },
            ));
        }
        let active_generation = store.active_generation()?;
        Ok((
            StatusCode::OK,
            RouteLogResponse {
                active_generation,
                tombstone_gc_watermark: wm_after,
                entries,
                snapshot: None,
            },
        ))
    })
    .await;

    match result {
        Ok(Ok((status, payload))) => (status, Json(payload)).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: err.to_string(),
            }),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: err.to_string(),
            }),
        )
            .into_response(),
    }
}

async fn replicate_routes(
    State(state): State<AppState>,
    Json(req): Json<ReplicateRoutesRequest>,
) -> Result<Json<ReplicateRoutesResponse>, (StatusCode, Json<ErrorBody>)> {
    let accepted_at = std::time::Instant::now();
    let Some(store) = state.route_store.clone() else {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorBody {
                error: "route replication requires a configured RouteStore".to_string(),
            }),
        ));
    };
    let router_handle = state.router.clone();
    let (outcomes, active_generation) = tokio::task::spawn_blocking(move || {
        let outcomes = match store.apply_batch(req.mutations) {
            Ok(outcomes) => outcomes,
            Err(err) => {
                if let Err(sync_err) = crate::sync_hot_router_from_store(&store, &router_handle) {
                    tracing::warn!(
                        error = %sync_err,
                        "failed to sync hot router after replicated batch error"
                    );
                }
                return Err(err.into());
            }
        };
        let any_applied = outcomes.iter().any(|o| o.applied);
        let active_gen = if any_applied {
            crate::sync_hot_router_from_store(&store, &router_handle)?.1
        } else {
            store.active_generation()?
        };
        Ok::<_, crate::ServerError>((outcomes, active_gen))
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?
    .map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;

    let applied_count = outcomes.iter().filter(|o| o.applied).count();
    let latency_ms = accepted_at.elapsed().as_secs_f64() * 1000.0;
    tracing::info!(
        endpoint = "/v1/routes/replicate",
        received = outcomes.len(),
        applied = applied_count,
        active_generation = active_generation.0,
        latency_ms,
        "processed replicated route batch"
    );
    state.tasks.record(
        "routes_replicate",
        state.embedder.model_name(),
        state.embedder.precision_kind(),
        200,
        latency_ms,
        format!(
            "received={}, applied={}, active_gen={}",
            outcomes.len(),
            applied_count,
            active_generation.0
        ),
    );

    Ok(Json(ReplicateRoutesResponse {
        outcomes,
        active_generation,
    }))
}

async fn models(State(state): State<AppState>) -> Json<serde_json::Value> {
    let data = state
        .registry
        .list()
        .into_iter()
        .map(|id| ModelCard {
            id,
            object: "model",
            owned_by: "embedroute",
        })
        .collect();
    let body = ModelsListResponse {
        object: "list",
        data,
    };
    Json(serde_json::to_value(body).unwrap_or_default())
}

async fn load_model(
    State(state): State<AppState>,
    Json(spec): Json<ModelEntrySpec>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    if spec.id.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "model id must be non-empty".to_string(),
            }),
        ));
    }
    let base_cfg = state.base_config.clone();
    let registry = state.registry.clone();
    let id_clone = spec.id.clone();
    let loaded = tokio::task::spawn_blocking(move || {
        let emb = build_embedder_from_spec(base_cfg.as_deref(), &spec)?;
        let arch = emb.arch_kind();
        let prec = emb.precision_kind();
        let dim = emb.dim();
        registry.register(spec.id, emb)?;
        Ok::<_, crate::ServerError>((arch, prec, dim, registry.list()))
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?
    .map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    state.tasks.record(
        "quantize_load",
        &id_clone,
        loaded.1,
        200,
        latency_ms,
        format!("arch={}, dim={}", loaded.0, loaded.2),
    );

    Ok(Json(serde_json::json!({
        "status": "loaded",
        "id": id_clone,
        "arch": loaded.0,
        "precision": loaded.1,
        "dim": loaded.2,
        "models": loaded.3,
    })))
}

async fn unload_model(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    match state.registry.unregister(&id) {
        Ok(true) => {
            state
                .tasks
                .record("unload", &id, "-", 200, 0.0, "unloaded model".to_string());
            Ok(Json(serde_json::json!({
                "status": "unloaded",
                "id": id,
                "models": state.registry.list(),
            })))
        }
        Ok(false) => Err((
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: format!("model '{id}' is not registered"),
            }),
        )),
        Err(err) => Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: err.to_string(),
            }),
        )),
    }
}

async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    let rt_opt = state.router.current().ok();
    let r = rt_opt
        .as_ref()
        .and_then(|rt| rt.stats().ok())
        .unwrap_or_default();
    let utterances = rt_opt.as_ref().map_or(0, |rt| rt.num_utterances());
    let hit_ratio = if r.total_requests == 0 {
        0.0
    } else {
        (r.l1_hits + r.l1_5_hits) as f64 / r.total_requests as f64
    };
    let e = state.embedder.stats();
    let models_loaded = state.registry.list().len();
    let vision_loaded = state.vision_registry.details().len();
    let tasks_recorded = state.tasks.list().len();
    let rate_limit_enabled = usize::from(state.runtime.rate_limiter.is_some());
    let replication_lag = state.runtime.replication_lag_generations();
    let body = format!(
        "# TYPE embedroute_router_requests_total counter\n\
         embedroute_router_requests_total {}\n\
         # TYPE embedroute_router_l1_hits_total counter\n\
         embedroute_router_l1_hits_total {}\n\
         # TYPE embedroute_router_l1_5_hits_total counter\n\
         embedroute_router_l1_5_hits_total {}\n\
         # TYPE embedroute_router_misses_total counter\n\
         embedroute_router_misses_total {}\n\
         # TYPE embedroute_router_l1_entries gauge\n\
         embedroute_router_l1_entries {}\n\
         # TYPE embedroute_router_l1_5_entries gauge\n\
         embedroute_router_l1_5_entries {}\n\
         # TYPE embedroute_router_utterances gauge\n\
         embedroute_router_utterances {}\n\
         # TYPE embedroute_router_cache_hit_ratio gauge\n\
         embedroute_router_cache_hit_ratio {:.6}\n\
         # TYPE embedroute_batches_total counter\n\
         embedroute_batches_total {}\n\
         # TYPE embedroute_vectors_total counter\n\
         embedroute_vectors_total {}\n\
         # TYPE embedroute_embed_duration_seconds_sum counter\n\
         embedroute_embed_duration_seconds_sum {:.6}\n\
         # TYPE embedroute_models_loaded gauge\n\
         embedroute_models_loaded {}\n\
         # TYPE embedroute_vision_models_loaded gauge\n\
         embedroute_vision_models_loaded {}\n\
         # TYPE embedroute_tasks_recorded gauge\n\
         embedroute_tasks_recorded {}\n\
         # TYPE embedroute_rate_limit_enabled gauge\n\
         embedroute_rate_limit_enabled {}\n\
         # TYPE embedroute_replication_lag_generations gauge\n\
         embedroute_replication_lag_generations {}\n",
        r.total_requests,
        r.l1_hits,
        r.l1_5_hits,
        r.misses,
        r.l1_entries,
        r.l1_5_entries,
        utterances,
        hit_ratio,
        e.batches_total,
        e.vectors_total,
        e.embed_duration_seconds,
        models_loaded,
        vision_loaded,
        tasks_recorded,
        rate_limit_enabled,
        replication_lag,
    );
    let extra = state.runtime.metrics.render_prometheus();
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        format!("{body}{extra}"),
    )
}

async fn healthz(State(state): State<AppState>) -> Json<serde_json::Value> {
    let body = HealthResponse {
        status: "ok",
        backend: state.embedder.backend_kind(),
        arch: state.embedder.arch_kind(),
        precision: state.embedder.precision_kind(),
        adapter: state.embedder.adapter_name(),
        model: state.embedder.model_name(),
    };
    Json(serde_json::to_value(body).unwrap_or_default())
}

async fn embeddings(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingsRequest>,
) -> Result<Json<EmbeddingsResponse>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    let inputs = req.input.into_vec();
    if inputs.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "input must contain at least one string".to_string(),
            }),
        ));
    }

    let as_base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!(
                        "unsupported encoding_format '{other}', expected 'float' or 'base64'"
                    ),
                }),
            ));
        }
    };
    let embedder = state
        .registry
        .resolve(req.model.as_deref())
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorBody {
                    error: format!("unknown model '{}'", req.model.as_deref().unwrap_or("")),
                }),
            )
        })?;
    let dimensions = req.dimensions;
    let model_dim = embedder.dim();
    if let Some(d) = dimensions
        && (d == 0 || d > model_dim)
    {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: format!("dimensions {d} must be between 1 and model dimension {model_dim}"),
            }),
        ));
    }

    let model = req
        .model
        .unwrap_or_else(|| embedder.model_name().to_string());

    let (data, total_tokens) = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            let tokens: usize = inputs.iter().map(|t| embedder.count_tokens(t)).sum();
            let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
            let raw_vectors = embedder.embed_batch(&refs).map_err(|err| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorBody {
                        error: err.to_string(),
                    }),
                )
            })?;
            let vectors = apply_matryoshka(raw_vectors, dimensions, model_dim)
                .map_err(|error| (StatusCode::BAD_REQUEST, Json(ErrorBody { error })))?;
            let items = vectors
                .into_iter()
                .enumerate()
                .map(|(index, vec_vals)| {
                    let embedding = if as_base64 {
                        EmbeddingValue::Base64(encode_f32_base64(&vec_vals))
                    } else {
                        EmbeddingValue::Float(vec_vals)
                    };
                    EmbeddingItem {
                        object: "embedding".to_string(),
                        index,
                        embedding,
                    }
                })
                .collect::<Vec<_>>();
            Ok::<_, (StatusCode, Json<ErrorBody>)>((items, tokens))
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
    })
    .await?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let resolved_prec = state
        .registry
        .resolve(Some(&model))
        .map_or("unknown", |e| e.precision_kind());
    tracing::info!(
        endpoint = "/v1/embeddings",
        count = data.len(),
        total_tokens,
        latency_ms,
        "served embeddings"
    );
    state.tasks.record(
        "embeddings",
        &model,
        resolved_prec,
        200,
        latency_ms,
        format!(
            "items={}, tokens={}, format={}",
            data.len(),
            total_tokens,
            if as_base64 { "base64" } else { "float" }
        ),
    );

    Ok(Json(EmbeddingsResponse {
        object: "list".to_string(),
        model,
        data,
        usage: UsageStats {
            prompt_tokens: total_tokens,
            total_tokens,
        },
    }))
}

async fn rerank(
    State(state): State<AppState>,
    Json(req): Json<RerankRequest>,
) -> Result<Json<RerankResponse>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    if req.query.trim().is_empty() || req.documents.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "query and documents must be non-empty".to_string(),
            }),
        ));
    }
    let embedder = state
        .registry
        .resolve(req.model.as_deref())
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorBody {
                    error: format!("unknown model '{}'", req.model.as_deref().unwrap_or("")),
                }),
            )
        })?;
    if let Some(s) = req.strategy.as_deref()
        && !s.eq_ignore_ascii_case("auto")
        && !s.eq_ignore_ascii_case("maxsim")
    {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: format!("unsupported rerank strategy '{s}', expected 'auto' or 'maxsim'"),
            }),
        ));
    }
    let model = req
        .model
        .unwrap_or_else(|| embedder.model_name().to_string());
    let return_documents = req.return_documents.unwrap_or(false);
    let top_n = req.top_n;
    let strategy = req.strategy;
    let query = req.query;
    let documents = req.documents;

    let strategy_label = strategy.as_deref().unwrap_or("auto").to_string();
    let (results, total_tokens) = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            let tokens: usize = documents
                .iter()
                .map(|d| embedder.count_pair_tokens(&query, d))
                .sum();
            let ranked = embedder
                .rerank_with_strategy(&query, &documents, top_n, strategy.as_deref())
                .map_err(|err| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: err.to_string(),
                        }),
                    )
                })?;
            let items = ranked
                .into_iter()
                .map(|(index, relevance_score)| RerankResultItem {
                    index,
                    relevance_score,
                    document: if return_documents {
                        Some(RerankDocument {
                            text: documents[index].clone(),
                        })
                    } else {
                        None
                    },
                })
                .collect::<Vec<_>>();
            Ok::<_, (StatusCode, Json<ErrorBody>)>((items, tokens))
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
    })
    .await?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let resolved_prec = state
        .registry
        .resolve(Some(&model))
        .map_or("unknown", |e| e.precision_kind());
    tracing::info!(
        endpoint = "/v1/rerank",
        results = results.len(),
        total_tokens,
        latency_ms,
        "served rerank"
    );
    state.tasks.record(
        "rerank",
        &model,
        resolved_prec,
        200,
        latency_ms,
        format!(
            "strategy={}, results={}, tokens={}",
            strategy_label,
            results.len(),
            total_tokens
        ),
    );

    Ok(Json(RerankResponse {
        model,
        results,
        usage: UsageStats {
            prompt_tokens: total_tokens,
            total_tokens,
        },
    }))
}

async fn route(
    State(state): State<AppState>,
    ext: Option<axum::Extension<TenantId>>,
    Json(req): Json<RouteRequest>,
) -> Result<Json<RouteResponse>, (StatusCode, Json<ErrorBody>)> {
    let tenant_id = ext.and_then(|e| e.0.0);
    let router = state.router.current().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    let top_k = req.top_k;
    match req.input {
        EmbeddingInput::Single(input) => {
            let tenant_clone = tenant_id.clone();
            let decision = run_guarded(&state, async move {
                tokio::task::spawn_blocking(move || {
                    router.route_with_tenant_top_k(
                        tenant_clone.as_deref(),
                        &input,
                        top_k.unwrap_or(0),
                    )
                })
                .await
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: e.to_string(),
                        }),
                    )
                })?
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: e.to_string(),
                        }),
                    )
                })
            })
            .await?;

            tracing::info!(
                endpoint = "/v1/route",
                route = %decision.route,
                matched = decision.matched,
                score = decision.score,
                cache_hit = decision.cache_hit,
                latency_ms = decision.latency_ms,
                "routed query"
            );
            state.tasks.record(
                "route",
                state.embedder.model_name(),
                state.embedder.precision_kind(),
                200,
                decision.latency_ms,
                format!(
                    "route={}, score={:.3}, cache_hit={}",
                    decision.route, decision.score, decision.cache_hit
                ),
            );

            Ok(Json(RouteResponse::Single(decision)))
        }
        EmbeddingInput::Batch(inputs) => {
            if inputs.is_empty() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(ErrorBody {
                        error: "input must contain at least one string".to_string(),
                    }),
                ));
            }
            let tenant_clone = tenant_id.clone();
            let decisions = run_guarded(&state, async move {
                tokio::task::spawn_blocking(move || {
                    let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
                    router.route_batch_with_tenant_top_k(
                        tenant_clone.as_deref(),
                        &refs,
                        top_k.unwrap_or(0),
                    )
                })
                .await
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: e.to_string(),
                        }),
                    )
                })?
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: e.to_string(),
                        }),
                    )
                })
            })
            .await?;

            tracing::info!(
                endpoint = "/v1/route",
                count = decisions.len(),
                "routed batch"
            );
            state.tasks.record(
                "route_batch",
                state.embedder.model_name(),
                state.embedder.precision_kind(),
                200,
                0.0,
                format!("count={}", decisions.len()),
            );

            Ok(Json(RouteResponse::Batch {
                object: "list".to_string(),
                data: decisions,
            }))
        }
    }
}

#[derive(Clone, Default)]
struct TenantId(Option<Arc<str>>);

async fn gateway_upstreams(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let Some(gw) = &state.runtime.gateway else {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorBody {
                error: "upstream gateway is not configured (set EMBEDROUTE_UPSTREAMS_CONFIG)"
                    .to_string(),
            }),
        ));
    };
    Ok(Json(serde_json::json!({
        "upstreams": gw.statuses(),
    })))
}

async fn ha_status(State(state): State<AppState>) -> Json<crate::ha::HaStatus> {
    match &state.runtime.ha_lease {
        Some(lease) => Json(lease.current_status()),
        None => Json(crate::ha::HaStatus {
            role: if state.runtime.replication.is_some() {
                "standby"
            } else {
                "standalone"
            },
            node_id: "standalone".to_string(),
            lease_holder: None,
            leader_epoch: 0,
            expires_at_ms: None,
        }),
    }
}

async fn proxy_chat_via_gateway(
    state: &AppState,
    gw: Arc<crate::gateway::UpstreamGateway>,
    tenant: Option<Arc<str>>,
    req: &ChatCompletionsRequest,
) -> Result<Option<Response>, (StatusCode, Json<ErrorBody>)> {
    use std::sync::atomic::Ordering;

    let raw_query = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or_else(|| req.messages.last().map_or("", |m| m.content.as_str()));
    let (clean_query, _) = if state.runtime.redact_pii {
        crate::redact::redact_sensitive_text(raw_query)
    } else {
        (raw_query.to_string(), 0)
    };

    let router = state.router.current().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    let decision = router
        .route_with_tenant_top_k(tenant.as_deref(), &clean_query, 1)
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?;
    let chain = gw.resolve_chain(&decision.route);
    if chain.is_empty() {
        return Ok(None);
    }

    state
        .runtime
        .metrics
        .gateway_requests_total
        .fetch_add(1, Ordering::Relaxed);

    let want_stream = req.stream.unwrap_or(false);
    let query_key = format!(
        "{}\0{}",
        req.model.as_deref().unwrap_or(""),
        clean_query.trim().to_ascii_lowercase()
    );
    let query_vec = if !want_stream {
        if let Some((cached, est_tokens)) = gw.lookup_exact(tenant.as_deref(), &query_key) {
            state
                .runtime
                .metrics
                .gateway_cache_hits_total
                .fetch_add(1, Ordering::Relaxed);
            state
                .runtime
                .metrics
                .gateway_saved_tokens_est_total
                .fetch_add(est_tokens, Ordering::Relaxed);
            let mut res = (
                StatusCode::OK,
                [(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                )],
                cached,
            )
                .into_response();
            res.headers_mut().insert(
                HeaderName::from_static("x-embedroute-cache"),
                HeaderValue::from_static("exact_hit"),
            );
            if let Ok(v) = HeaderValue::from_str(&decision.route) {
                res.headers_mut()
                    .insert(HeaderName::from_static("x-embedroute-route"), v);
            }
            return Ok(Some(res));
        }
        router.embedder().embed(&clean_query).ok()
    } else {
        None
    };

    if !want_stream
        && let Some(ref vec) = query_vec
        && let Some((cached, est_tokens)) = gw.lookup_semantic(tenant.as_deref(), vec)
    {
        state
            .runtime
            .metrics
            .gateway_cache_hits_total
            .fetch_add(1, Ordering::Relaxed);
        state
            .runtime
            .metrics
            .gateway_saved_tokens_est_total
            .fetch_add(est_tokens, Ordering::Relaxed);
        let mut res = (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )],
            cached,
        )
            .into_response();
        res.headers_mut().insert(
            HeaderName::from_static("x-embedroute-cache"),
            HeaderValue::from_static("semantic_hit"),
        );
        if let Ok(v) = HeaderValue::from_str(&decision.route) {
            res.headers_mut()
                .insert(HeaderName::from_static("x-embedroute-route"), v);
        }
        return Ok(Some(res));
    }

    let mut last_err = "no healthy upstream available".to_string();
    for (upstream_name, spec) in chain {
        if !gw.allow_upstream(&upstream_name) {
            last_err = format!("upstream '{upstream_name}' circuit open");
            continue;
        }
        let target_url = format!(
            "{}/v1/chat/completions",
            spec.base_url.trim_end_matches('/')
        );
        let mut upstream_body = serde_json::json!({
            "model": spec.model.as_deref().or(req.model.as_deref()).unwrap_or("default"),
            "messages": req.messages.iter().map(|m| serde_json::json!({
                "role": m.role,
                "content": m.content,
            })).collect::<Vec<_>>(),
            "stream": want_stream,
        });
        if let Some(mt) = req.max_tokens {
            upstream_body["max_tokens"] = serde_json::json!(mt);
        }
        if let Some(t) = req.temperature {
            upstream_body["temperature"] = serde_json::json!(t);
        }
        let body_bytes = serde_json::to_vec(&upstream_body).unwrap_or_default();
        let mut builder = gw
            .client()
            .post(&target_url)
            .timeout(std::time::Duration::from_millis(spec.timeout_ms.max(100)))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body_bytes);
        if let Some(env_name) = &spec.api_key_env
            && let Ok(key) = std::env::var(env_name)
        {
            builder = builder.bearer_auth(key);
        }
        match builder.send().await {
            Ok(resp) if resp.status().is_success() => {
                gw.record_success(&upstream_name);
                if want_stream {
                    let bytes = resp.bytes().await.map_err(|e| {
                        (
                            StatusCode::BAD_GATEWAY,
                            Json(ErrorBody {
                                error: e.to_string(),
                            }),
                        )
                    })?;
                    let mut out = (
                        StatusCode::OK,
                        [(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static("text/event-stream"),
                        )],
                        bytes,
                    )
                        .into_response();
                    out.headers_mut().insert(
                        HeaderName::from_static("x-embedroute-cache"),
                        HeaderValue::from_static("miss"),
                    );
                    if let Ok(v) = HeaderValue::from_str(&upstream_name) {
                        out.headers_mut()
                            .insert(HeaderName::from_static("x-embedroute-upstream"), v);
                    }
                    if let Ok(v) = HeaderValue::from_str(&decision.route) {
                        out.headers_mut()
                            .insert(HeaderName::from_static("x-embedroute-route"), v);
                    }
                    return Ok(Some(out));
                }
                let text = resp.text().await.map_err(|e| {
                    (
                        StatusCode::BAD_GATEWAY,
                        Json(ErrorBody {
                            error: e.to_string(),
                        }),
                    )
                })?;
                if let Some(vec) = query_vec {
                    let est_tokens = crate::gateway::estimate_tokens(&clean_query)
                        + crate::gateway::estimate_tokens(&text);
                    gw.store_response(
                        tenant.as_deref().map(str::to_string),
                        query_key,
                        vec,
                        text.clone(),
                        est_tokens,
                    );
                }
                let mut out = (
                    StatusCode::OK,
                    [(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("application/json"),
                    )],
                    text,
                )
                    .into_response();
                out.headers_mut().insert(
                    HeaderName::from_static("x-embedroute-cache"),
                    HeaderValue::from_static("miss"),
                );
                if let Ok(v) = HeaderValue::from_str(&upstream_name) {
                    out.headers_mut()
                        .insert(HeaderName::from_static("x-embedroute-upstream"), v);
                }
                if let Ok(v) = HeaderValue::from_str(&decision.route) {
                    out.headers_mut()
                        .insert(HeaderName::from_static("x-embedroute-route"), v);
                }
                return Ok(Some(out));
            }
            Ok(resp) => {
                gw.record_failure(&upstream_name);
                state
                    .runtime
                    .metrics
                    .gateway_upstream_errors_total
                    .fetch_add(1, Ordering::Relaxed);
                last_err = format!("upstream '{upstream_name}' returned {}", resp.status());
            }
            Err(err) => {
                gw.record_failure(&upstream_name);
                state
                    .runtime
                    .metrics
                    .gateway_upstream_errors_total
                    .fetch_add(1, Ordering::Relaxed);
                last_err = format!("upstream '{upstream_name}' failed: {err}");
            }
        }
    }

    Err((StatusCode::BAD_GATEWAY, Json(ErrorBody { error: last_err })))
}

async fn chat_completions(
    State(state): State<AppState>,
    ext: Option<axum::Extension<TenantId>>,
    Json(req): Json<ChatCompletionsRequest>,
) -> Result<Response, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    if req.messages.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "messages must contain at least one message".to_string(),
            }),
        ));
    }
    if let Some(gw) = state.runtime.gateway.clone() {
        let tenant = ext.and_then(|e| e.0.0);
        if let Some(proxied) = proxy_chat_via_gateway(&state, gw, tenant, &req).await? {
            return Ok(proxied);
        }
    }
    let embedder = state
        .registry
        .resolve(req.model.as_deref())
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorBody {
                    error: format!(
                        "model '{}' is not registered",
                        req.model.as_deref().unwrap_or_default()
                    ),
                }),
            )
        })?;
    if !embedder.supports_chat() {
        let msg = format!(
            "model '{}' is an encoder and does not support /v1/chat/completions",
            embedder.model_name()
        );
        state.tasks.record(
            "chat_completions",
            embedder.model_name(),
            embedder.precision_kind(),
            400,
            start.elapsed().as_secs_f64() * 1000.0,
            msg.clone(),
        );
        return Err((StatusCode::BAD_REQUEST, Json(ErrorBody { error: msg })));
    }

    let force_json = match req.response_format.as_ref().map(|r| r.kind.as_str()) {
        None | Some("text") => false,
        Some("json_object" | "json_schema") => true,
        Some(other) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!("unsupported response_format.type '{other}'"),
                }),
            ));
        }
    };

    let model = req
        .model
        .unwrap_or_else(|| embedder.model_name().to_string());
    let prompt = req
        .messages
        .iter()
        .map(|m| format!("{}: {}", m.role, m.content))
        .collect::<Vec<_>>()
        .join("\n");
    let sampling = SamplingParams {
        max_tokens: req.max_tokens.unwrap_or(64).clamp(1, 512),
        temperature: req.temperature.unwrap_or(0.0),
        top_k: req.top_k.unwrap_or(0),
        top_p: req.top_p.unwrap_or(1.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed.unwrap_or(42),
    };
    let stops = req.stop.map(StopSequences::into_vec).unwrap_or_default();
    let chat_id = format!("chatcmpl-{}", NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed));

    if req.stream.unwrap_or(false) {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let model_stream = model.clone();
        let id_stream = chat_id.clone();
        let max_stop_bytes = stops.iter().map(String::len).max().unwrap_or(0);
        tokio::task::spawn_blocking(move || {
            let send_sse_delta = |tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
                                  delta: &str|
             -> bool {
                let chunk = serde_json::json!({
                    "id": id_stream,
                    "object": "chat.completion.chunk",
                    "model": model_stream,
                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": serde_json::Value::Null}],
                });
                tx.blocking_send(Ok(Bytes::from(format!("data: {chunk}\n\n"))))
                    .is_ok()
            };
            let mut acc = String::new();
            let mut emitted_bytes = 0_usize;
            let mut hit_stop = false;
            let res = embedder.generate_chat_streaming_with_format(
                &prompt,
                sampling,
                None,
                force_json,
                |delta| {
                    if hit_stop {
                        return false;
                    }
                    acc.push_str(delta);
                    if let Some(pos) = stops
                        .iter()
                        .filter_map(|s| {
                            acc[emitted_bytes..]
                                .find(s.as_str())
                                .map(|p| emitted_bytes + p)
                        })
                        .min()
                    {
                        let tail = &acc[emitted_bytes..pos];
                        if !tail.is_empty() {
                            let _ = send_sse_delta(&tx, tail);
                        }
                        emitted_bytes = pos;
                        hit_stop = true;
                        return false;
                    }
                    let safe_end = if max_stop_bytes == 0 {
                        acc.len()
                    } else {
                        let raw = acc.len().saturating_sub(max_stop_bytes.saturating_sub(1));
                        let mut b = raw;
                        while b > emitted_bytes && !acc.is_char_boundary(b) {
                            b -= 1;
                        }
                        b
                    };
                    if safe_end > emitted_bytes {
                        let out_slice = &acc[emitted_bytes..safe_end];
                        emitted_bytes = safe_end;
                        return send_sse_delta(&tx, out_slice);
                    }
                    true
                },
            );
            if !hit_stop && res.is_ok() && emitted_bytes < acc.len() {
                let _ = send_sse_delta(&tx, &acc[emitted_bytes..]);
            }
            match res {
                Ok(_) => {
                    let done_chunk = serde_json::json!({
                        "id": id_stream,
                        "object": "chat.completion.chunk",
                        "model": model_stream,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    });
                    let _ = tx.blocking_send(Ok(Bytes::from(format!(
                        "data: {done_chunk}\n\ndata: [DONE]\n\n"
                    ))));
                }
                Err(err) => {
                    let err_chunk = serde_json::json!({"error": err.to_string()});
                    let _ = tx.blocking_send(Ok(Bytes::from(format!(
                        "data: {err_chunk}\n\ndata: [DONE]\n\n"
                    ))));
                }
            }
        });
        let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        return Ok(resp);
    }

    let (text, prompt_tokens, completion_tokens) = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            embedder
                .generate_chat_streaming_with_format(&prompt, sampling, None, force_json, |_| true)
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: e.to_string(),
                        }),
                    )
                })
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
    })
    .await?;

    let text = if stops.is_empty() {
        text
    } else {
        trim_at_stop(&text, &stops)
    };
    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let resolved_prec = state
        .registry
        .resolve(Some(&model))
        .map_or("unknown", |e| e.precision_kind());
    tracing::info!(
        endpoint = "/v1/chat/completions",
        %model,
        prompt_tokens,
        completion_tokens,
        latency_ms,
        "served chat completion"
    );
    state.tasks.record(
        "chat_completions",
        &model,
        resolved_prec,
        200,
        latency_ms,
        format!("prompt={prompt_tokens}, completion={completion_tokens}"),
    );

    Ok(Json(ChatCompletionsResponse {
        id: chat_id,
        object: "chat.completion".to_string(),
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: text,
            },
            finish_reason: "stop".to_string(),
        }],
        usage: ChatUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    })
    .into_response())
}

#[derive(Serialize)]
struct DiscoveredModel {
    name: String,
    model_path: String,
    format: String,
    kind: &'static str,
    arch: String,
    size_mb: f64,
}

#[derive(Deserialize)]
struct ImageEmbeddingRequest {
    #[serde(default)]
    model: Option<String>,
    pixels: Vec<f32>,
    #[serde(default)]
    encoding_format: Option<String>,
}

async fn vision_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": state.vision_registry.details(),
    }))
}

async fn load_vision_model(
    State(state): State<AppState>,
    Json(spec): Json<VisionEntrySpec>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    if spec.id.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "vision model id must be non-empty".to_string(),
            }),
        ));
    }
    let registry = state.vision_registry.clone();
    let id = spec.id.clone();
    let (arch, prec, img_size, patch_size, dim) = tokio::task::spawn_blocking(move || {
        let emb = build_vision_embedder_from_spec(&spec)?;
        let meta = (
            emb.arch_kind(),
            emb.precision_kind(),
            emb.image_size(),
            emb.patch_size(),
            emb.output_dim(),
        );
        registry.register(spec.id, emb)?;
        Ok::<_, crate::ServerError>(meta)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?
    .map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    state.tasks.record(
        "vision_load",
        &id,
        prec,
        200,
        latency_ms,
        format!("arch={arch}, {img_size}x{img_size}, patch={patch_size}, dim={dim}"),
    );

    Ok(Json(serde_json::json!({
        "status": "loaded",
        "id": id,
        "arch": arch,
        "precision": prec,
        "image_size": img_size,
        "patch_size": patch_size,
        "output_dim": dim,
    })))
}

async fn image_embeddings(
    State(state): State<AppState>,
    Json(req): Json<ImageEmbeddingRequest>,
) -> Result<Json<EmbeddingsResponse>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    let as_base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!(
                        "unsupported encoding_format '{other}', expected 'float' or 'base64'"
                    ),
                }),
            ));
        }
    };
    let embedder = state
        .vision_registry
        .resolve(req.model.as_deref())
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorBody {
                    error: "no vision model loaded; load one via POST /v1/vision/load".to_string(),
                }),
            )
        })?;
    let model = req
        .model
        .unwrap_or_else(|| embedder.model_name().to_string());
    let prec = embedder.precision_kind();
    let seq_tokens = embedder.seq_len();
    let pixels = req.pixels;

    let vec_vals = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            embedder.embed_image(&pixels).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
            })
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
    })
    .await?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let dim = vec_vals.len();
    let embedding = if as_base64 {
        EmbeddingValue::Base64(encode_f32_base64(&vec_vals))
    } else {
        EmbeddingValue::Float(vec_vals)
    };
    state.tasks.record(
        "image_embeddings",
        &model,
        prec,
        200,
        latency_ms,
        format!("patches={seq_tokens}, dim={dim}"),
    );

    Ok(Json(EmbeddingsResponse {
        object: "list".to_string(),
        model,
        data: vec![EmbeddingItem {
            object: "embedding".to_string(),
            index: 0,
            embedding,
        }],
        usage: UsageStats {
            prompt_tokens: seq_tokens,
            total_tokens: seq_tokens,
        },
    }))
}

#[derive(Deserialize)]
struct StudioBenchRequest {
    model_path: PathBuf,
    #[serde(default)]
    vocab_path: Option<PathBuf>,
    #[serde(default)]
    config_path: Option<PathBuf>,
    #[serde(default)]
    arch: Option<String>,
    #[serde(default)]
    precisions: Option<Vec<String>>,
    #[serde(default)]
    batch_sizes: Option<Vec<usize>>,
    #[serde(default)]
    iters: Option<usize>,
    #[serde(default)]
    max_seq_len: Option<usize>,
    #[serde(default)]
    include_cpu: Option<bool>,
    #[serde(default)]
    adapter: Option<String>,
}

async fn studio_bench(
    State(state): State<AppState>,
    Json(req): Json<StudioBenchRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    let model_name = req
        .model_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("bench-model")
        .to_string();
    let precisions = req.precisions.filter(|v| !v.is_empty()).unwrap_or_else(|| {
        vec![
            "f32".to_string(),
            "f16".to_string(),
            "i8".to_string(),
            "i4".to_string(),
        ]
    });
    let batch_sizes = req
        .batch_sizes
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![1, 8]);
    let iters = req.iters.unwrap_or(5).clamp(1, 50);
    let include_cpu = req.include_cpu.unwrap_or(true);
    let adapter_override = req
        .adapter
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let base_cfg = state.base_config.clone();
    let force_cpu = if adapter_override.is_some() {
        Some(false)
    } else {
        base_cfg.as_deref().map(|c| c.force_cpu)
    };
    let spec = ModelEntrySpec {
        id: model_name.clone(),
        model_path: req.model_path,
        vocab_path: req.vocab_path,
        config_path: req.config_path,
        arch: req.arch,
        precision: None,
        pooling: None,
        max_seq_len: req.max_seq_len,
        force_cpu,
        adapter: adapter_override,
    };

    let report = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            run_benchmark_matrix(
                base_cfg.as_deref(),
                &spec,
                &precisions,
                &batch_sizes,
                iters,
                include_cpu,
            )
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })
    })
    .await?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    state.tasks.record(
        "bench_matrix",
        &model_name,
        "multi",
        200,
        latency_ms,
        format!("rows={}, iters={iters}", report.rows.len()),
    );
    Ok(Json(serde_json::to_value(report).unwrap_or_default()))
}

#[derive(Deserialize)]
struct StudioRetrievalBenchRequest {
    model_path: PathBuf,
    #[serde(default)]
    vocab_path: Option<PathBuf>,
    #[serde(default)]
    config_path: Option<PathBuf>,
    #[serde(default)]
    arch: Option<String>,
    #[serde(default)]
    precisions: Option<Vec<String>>,
    #[serde(default)]
    modes: Option<Vec<crate::RetrievalMode>>,
    #[serde(default)]
    corpus: Option<crate::RetrievalCorpus>,
    #[serde(default)]
    iters: Option<usize>,
    #[serde(default)]
    max_seq_len: Option<usize>,
    #[serde(default)]
    include_cpu: Option<bool>,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    rerank: Option<crate::RetrievalRerankStrategy>,
    #[serde(default)]
    rerank_top_k: Option<usize>,
}

async fn studio_bench_retrieval(
    State(state): State<AppState>,
    Json(req): Json<StudioRetrievalBenchRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    let model_name = req
        .model_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("retrieval-model")
        .to_string();
    let precisions = req.precisions.filter(|v| !v.is_empty()).unwrap_or_else(|| {
        vec![
            "f32".to_string(),
            "f16".to_string(),
            "i8".to_string(),
            "i4".to_string(),
        ]
    });
    let modes = req.modes.filter(|v| !v.is_empty()).unwrap_or_else(|| {
        vec![
            crate::RetrievalMode::Dense,
            crate::RetrievalMode::Hybrid { alpha: 0.35 },
        ]
    });
    let corpus = req.corpus.unwrap_or_else(crate::default_retrieval_corpus);
    let iters = req.iters.unwrap_or(3).clamp(1, 20);
    let include_cpu = req.include_cpu.unwrap_or(true);
    let rerank = req.rerank.unwrap_or(crate::RetrievalRerankStrategy::None);
    let rerank_top_k = req
        .rerank_top_k
        .unwrap_or(20)
        .clamp(1, corpus.documents.len().max(1));
    let adapter_override = req
        .adapter
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let base_cfg = state.base_config.clone();
    let force_cpu = if adapter_override.is_some() {
        Some(false)
    } else {
        base_cfg.as_deref().map(|c| c.force_cpu)
    };
    let spec = ModelEntrySpec {
        id: model_name.clone(),
        model_path: req.model_path,
        vocab_path: req.vocab_path,
        config_path: req.config_path,
        arch: req.arch,
        precision: None,
        pooling: None,
        max_seq_len: req.max_seq_len,
        force_cpu,
        adapter: adapter_override,
    };

    let report = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            run_retrieval_benchmark(
                base_cfg.as_deref(),
                &spec,
                &precisions,
                &modes,
                &corpus,
                iters,
                include_cpu,
                rerank,
                rerank_top_k,
            )
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })
    })
    .await?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    state.tasks.record(
        "bench_retrieval",
        &model_name,
        "multi",
        200,
        latency_ms,
        format!("rows={}, iters={iters}", report.rows.len()),
    );
    Ok(Json(serde_json::to_value(report).unwrap_or_default()))
}

#[derive(Deserialize)]
struct StudioVerifyRequest {
    model_path: PathBuf,
    #[serde(default)]
    vocab_path: Option<PathBuf>,
    #[serde(default)]
    config_path: Option<PathBuf>,
    #[serde(default)]
    arch: Option<String>,
    #[serde(default)]
    precision: Option<String>,
    #[serde(default)]
    max_seq_len: Option<usize>,
    #[serde(default)]
    prompt: Option<String>,
}

fn scan_model_dir(dir: &std::path::Path, depth: usize, out: &mut Vec<DiscoveredModel>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && depth < 2 {
            scan_model_dir(&path, depth + 1, out);
            continue;
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        if matches!(ext.as_deref(), Some("safetensors" | "gguf"))
            && let Ok(meta) = entry.metadata()
        {
            let name = path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .filter(|s| *s != "models")
                .unwrap_or_else(|| {
                    path.file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("checkpoint")
                })
                .to_string();
            let (kind, arch) = inspect_checkpoint_arch(&path, None, None);
            out.push(DiscoveredModel {
                name,
                model_path: path.to_string_lossy().into_owned(),
                format: ext.unwrap_or_default(),
                kind,
                arch,
                size_mb: (meta.len() as f64) / (1024.0 * 1024.0),
            });
        }
    }
}

async fn studio_ui() -> Html<&'static str> {
    Html(web_assets::INDEX_HTML)
}

async fn studio_asset(Path(path): Path<String>) -> Response {
    let trimmed = path.trim_start_matches('/');
    let key = format!("assets/{trimmed}");
    match web_assets::lookup_asset(&key) {
        Some((mime, bytes)) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, mime),
                (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
            ],
            bytes,
        )
            .into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn studio_spa_fallback(uri: axum::http::Uri) -> Response {
    if uri.path().starts_with("/v1/") {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: "endpoint not found".to_string(),
            }),
        )
            .into_response();
    }
    Html(web_assets::INDEX_HTML).into_response()
}

async fn studio_gpu_status(
    State(state): State<AppState>,
) -> Result<Json<crate::gpu_telemetry::GpuStatusResponse>, (StatusCode, Json<ErrorBody>)> {
    let active_adapter = state.embedder.adapter_name().to_string();
    let active_backend = state.embedder.backend_kind().to_string();
    let active_precision = state.embedder.precision_kind().to_string();
    let loaded_models = state.registry.details();
    let status = tokio::task::spawn_blocking(move || {
        crate::gpu_telemetry::collect_gpu_status(
            active_adapter,
            active_backend,
            active_precision,
            loaded_models,
        )
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    Ok(Json(status))
}

async fn studio_catalog(State(state): State<AppState>) -> Json<serde_json::Value> {
    let mut on_disk = Vec::new();
    let models_dir = state.downloads.models_root();
    if models_dir.is_dir() {
        scan_model_dir(models_dir, 0, &mut on_disk);
    }
    if let Some(cfg) = &state.base_config
        && let Some(parent) = cfg.model_path.parent()
    {
        let already = on_disk
            .iter()
            .any(|m| std::path::Path::new(&m.model_path) == cfg.model_path);
        if !already && cfg.model_path.is_file() {
            scan_model_dir(parent, 2, &mut on_disk);
        }
    }
    on_disk.sort_by(|a, b| a.name.cmp(&b.name));
    let mut seen_canon = std::collections::HashSet::new();
    on_disk.retain(|item| {
        let key = std::fs::canonicalize(&item.model_path)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| item.model_path.clone());
        seen_canon.insert(key)
    });

    Json(serde_json::json!({
        "models_on_disk": on_disk,
        "presets": state.downloads.preset_catalog(),
        "loaded_models": state.registry.details(),
        "routes_path": state.routes_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
    }))
}

#[derive(Deserialize)]
struct StudioDownloadRequest {
    repo: String,
}

async fn studio_downloads(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "downloads": state.downloads.list_jobs(),
    }))
}

async fn studio_start_download(
    State(state): State<AppState>,
    Json(req): Json<StudioDownloadRequest>,
) -> Result<(StatusCode, Json<serde_json::Value>), (StatusCode, Json<ErrorBody>)> {
    let (job, already_active) = state
        .downloads
        .start_download(&req.repo, state.tasks.clone())
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(ErrorBody { error: e })))?;
    let status = if already_active {
        StatusCode::OK
    } else {
        StatusCode::ACCEPTED
    };
    Ok((
        status,
        Json(serde_json::json!({
            "job": job,
            "already_active": already_active,
        })),
    ))
}

async fn studio_cancel_download(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let job = state
        .downloads
        .cancel_job(&job_id)
        .map_err(|e| (StatusCode::NOT_FOUND, Json(ErrorBody { error: e })))?;
    Ok(Json(serde_json::json!({ "job": job })))
}

async fn studio_tasks(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "tasks": state.tasks.list(),
    }))
}

async fn studio_routes(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    if let Some(path) = &state.routes_path
        && let Ok(raw) = std::fs::read_to_string(path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        return Ok(Json(val));
    }
    let router = state.router.current().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    Ok(Json(serde_json::json!({
        "utterances": router.num_utterances(),
        "dim": router.dim(),
        "routes": [],
    })))
}

async fn studio_verify(
    State(state): State<AppState>,
    Json(req): Json<StudioVerifyRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    let precision_str = req.precision.unwrap_or_else(|| "f16".to_string());
    let prompt = req
        .prompt
        .unwrap_or_else(|| "EmbedRoute hardware-agnostic verification prompt".to_string());
    let base_cfg = state.base_config.clone();
    let cpu_spec = ModelEntrySpec {
        id: "verify-cpu".to_string(),
        model_path: req.model_path.clone(),
        vocab_path: req.vocab_path.clone(),
        config_path: req.config_path.clone(),
        arch: req.arch.clone(),
        precision: Some(precision_str.clone()),
        pooling: None,
        max_seq_len: req.max_seq_len,
        force_cpu: Some(true),
        adapter: None,
    };
    let gpu_spec = ModelEntrySpec {
        id: "verify-gpu".to_string(),
        force_cpu: Some(false),
        ..cpu_spec.clone()
    };

    let (arch, actual_prec, dim, adapter, backend, cos_sim, diff, min_cos) =
        run_guarded(&state, async move {
            tokio::task::spawn_blocking(move || {
                let min_cos = if precision_str.eq_ignore_ascii_case("i4")
                    || precision_str.eq_ignore_ascii_case("i4_packed")
                {
                    0.95_f32
                } else if precision_str.eq_ignore_ascii_case("i8")
                    || precision_str.eq_ignore_ascii_case("i8_packed")
                {
                    0.99_f32
                } else {
                    0.999_f32
                };

                let is_vision = inspect_checkpoint_arch(
                    &cpu_spec.model_path,
                    cpu_spec.config_path.as_deref(),
                    cpu_spec.arch.as_deref(),
                )
                .0 == "vision";

                if is_vision {
                    let cpu = build_vision_embedder_from_spec(&VisionEntrySpec {
                        id: "verify-cpu".to_string(),
                        model_path: cpu_spec.model_path.clone(),
                        config_path: cpu_spec.config_path.clone(),
                        precision: Some("f32".to_string()),
                        force_cpu: Some(true),
                        adapter: None,
                    })?;
                    let gpu = build_vision_embedder_from_spec(&VisionEntrySpec {
                        id: "verify-gpu".to_string(),
                        model_path: gpu_spec.model_path.clone(),
                        config_path: gpu_spec.config_path.clone(),
                        precision: Some(precision_str.clone()),
                        force_cpu: Some(false),
                        adapter: None,
                    })?;
                    let pixels = deterministic_vision_pixels(cpu.num_channels(), cpu.image_size());
                    let expected = cpu
                        .embed_image(&pixels)
                        .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()))?;
                    let actual = gpu
                        .embed_image(&pixels)
                        .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()))?;
                    let cos_sim: f32 = expected.iter().zip(actual.iter()).map(|(a, b)| a * b).sum();
                    let diff = max_abs_diff(&expected, &actual)?;
                    return Ok::<_, crate::ServerError>((
                        gpu.arch_kind(),
                        gpu.precision_kind(),
                        gpu.output_dim(),
                        gpu.adapter_name().to_string(),
                        "gpu",
                        cos_sim,
                        diff,
                        min_cos,
                    ));
                }

                let cpu = build_embedder_from_spec(base_cfg.as_deref(), &cpu_spec)?;
                let gpu = build_embedder_from_spec(base_cfg.as_deref(), &gpu_spec)?;
                let expected = cpu
                    .embed(&prompt)
                    .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()))?;
                let actual = gpu
                    .embed(&prompt)
                    .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()))?;
                let cos_sim: f32 = expected.iter().zip(actual.iter()).map(|(a, b)| a * b).sum();
                let diff = max_abs_diff(&expected, &actual)?;
                Ok::<_, crate::ServerError>((
                    gpu.arch_kind(),
                    gpu.precision_kind(),
                    gpu.dim(),
                    gpu.adapter_name().to_string(),
                    gpu.backend_kind(),
                    cos_sim,
                    diff,
                    min_cos,
                ))
            })
            .await
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
            })?
            .map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
            })
        })
        .await?;

    let passed = cos_sim >= min_cos;
    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let model_label = req
        .model_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("verify-model");
    state.tasks.record(
        "verify_parity",
        model_label,
        actual_prec,
        200,
        latency_ms,
        format!("cos={cos_sim:.5}, max_diff={diff:.2e}, passed={passed}"),
    );

    Ok(Json(serde_json::json!({
        "passed": passed,
        "arch": arch,
        "precision": actual_prec,
        "dim": dim,
        "backend": backend,
        "adapter": adapter,
        "cosine_similarity": cos_sim,
        "max_abs_diff": diff,
        "min_required_cos": min_cos,
        "latency_ms": latency_ms,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use embedroute_router::{Generation, RouteDefinition, RouterConfig, RouterError};

    struct FixedDimEmbedder;

    impl TextEmbedder for FixedDimEmbedder {
        fn dim(&self) -> usize {
            2
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            if text.contains("invoice") {
                Ok(vec![1.0, 0.0])
            } else {
                Ok(vec![0.0, 1.0])
            }
        }
    }

    #[test]
    fn route_state_returns_501_without_route_store() {
        let err = route_state_from_store(None).expect_err("expected 501 without RouteStore");
        assert_eq!(err.0, StatusCode::NOT_IMPLEMENTED);
        assert!(err.1.0.error.contains("RouteStore"));
    }

    #[test]
    fn route_state_reports_counts_tombstones_and_ignores_stale_mutations() {
        let store = RouteStore::new(Arc::new(FixedDimEmbedder), RouterConfig::default(), None);

        let applied_upsert = store
            .apply(RouteMutation::Upsert {
                generation: Generation(2),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["invoice".to_string(), "receipt".to_string()],
                    threshold: 0.75,
                },
            })
            .expect("upsert succeeds");
        assert!(applied_upsert.applied);

        let ignored_stale = store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["old".to_string()],
                    threshold: 0.5,
                },
            })
            .expect("stale upsert returns outcome");
        assert!(!ignored_stale.applied);
        assert_eq!(ignored_stale.active_generation, Generation(2));

        let applied_second = store
            .apply(RouteMutation::Upsert {
                generation: Generation(3),
                route: RouteDefinition {
                    name: "ops".to_string(),
                    utterances: vec!["deploy".to_string()],
                    threshold: 0.8,
                },
            })
            .expect("second upsert succeeds");
        assert!(applied_second.applied);

        let applied_delete = store
            .apply(RouteMutation::Delete {
                generation: Generation(4),
                name: "billing".to_string(),
            })
            .expect("delete succeeds");
        assert!(applied_delete.applied);

        let Json(summary) =
            route_state_from_store(Some(&store)).expect("route_state returns summary");
        assert_eq!(summary.active_generation, Generation(4));
        assert_eq!(summary.active_count, 1);
        assert_eq!(summary.tombstone_count, 1);
        assert_eq!(summary.routes.len(), 2);
        assert_eq!(summary.routes[0].name, "billing");
        assert_eq!(summary.routes[0].kind, "tombstone");
        assert_eq!(summary.routes[0].generation, Generation(4));
        assert_eq!(summary.routes[0].utterance_count, None);
        assert_eq!(summary.routes[1].name, "ops");
        assert_eq!(summary.routes[1].kind, "active");
        assert_eq!(summary.routes[1].generation, Generation(3));
        assert_eq!(summary.routes[1].utterance_count, Some(1));
    }
}

mod inference;
mod routes_api;
mod studio;
mod vision;

use inference::{chat_completions, decisions, embeddings, rerank, route, tei_embed, tei_rerank};
pub use routes_api::{
    ReplicateRoutesRequest, ReplicateRoutesResponse, RouteLogQuery, RouteLogResponse,
};
use routes_api::{mutate_route, reload_routes, replicate_routes, route_log, route_state};
use studio::{
    studio_asset, studio_bench, studio_bench_retrieval, studio_cancel_download, studio_catalog,
    studio_downloads, studio_gpu_status, studio_routes, studio_spa_fallback, studio_start_download,
    studio_tasks, studio_ui, studio_verify,
};
use vision::{image_embeddings, load_vision_model, vision_models};

use std::collections::VecDeque;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
pub(super) use axum::extract::Query;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderName, HeaderValue, Request, StatusCode, header};
use axum::middleware::{self, Next};
pub(super) use axum::response::Html;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
pub(super) use bytes::Bytes;
pub(super) use embedroute_core::{SamplingParams, max_abs_diff};
use embedroute_router::{RouteDecision, RouteStore, TextEmbedder};
pub(super) use embedroute_router::{RouteMutation, RouteStateSnapshot, RouteStateSummary};
use serde::{Deserialize, Serialize};
pub(super) use tokio_stream::wrappers::ReceiverStream;

use crate::backend::BertEmbedder;
use crate::hf_hub::DownloadManager;
pub(super) use crate::web_assets;
use crate::{
    HotRouter, ModelEntrySpec, ModelRegistry, ServerConfig, ServerRuntime, VisionRegistry,
    build_embedder_from_spec, verify_bearer,
};
pub(super) use crate::{
    RoutesManifest, VisionEntrySpec, apply_matryoshka, build_router_from_manifest,
    build_vision_embedder_from_spec, deterministic_vision_pixels, encode_f32_base64,
    inspect_checkpoint_arch, run_benchmark_matrix, run_retrieval_benchmark,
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
pub(super) struct HealthResponse<'a> {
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

pub(super) fn trim_at_stop(text: &str, stops: &[String]) -> String {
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
pub(super) struct ModelCard {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

#[derive(Serialize)]
pub(super) struct ModelsListResponse {
    object: &'static str,
    data: Vec<ModelCard>,
}

#[derive(Serialize)]
pub(super) struct ReloadRoutesResponse {
    status: &'static str,
    utterances: usize,
    gpu_scorer: bool,
    applied: bool,
    generation: u64,
    embed_ms: f64,
    accept_to_visible_ms: f64,
}

#[derive(Debug, Serialize)]
pub(super) struct ErrorBody {
    error: String,
}

pub fn build_http_router(state: AppState) -> Router {
    let max_body_bytes = state.runtime.max_body_bytes.max(1024);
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
        .route(
            "/v1/embeddings",
            post(embeddings).layer(DefaultBodyLimit::max(max_body_bytes)),
        )
        .route(
            "/v1/embeddings/image",
            post(image_embeddings).layer(DefaultBodyLimit::max(32 * 1024 * 1024)),
        )
        .route("/v1/vision/models", get(vision_models))
        .route("/v1/vision/load", post(load_vision_model))
        .route(
            "/v1/rerank",
            post(rerank).layer(DefaultBodyLimit::max(max_body_bytes)),
        )
        .route(
            "/embed",
            post(tei_embed).layer(DefaultBodyLimit::max(max_body_bytes)),
        )
        .route(
            "/rerank",
            post(tei_rerank).layer(DefaultBodyLimit::max(max_body_bytes)),
        )
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/route", post(route))
        .route("/v1/decisions", post(decisions))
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
    let is_studio_route = path.starts_with("/v1/studio/");
    if is_studio_route && !state.runtime.enable_studio {
        let mut res = (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "studio endpoints are disabled (set EMBEDROUTE_ENABLE_STUDIO=true)"
                    .to_string(),
            }),
        )
            .into_response();
        attach_audit_and_cors(&mut res, &state, &req_id);
        return res;
    }

    let is_studio_compute_route = matches!(
        path.as_str(),
        "/v1/studio/bench" | "/v1/studio/bench-retrieval" | "/v1/studio/verify"
    ) || (method == "POST" && path == "/v1/studio/downloads");
    let is_admin_route = matches!(
        path.as_str(),
        "/v1/routes/mutate"
            | "/v1/routes/reload"
            | "/v1/routes/replicate"
            | "/v1/routes/log"
            | "/v1/models/load"
            | "/v1/vision/load"
            | "/v1/gateway/upstreams"
            | "/v1/studio/bench"
            | "/v1/studio/bench-retrieval"
            | "/v1/studio/verify"
    ) || (method == "DELETE" && path.starts_with("/v1/models/"))
        || (method == "POST" && path == "/v1/studio/downloads")
        || (method == "DELETE" && path.starts_with("/v1/studio/downloads/"));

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

    if path == "/metrics" && state.runtime.metrics_protect {
        let authorized = if let Some(tenant_registry) = &state.runtime.tenants {
            matches!(
                tenant_registry.authenticate(auth_header.as_deref()),
                Some((ctx, _)) if ctx.is_admin
            )
        } else {
            let required_key = state
                .runtime
                .admin_key
                .as_deref()
                .or(state.runtime.api_key.as_deref());
            required_key.is_some() && verify_bearer(required_key, auth_header.as_deref())
        };
        if !authorized {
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
    }

    let is_api_route = path.starts_with("/v1/") || path == "/embed" || path == "/rerank";
    if is_api_route {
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
                    if !allowed && (!is_studio_route || is_studio_compute_route) {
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

    let is_compute_route = is_api_route && (!is_studio_route || is_studio_compute_route);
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
    if !state.embedder.is_healthy() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "unhealthy",
                "error": "gpu context or inference worker is unhealthy",
            })),
        );
    }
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

pub(super) fn validate_model_paths(
    runtime: &ServerRuntime,
    model_path: &std::path::Path,
    vocab_path: Option<&std::path::Path>,
    config_path: Option<&std::path::Path>,
) -> Result<(), (StatusCode, Json<ErrorBody>)> {
    let map_err = |error: String| (StatusCode::FORBIDDEN, Json(ErrorBody { error }));
    runtime.validate_model_path(model_path).map_err(map_err)?;
    if let Some(vp) = vocab_path {
        runtime.validate_model_path(vp).map_err(map_err)?;
    }
    if let Some(cp) = config_path {
        runtime.validate_model_path(cp).map_err(map_err)?;
    }
    Ok(())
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
    validate_model_paths(
        &state.runtime,
        &spec.model_path,
        spec.vocab_path.as_deref(),
        spec.config_path.as_deref(),
    )?;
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
    let (kv_used, kv_total, kv_prefixes, kv_preemptions) = state
        .embedder
        .kv_pool_stats()
        .map_or((0, 0, 0, 0), |(s, p)| {
            (s.used_pages, s.total_pages, s.cached_prefixes, p)
        });
    let gpu_healthy = usize::from(state.embedder.is_healthy());
    let gpu_errors_total = state.embedder.gpu_errors_total();
    let batcher_queue_depth = state.embedder.batcher_queue_depth();
    let batcher_rejected_total = state.embedder.batcher_rejected_total();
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
         embedroute_replication_lag_generations {}\n\
         # TYPE embedroute_kv_pages_used gauge\n\
         embedroute_kv_pages_used {}\n\
         # TYPE embedroute_kv_pages_total gauge\n\
         embedroute_kv_pages_total {}\n\
         # TYPE embedroute_kv_cached_prefixes gauge\n\
         embedroute_kv_cached_prefixes {}\n\
         # TYPE embedroute_kv_preemptions_total counter\n\
         embedroute_kv_preemptions_total {}\n\
         # TYPE embedroute_gpu_healthy gauge\n\
         embedroute_gpu_healthy {}\n\
         # TYPE embedroute_gpu_errors_total counter\n\
         embedroute_gpu_errors_total {}\n\
         # TYPE embedroute_batcher_queue_depth gauge\n\
         embedroute_batcher_queue_depth {}\n\
         # TYPE embedroute_batcher_rejected_total counter\n\
         embedroute_batcher_rejected_total {}\n",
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
        kv_used,
        kv_total,
        kv_prefixes,
        kv_preemptions,
        gpu_healthy,
        gpu_errors_total,
        batcher_queue_depth,
        batcher_rejected_total,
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

async fn healthz(State(state): State<AppState>) -> impl IntoResponse {
    let healthy = state.embedder.is_healthy();
    let status = if healthy {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    let body = HealthResponse {
        status: if healthy { "ok" } else { "unhealthy" },
        backend: state.embedder.backend_kind(),
        arch: state.embedder.arch_kind(),
        precision: state.embedder.precision_kind(),
        adapter: state.embedder.adapter_name(),
        model: state.embedder.model_name(),
    };
    (status, Json(serde_json::to_value(body).unwrap_or_default()))
}

#[derive(Clone, Default)]
pub(super) struct TenantId(Option<Arc<str>>);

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

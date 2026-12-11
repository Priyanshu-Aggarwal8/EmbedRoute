use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use embedroute_router::{RouteDecision, SemanticRouter, TextEmbedder};
use serde::{Deserialize, Serialize};

use crate::backend::BertEmbedder;
use crate::{HotRouter, RoutesManifest, apply_matryoshka, build_router_from_manifest};

#[derive(Clone)]
pub struct AppState {
    pub router: HotRouter,
    pub embedder: Arc<BertEmbedder>,
    pub routes_path: Option<PathBuf>,
}

impl AppState {
    pub fn new(router: Arc<SemanticRouter>, embedder: Arc<BertEmbedder>) -> Self {
        Self {
            router: HotRouter::new(router),
            embedder,
            routes_path: None,
        }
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
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EmbeddingItem {
    pub object: String,
    pub index: usize,
    pub embedding: Vec<f32>,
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

#[derive(Serialize)]
struct ModelCard<'a> {
    id: &'a str,
    object: &'static str,
    owned_by: &'static str,
}

#[derive(Serialize)]
struct ModelsListResponse<'a> {
    object: &'static str,
    data: Vec<ModelCard<'a>>,
}

#[derive(Serialize)]
struct ReloadRoutesResponse {
    status: &'static str,
    utterances: usize,
    gpu_scorer: bool,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

pub fn build_http_router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/route", post(route))
        .route("/v1/routes/reload", post(reload_routes))
        .with_state(state)
}

async fn reload_routes(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Json<ReloadRoutesResponse>, (StatusCode, Json<ErrorBody>)> {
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

    let embedder = state.embedder.clone();
    let router_handle = state.router.clone();
    let (utterances, gpu_scorer) = tokio::task::spawn_blocking(move || {
        let (next, uses_gpu) = build_router_from_manifest(&embedder, manifest)?;
        let num_utt = next.num_utterances();
        router_handle.swap(next)?;
        Ok::<_, crate::ServerError>((num_utt, uses_gpu))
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

    tracing::info!(
        endpoint = "/v1/routes/reload",
        utterances,
        gpu_scorer,
        "reloaded semantic routes"
    );

    Ok(Json(ReloadRoutesResponse {
        status: "reloaded",
        utterances,
        gpu_scorer,
    }))
}

async fn models(State(state): State<AppState>) -> Json<serde_json::Value> {
    let body = ModelsListResponse {
        object: "list",
        data: vec![ModelCard {
            id: state.embedder.model_name(),
            object: "model",
            owned_by: "embedroute",
        }],
    };
    Json(serde_json::to_value(body).unwrap_or_default())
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
         embedroute_embed_duration_seconds_sum {:.6}\n",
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
    );
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        body,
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

    let dimensions = req.dimensions;
    let model_dim = state.embedder.dim();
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
        .unwrap_or_else(|| state.embedder.model_name().to_string());
    let embedder = state.embedder.clone();

    let (data, total_tokens) = tokio::task::spawn_blocking(move || {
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
            .map(|(index, embedding)| EmbeddingItem {
                object: "embedding".to_string(),
                index,
                embedding,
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
    })??;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    tracing::info!(
        endpoint = "/v1/embeddings",
        count = data.len(),
        total_tokens,
        latency_ms,
        "served embeddings"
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

async fn route(
    State(state): State<AppState>,
    Json(req): Json<RouteRequest>,
) -> Result<Json<RouteResponse>, (StatusCode, Json<ErrorBody>)> {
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
            let decision = tokio::task::spawn_blocking(move || match top_k {
                Some(k) => router.route_with_top_k(&input, k),
                None => router.route(&input),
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
            })?;

            tracing::info!(
                endpoint = "/v1/route",
                route = %decision.route,
                matched = decision.matched,
                score = decision.score,
                cache_hit = decision.cache_hit,
                latency_ms = decision.latency_ms,
                "routed query"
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
            let decisions = tokio::task::spawn_blocking(move || {
                let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
                match top_k {
                    Some(k) => router.route_batch_with_top_k(&refs, k),
                    None => router.route_batch(&refs),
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
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
            })?;

            tracing::info!(
                endpoint = "/v1/route",
                count = decisions.len(),
                "routed batch"
            );

            Ok(Json(RouteResponse::Batch {
                object: "list".to_string(),
                data: decisions,
            }))
        }
    }
}

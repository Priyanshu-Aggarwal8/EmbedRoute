use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use embedroute_router::{RouteDecision, SemanticRouter, TextEmbedder};
use serde::{Deserialize, Serialize};

use crate::backend::BertEmbedder;

#[derive(Clone)]
pub struct AppState {
    pub router: Arc<SemanticRouter>,
    pub embedder: Arc<BertEmbedder>,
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
        .with_state(state)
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
    let r = state.router.stats().unwrap_or_default();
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

    let model = req
        .model
        .unwrap_or_else(|| state.embedder.model_name().to_string());
    let embedder = state.embedder.clone();

    let (data, total_tokens) = tokio::task::spawn_blocking(move || {
        let tokens: usize = inputs.iter().map(|t| embedder.count_tokens(t)).sum();
        let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let vectors = embedder.embed_batch(&refs).map_err(|err| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: err.to_string(),
                }),
            )
        })?;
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
    let router = state.router.clone();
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

use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use embedroute_router::{RouteDecision, SemanticRouter};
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
    pub input: String,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

pub fn build_http_router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/route", post(route))
        .with_state(state)
}

async fn healthz(State(state): State<AppState>) -> Json<serde_json::Value> {
    let body = HealthResponse {
        status: "ok",
        backend: state.embedder.backend_kind(),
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
        let mut items = Vec::with_capacity(inputs.len());
        let mut tokens = 0_usize;
        for (index, text) in inputs.iter().enumerate() {
            tokens += embedder.count_tokens(text);
            let vec = embedder.embed_text(text).map_err(|err| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorBody { error: err }),
                )
            })?;
            items.push(EmbeddingItem {
                object: "embedding".to_string(),
                index,
                embedding: vec,
            });
        }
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
) -> Result<Json<RouteDecision>, (StatusCode, Json<ErrorBody>)> {
    let router = state.router.clone();
    let input = req.input;
    let decision = tokio::task::spawn_blocking(move || router.route(&input))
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

    Ok(Json(decision))
}

trait EmbedTextHelper {
    fn embed_text(&self, text: &str) -> Result<Vec<f32>, String>;
}

impl EmbedTextHelper for BertEmbedder {
    fn embed_text(&self, text: &str) -> Result<Vec<f32>, String> {
        use embedroute_router::TextEmbedder;
        self.embed(text).map_err(|e| e.to_string())
    }
}

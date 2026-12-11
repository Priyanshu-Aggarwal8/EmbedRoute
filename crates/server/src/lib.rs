pub mod backend;
pub mod grpc;
pub mod http;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use embedroute_core::{BertConfig, BertWeights, WordPieceTokenizer};
use embedroute_router::{RouteDefinition, RouterConfig, SemanticRouter};
use serde::{Deserialize, Serialize};
use thiserror::Error;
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub http_addr: String,
    pub grpc_addr: String,
    pub model_path: PathBuf,
    pub vocab_path: PathBuf,
    pub routes_path: PathBuf,
    pub max_seq_len: usize,
    pub force_cpu: bool,
    pub model_name: String,
}

#[derive(Debug, Deserialize)]
pub struct RoutesManifest {
    pub fallback_route: Option<String>,
    pub exact_cache_capacity: Option<usize>,
    pub routes: Vec<RouteDefinition>,
}

pub fn load_server_components(
    cfg: &ServerConfig,
    bert_config: BertConfig,
) -> Result<(Arc<SemanticRouter>, Arc<backend::BertEmbedder>), ServerError> {
    let weights = BertWeights::from_safetensors_file(&cfg.model_path, bert_config)?;
    let tokenizer = Arc::new(WordPieceTokenizer::from_vocab_file(&cfg.vocab_path)?);
    let embedder = Arc::new(backend::BertEmbedder::from_weights(
        weights,
        tokenizer,
        cfg.max_seq_len,
        &cfg.model_name,
        cfg.force_cpu,
    )?);

    let manifest_bytes = std::fs::read(&cfg.routes_path)?;
    let manifest: RoutesManifest = serde_json::from_slice(&manifest_bytes)?;
    let router_cfg = RouterConfig {
        fallback_route: manifest
            .fallback_route
            .unwrap_or_else(|| "fallback".to_string()),
        exact_cache_capacity: manifest.exact_cache_capacity.unwrap_or(1024),
        normalize_cache_keys: true,
    };
    let router = Arc::new(SemanticRouter::new(
        embedder.clone(),
        manifest.routes,
        router_cfg,
    )?);

    Ok((router, embedder))
}

pub async fn serve_dual(
    http_addr: SocketAddr,
    grpc_addr: SocketAddr,
    router: Arc<SemanticRouter>,
    embedder: Arc<backend::BertEmbedder>,
) -> Result<(), ServerError> {
    let http_listener = tokio::net::TcpListener::bind(http_addr).await?;
    let grpc_listener = tokio::net::TcpListener::bind(grpc_addr).await?;

    let app = http::build_http_router(http::AppState {
        router: router.clone(),
        embedder: embedder.clone(),
    });
    let grpc_svc = grpc::EmbedRouteGrpcService::new(router, embedder);

    let http_task = async move {
        axum::serve(http_listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
            .map_err(ServerError::Io)
    };
    let grpc_task = async move {
        TonicServer::builder()
            .add_service(grpc_svc)
            .serve_with_incoming_shutdown(TcpIncoming::from(grpc_listener), shutdown_signal())
            .await
            .map_err(ServerError::Tonic)
    };

    tokio::try_join!(http_task, grpc_task)?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

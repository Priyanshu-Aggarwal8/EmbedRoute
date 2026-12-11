use std::net::SocketAddr;
use std::path::PathBuf;

use embedroute_core::PoolingStrategy;
use embedroute_server::{ServerConfig, load_server_components_auto, serve_dual_with_routes_path};

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let Some(model_path) = std::env::var_os("EMBEDROUTE_MODEL").map(PathBuf::from) else {
        tracing::info!(
            "set EMBEDROUTE_MODEL, EMBEDROUTE_VOCAB, and EMBEDROUTE_ROUTES to start the server"
        );
        return;
    };
    let vocab_path = if let Some(p) = std::env::var_os("EMBEDROUTE_VOCAB").map(PathBuf::from) {
        p
    } else if model_path.with_file_name("tokenizer.json").is_file() {
        model_path.with_file_name("tokenizer.json")
    } else if model_path.with_file_name("vocab.txt").is_file() {
        model_path.with_file_name("vocab.txt")
    } else {
        tracing::error!(
            "EMBEDROUTE_VOCAB is required (no tokenizer.json or vocab.txt beside model)"
        );
        std::process::exit(1);
    };
    let Some(routes_path) = std::env::var_os("EMBEDROUTE_ROUTES").map(PathBuf::from) else {
        tracing::error!("EMBEDROUTE_ROUTES is required");
        std::process::exit(1);
    };

    let http_addr_str =
        std::env::var("EMBEDROUTE_HTTP_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".to_string());
    let grpc_addr_str =
        std::env::var("EMBEDROUTE_GRPC_ADDR").unwrap_or_else(|_| "0.0.0.0:50051".to_string());
    let force_cpu = std::env::var("EMBEDROUTE_BACKEND")
        .map(|v| v.eq_ignore_ascii_case("cpu"))
        .unwrap_or(false);
    let config_path = std::env::var_os("EMBEDROUTE_CONFIG").map(PathBuf::from);
    let arch = std::env::var("EMBEDROUTE_ARCH").ok();
    let precision = std::env::var("EMBEDROUTE_PRECISION").unwrap_or_else(|_| "f32".to_string());
    let pooling = std::env::var("EMBEDROUTE_POOLING").ok().and_then(|v| {
        if v.eq_ignore_ascii_case("cls") {
            Some(PoolingStrategy::Cls)
        } else if v.eq_ignore_ascii_case("mean") {
            Some(PoolingStrategy::Mean)
        } else {
            None
        }
    });
    let max_seq_len = std::env::var("EMBEDROUTE_MAX_SEQ_LEN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(128);
    let model_name =
        std::env::var("EMBEDROUTE_MODEL_NAME").unwrap_or_else(|_| "bge-small-en-v1.5".to_string());
    let batch_max_size = std::env::var("EMBEDROUTE_BATCH_MAX_SIZE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(32);
    let batch_window_ms = std::env::var("EMBEDROUTE_BATCH_WINDOW_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(2);
    let query_prefix = std::env::var("EMBEDROUTE_QUERY_PREFIX").ok();
    let document_prefix = std::env::var("EMBEDROUTE_DOC_PREFIX").ok();
    let exact_cache_capacity = std::env::var("EMBEDROUTE_EXACT_CACHE_CAP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    let semantic_cache_capacity = std::env::var("EMBEDROUTE_SEMANTIC_CACHE_CAP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    let semantic_cache_threshold = std::env::var("EMBEDROUTE_SEMANTIC_CACHE_THRESHOLD")
        .ok()
        .and_then(|v| v.parse::<f32>().ok());
    let route_index_path = std::env::var_os("EMBEDROUTE_ROUTE_INDEX").map(PathBuf::from);

    let cfg = ServerConfig {
        http_addr: http_addr_str.clone(),
        grpc_addr: grpc_addr_str.clone(),
        model_path,
        vocab_path,
        routes_path,
        config_path,
        arch,
        precision,
        pooling,
        max_seq_len,
        force_cpu,
        model_name,
        batch_max_size,
        batch_window_ms,
        query_prefix,
        document_prefix,
        exact_cache_capacity,
        semantic_cache_capacity,
        semantic_cache_threshold,
        route_index_path,
    };

    let (router, embedder) = load_server_components_auto(&cfg).unwrap_or_else(|e| {
        tracing::error!(error = %e, "failed to load model or routes");
        std::process::exit(1);
    });

    let http_addr: SocketAddr = http_addr_str.parse().expect("valid HTTP address");
    let grpc_addr: SocketAddr = grpc_addr_str.parse().expect("valid gRPC address");

    tracing::info!(
        %http_addr,
        %grpc_addr,
        backend = embedder.backend_kind(),
        arch = embedder.arch_kind(),
        precision = embedder.precision_kind(),
        adapter = embedder.adapter_name(),
        "starting embedroute dual HTTP/gRPC server"
    );

    if let Err(err) = serve_dual_with_routes_path(
        http_addr,
        grpc_addr,
        router,
        embedder,
        Some(cfg.routes_path),
    )
    .await
    {
        tracing::error!(error = %err, "server exited with error");
        std::process::exit(1);
    }
}

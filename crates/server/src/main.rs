use std::net::SocketAddr;
use std::path::PathBuf;

use embedroute_core::BertConfig;
use embedroute_server::{ServerConfig, load_server_components, serve_dual};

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
    let Some(vocab_path) = std::env::var_os("EMBEDROUTE_VOCAB").map(PathBuf::from) else {
        tracing::error!("EMBEDROUTE_VOCAB is required");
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

    let cfg = ServerConfig {
        http_addr: http_addr_str.clone(),
        grpc_addr: grpc_addr_str.clone(),
        model_path,
        vocab_path,
        routes_path,
        max_seq_len: 128,
        force_cpu,
        model_name: "bge-small-en-v1.5".to_string(),
    };

    let (router, embedder) = load_server_components(&cfg, BertConfig::bge_small_en_v1_5())
        .unwrap_or_else(|e| {
            tracing::error!(error = %e, "failed to load model or routes");
            std::process::exit(1);
        });

    let http_addr: SocketAddr = http_addr_str.parse().expect("valid HTTP address");
    let grpc_addr: SocketAddr = grpc_addr_str.parse().expect("valid gRPC address");

    tracing::info!(
        %http_addr,
        %grpc_addr,
        backend = embedder.backend_kind(),
        adapter = embedder.adapter_name(),
        "starting embedroute dual HTTP/gRPC server"
    );

    if let Err(err) = serve_dual(http_addr, grpc_addr, router, embedder).await {
        tracing::error!(error = %err, "server exited with error");
        std::process::exit(1);
    }
}

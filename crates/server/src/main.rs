use embedroute_server::ServerConfig;

fn main() {
    tracing_subscriber::fmt::init();
    let cfg = ServerConfig::default();
    tracing::info!(
        http_addr = %cfg.http_addr,
        grpc_addr = %cfg.grpc_addr,
        "embedroute server initialized"
    );
}

FROM rust:1-bookworm AS builder

WORKDIR /src
COPY Cargo.toml Cargo.loc[k] ./
COPY crates ./crates
COPY benches ./benches
COPY frontend/dist ./frontend/dist

RUN cargo build --release -p embedroute-server --bin embedroute-server

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libvulkan1 \
    mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /src/target/release/embedroute-server /usr/local/bin/embedroute-server
COPY examples/routes.json /app/examples/routes.json

ENV EMBEDROUTE_HTTP_ADDR=0.0.0.0:8080
ENV EMBEDROUTE_GRPC_ADDR=0.0.0.0:50051
ENV EMBEDROUTE_ROUTES=/app/examples/routes.json

EXPOSE 8080 50051

LABEL org.opencontainers.image.source="https://github.com/Priyanshu-Aggarwal8/EmbedRoute"
LABEL org.opencontainers.image.description="Zero-CUDA hardware-agnostic GPU embedding, reranking, semantic routing, and causal decode server in Rust + wgpu."
LABEL org.opencontainers.image.licenses="MIT OR Apache-2.0"

ENTRYPOINT ["/usr/local/bin/embedroute-server"]

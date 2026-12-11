FROM rust:1.88-bookworm AS builder

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY benches ./benches

RUN cargo build --release -p embedroute-server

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

ENTRYPOINT ["/usr/local/bin/embedroute-server"]

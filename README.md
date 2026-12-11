# EmbedRoute

Hardware-agnostic GPU embedding and semantic routing server in Rust and WGSL (`wgpu` over Vulkan, Metal, and DX12).

## Goals

- Run Transformer embedding models (`bge-small-en-v1.5`, `all-MiniLM-L6-v2`) across AMD, Apple Silicon, NVIDIA, and CPU Vulkan adapters without CUDA lock-in.
- Keep every tensor operation explicit and readable: flat row-major `f32` storage, CPU golden references, and differential tests enforcing `1e-4` parity against `wgpu` compute shaders.
- Serve OpenAI-compatible HTTP (`/v1/embeddings`, `/v1/route`, `/healthz`) via `axum` and gRPC (`embedroute.v1.EmbedRouteService`) via `tonic` with an L1 exact cache and L2 cosine-similarity route matrix.

## Workspace structure

| Crate | Purpose |
| --- | --- |
| `embedroute-core` (`crates/core`) | Contiguous `Tensor` types, WordPiece tokenizer, `safetensors` loader, and CPU golden math ops |
| `embedroute-gpu` (`crates/gpu-kernels`) | `wgpu` device/queue management, WGSL compute shaders, `GpuBertModel`, and `naga` validation |
| `embedroute-router` (`crates/router`) | Route manifest, L1 exact cache, and L2 cosine-similarity lookup |
| `embedroute-server` (`crates/server`) | `axum` HTTP and `tonic` gRPC API server with `tracing` |
| `embedroute-benches` (`benches`) | `criterion` benchmarks comparing CPU golden ops against `wgpu` and router lookups |

## Running the server

Configure model weights, WordPiece vocabulary, and route manifest via environment variables:

```bash
export EMBEDROUTE_MODEL=/path/to/model.safetensors
export EMBEDROUTE_VOCAB=/path/to/vocab.txt
export EMBEDROUTE_ROUTES=examples/routes.json
export EMBEDROUTE_HTTP_ADDR=0.0.0.0:8080
export EMBEDROUTE_GRPC_ADDR=0.0.0.0:50051
cargo run -p embedroute-server --release
```

A starter manifest is included at [examples/routes.json](examples/routes.json). Set `EMBEDROUTE_BACKEND=cpu` to force the CPU golden reference backend instead of `wgpu`.

## Quick check

Requires Rust (`1.88+`) and a Vulkan, Metal, DX12, or software Vulkan (Mesa Lavapipe) adapter.

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

To validate WGSL shaders with `naga-cli`:

```bash
cargo install naga-cli --locked --version 31.0.1
```

## Documentation

- [Architecture overview](ARCHITECTURE.md)
- [Domain glossary](GLOSSARY.md)
- [Architecture decision records](docs/adr)
- [Tracer-bullet tickets](docs/tickets)
- [gRPC schema](proto/embedroute.proto)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.

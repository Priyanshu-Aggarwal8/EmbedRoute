# EmbedRoute

Hardware-agnostic GPU embedding and semantic routing server in Rust and WGSL (`wgpu` over Vulkan, Metal, and DX12).

## Goals

- Run Transformer embedding models (`bge-small-en-v1.5`, `all-MiniLM-L6-v2`, `nomic-embed-text-v1.5`, `roberta` / `xlm-roberta`) across AMD, Apple Silicon, NVIDIA, and CPU Vulkan adapters without CUDA lock-in.
- Keep every tensor operation explicit and readable: flat row-major `f32` storage (plus optional packed `f16` linear weights), CPU golden references, and differential tests enforcing `1e-4` parity against `wgpu` compute shaders.
- Serve batched OpenAI-compatible HTTP (`/v1/embeddings`, `/v1/route`, `/v1/routes/reload`, `/v1/models`, `/metrics`, `/healthz`, `/readyz`) via `axum` and gRPC (`embedroute.v1.EmbedRouteService`: `Embed`, `Route`, `RouteBatch`, plus `grpc.health.v1.Health/Check`) via `tonic` with an L1 exact cache, optional L1.5 semantic cache, L2 cosine-similarity route matrix, persistent binary route index (`routes.idx`), and an automatic micro-batcher.

## Workspace structure

| Crate | Purpose |
| --- | --- |
| `embedroute-core` (`crates/core`) | Contiguous `Tensor` types, WordPiece, BPE & Unigram (`vocab.txt` / `tokenizer.json`) tokenizers, HuggingFace `config.json` + `safetensors` (`F32`/`BF16`/`F16`) loaders (`BERT`, `RoBERTa`/`XLM-RoBERTa`, and fused `Wqkv` `NomicBert`), and CPU golden math ops |
| `embedroute-gpu` (`crates/gpu-kernels`) | `wgpu` device/queue management, 17 WGSL compute shaders, batched `GpuBertModel`, `GpuNomicModel` (`F32` / `F16Packed` / `F16Auto` / `I8Packed`), `GpuCosineScorer`, and `naga` validation |
| `embedroute-router` (`crates/router`) | Route manifest, L1 exact cache, optional L1.5 semantic query cache, and CPU/GPU L2 cosine + Top-K lookup |
| `embedroute-server` (`crates/server`) | `axum` HTTP, `tonic` gRPC, coalescing micro-batcher, Prometheus metrics, and `tracing` |
| `embedroute-benches` (`benches`) | `criterion` benchmarks comparing CPU golden ops against `wgpu` and router lookups |

## Running the server

Fetch a checkpoint (`bge-small`, `minilm`, `nomic`, or any HuggingFace repo id) with [examples/fetch_model.py](examples/fetch_model.py):

```bash
python examples/fetch_model.py bge-small
```

Configure model weights, WordPiece vocabulary, and route manifest via environment variables:

```bash
export EMBEDROUTE_MODEL=models/bge-small-en-v1.5/model.safetensors
export EMBEDROUTE_VOCAB=models/bge-small-en-v1.5/vocab.txt  # optional if tokenizer.json/vocab.txt is beside model
export EMBEDROUTE_ROUTES=examples/routes.json
export EMBEDROUTE_CONFIG=/path/to/config.json   # optional, auto-detects sibling config.json
export EMBEDROUTE_PRECISION=f16                # f32 (default), f16, f16_hw (SHADER_F16 auto), or i8 (4x VRAM compression)
export EMBEDROUTE_POOLING=cls                  # cls or mean (overrides config default)
export EMBEDROUTE_MAX_SEQ_LEN=128              # default: 128
export EMBEDROUTE_BATCH_MAX_SIZE=32            # coalescing micro-batch limit (<= 1 disables)
export EMBEDROUTE_BATCH_WINDOW_MS=2            # micro-batch coalescing window in ms
export EMBEDROUTE_QUERY_PREFIX=""              # optional prefix for route queries (e.g. "search_query: ")
export EMBEDROUTE_DOC_PREFIX=""                # optional prefix for route utterances (e.g. "search_document: ")
export EMBEDROUTE_EXACT_CACHE_CAP=1024         # optional L1 exact cache capacity override
export EMBEDROUTE_SEMANTIC_CACHE_CAP=0         # optional L1.5 semantic cache capacity override
export EMBEDROUTE_SEMANTIC_CACHE_THRESHOLD=0.96
export EMBEDROUTE_ROUTE_INDEX=""               # optional binary route index cache path (e.g. routes.idx)
export EMBEDROUTE_MAX_INFLIGHT=64              # optional bounded concurrent requests (429 when full)
export EMBEDROUTE_REQUEST_TIMEOUT_MS=30000     # optional per-request timeout in ms (504 on expiry)
export EMBEDROUTE_API_KEY=""                   # optional Bearer token protecting /v1/* and gRPC RPCs
export EMBEDROUTE_HTTP_ADDR=0.0.0.0:8080
export EMBEDROUTE_GRPC_ADDR=0.0.0.0:50051
cargo run -p embedroute-server --release -- serve
```

Built-in CLI subcommands (`serve` default, `verify`, `eval-routes`, `bench [iters]`):

```bash
embedroute-server verify                       # compare CPU golden reference vs active GPU backend
embedroute-server eval-routes                  # evaluate routes.json utterances against loaded model
embedroute-server bench 50                     # measure p50/p95 single-request latency & throughput
```

A starter manifest is included at [examples/routes.json](examples/routes.json). Set `EMBEDROUTE_BACKEND=cpu` to force the CPU golden reference backend instead of `wgpu`, or `EMBEDROUTE_ARCH=nomic` / `roberta` when loading checkpoints without `config.json`. HTTP `POST /v1/embeddings` supports OpenAI-compatible Matryoshka `dimensions` and `encoding_format` (`float` or `base64`), and every HTTP response carries an `x-request-id` correlation header.

### Docker

Build and run with software Vulkan (`mesa-vulkan-drivers`) fallback or pass host `/dev/dri` / Vulkan ICD mounts:

```bash
docker build -t embedroute:latest .
docker run --rm -p 8080:8080 -p 50051:50051 \
  -v $(pwd)/models:/app/models:ro \
  -e EMBEDROUTE_MODEL=/app/models/bge-small-en-v1.5/model.safetensors \
  -e EMBEDROUTE_VOCAB=/app/models/bge-small-en-v1.5/vocab.txt \
  embedroute:latest
```

## Benchmarks

Measured via `cargo bench -p embedroute-benches --bench kernels` on an `NVIDIA GeForce MX450` (Vulkan backend, 6-layer `384`-dim encoder at sequence length `64`):

| Workload | CPU golden | `wgpu` GPU | Speedup |
| --- | --- | --- | --- |
| Single sequence (`seq64`, `F32`) | `89.52 ms` | `8.46 ms` | `10.6x` |
| Single sequence (`seq64`, `F16Packed`) | `89.52 ms` | `8.65 ms` | `10.3x` |
| Single sequence (`seq64`, `F16Auto`) | `89.52 ms` | `8.71 ms` | `10.3x` |
| Batched (`batch=8`, `seq64`, `F16Packed`) | `714.10 ms` | `33.55 ms` (`4.19 ms/item`) | `21.3x` |
| `768`-dim `6L` encoder (`seq64`, `F32`) | `556.57 ms` | `18.38 ms` | `30.3x` |
| `768`-dim `6L` encoder (`seq64`, `F16Packed`) | `556.57 ms` | `18.20 ms` | `30.6x` |
| `768`-dim `6L` encoder (`seq64`, `F16Auto`) | `556.57 ms` | `17.96 ms` | `31.0x` |
| `768`-dim `6L` encoder (`seq64`, `I8Packed`) | `556.57 ms` | `17.53 ms` | `31.8x` |
| Shared-KV FlashAttention (`seq512`, `768`-dim) | `159.12 ms` | `36.86 ms` | `4.32x` |
| Router L1 exact cache hit | `200.58 ns` | n/a | n/a |
| Router L2 cosine lookup (`64` routes) | `17.88 µs` | n/a | n/a |
| Utterance matrix cosine (`4096` x `384`) | `1.16 ms` | `1.02 ms` | `1.14x` |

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
- [Changelog](CHANGELOG.md)
- [Security policy](SECURITY.md)
- [Roadmap](ROADMAP.md)
- [Domain glossary](GLOSSARY.md)
- [Architecture decision records](docs/adr)
- [Tracer-bullet tickets](docs/tickets)
- [gRPC schema](proto/embedroute.proto)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.

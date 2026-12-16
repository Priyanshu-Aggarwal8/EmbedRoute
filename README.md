<div align="center">

# EmbedRoute

**Hardware-Agnostic GPU Embedding Inference & Semantic Routing Server in Pure Rust + WGSL**

Run **BERT**, **RoBERTa / XLM-RoBERTa**, **Nomic**, **ModernBERT**, **ViT / CLIP / SigLIP vision encoders**, and causal decoder models across **NVIDIA**, **AMD**, **Apple Silicon**, **Intel**, **DX12**, and **CPU Vulkan** without CUDA lock-in, Python runtimes, or C++ tokenizer bindings.

[![CI](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/actions/workflows/ci.yml/badge.svg)](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Priyanshu-Aggarwal8/EmbedRoute?color=blue)](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/releases/tag/v5.0.0)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](https://www.rust-lang.org)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green.svg)](LICENSE-MIT)
[![Zero CUDA](https://img.shields.io/badge/GPU-Vulkan%20%7C%20Metal%20%7C%20DX12-6f42c1.svg)](ARCHITECTURE.md)

[Quickstart](#5-minute-quickstart) · [OpenAI Drop-In](#openai-compatible-api-drop-in) · [Architecture](#architecture) · [Benchmarks](#verified-benchmarks) · [CLI Diagnostics](#built-in-cli-diagnostics) · [AI Agents (`llms.txt`)](llms.txt)

</div>

---

## Why EmbedRoute? (The Problem & Our Approach)

Deploying low-latency text embeddings and LLM semantic routing today usually forces teams into heavy Python/PyTorch containers tied to proprietary NVIDIA CUDA stacks, slow C++ FFI tokenizers, and separate vector lookup services for intent classification.

EmbedRoute collapses the entire pipeline—tokenization, quantized GPU Transformer inference, multi-tier caching, and cosine route scoring—into **one static Rust binary** backed by portable **`wgpu` compute shaders**:

| Capability | Typical Python + CUDA Stack | EmbedRoute (`v5.0.0`) |
| --- | --- | --- |
| **GPU portability** | CUDA-locked (`nvidia-smi` required) | Runs on **Vulkan, Metal, DX12**, or CPU Lavapipe (`EMBEDROUTE_ADAPTER` & multi-GPU `EMBEDROUTE_ADAPTERS`) |
| **Tokenizer & format runtime** | C++ `tokenizers` / `llama.cpp` FFI | Pure-Rust `WordPiece`, `BPE`, `Unigram` Viterbi + **`safetensors` & zero-C++ `GGUF` (`Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`/`F16`)** |
| **Weight & KV precision** | FP32 / vendor-specific INT8 | `F32`, `F16Packed` (`2x`), `SHADER_F16`, `I8` (`4x`), **`I4` (`8x` INT4)** + **`EMBEDROUTE_KV_CACHE=f16` (`2x` KV)** |
| **Attention & decode loop** | Static padded CUDA kernels | **`GQA`**, **Ragged `cu_seqlens`**, **Continuous Batched `PagedAttention`**, **Split-K FlashDecoding**, **Speculative Decode**, **`top_k`/rep-penalty/`stop`** |
| **Semantic routing & rerank** | Separate app code + vector store | Built-in **L1 -> L1.5 -> L2 / `IVF` (`6.82x`) / Hybrid BM25+Dense (`EMRTIDX3`)** + **ColBERT `MaxSim` & Cross-Encoder** |
| **OpenAI, Studio & streaming** | Separate UIs + serving runtimes | Unified **EmbedRoute Studio UI (`GET /`)**, **`/v1/embeddings`**, **`/v1/rerank`**, **`/v1/route`**, **`/v1/chat/completions`**, & gRPC `EmbedStream` |
| **Deployment footprint** | Multi-GB CUDA base images | Prebuilt single release binary + multi-arch GHCR Docker images |
| **Correctness guarantee** | Implicit framework kernels | All `32` WGSL shaders verified by `naga` (SPIR-V/MSL/HLSL) + CPU differential tests (`1e-4`) |

---

## Key Capabilities

- **Supported Model Families:** `BERT` (`bge-small-en-v1.5`, `all-MiniLM-L6-v2`), `NomicBert` (`nomic-embed-text-v1.5`), `RoBERTa` / `XLM-RoBERTa`, `ModernBERT`, **`ViT` / `CLIP` / `SigLIP` vision patch encoders**, Cross-Encoder rerankers (`bge-reranker-base` / `classifier.*`), ColBERT `MaxSim`, and causal `GQA` decoders (`qwen2`, `qwen3`, `llama`, `mistral`).
- **Zero-C++ HuggingFace & GGUF Loaders + Streaming Decode:** Reads `.safetensors` (`F32`, `BF16`, `F16`) and pure-Rust **GGUF v2/v3** (`F32`, `F16`, `Q8_0`, `Q4_0`, **`Q4_K`**, **`Q6_K`**), auto-detects `config.json` (including `num_key_value_heads`), and loads `vocab.txt` or HuggingFace `tokenizer.json` with single-text, pair (`encode_pair`), and `Tokenizer::decode` without native C++ bindings.
- **Built-In EmbedRoute Studio UI (`GET /`), OpenAI API & gRPC Dual Transport:**
  - Studio Dashboard (`GET /`): Visual model discovery (`/v1/studio/catalog`), live quantization loader, CPU-vs-GPU parity verifier (`/v1/studio/verify`), interactive 4-step workflow runner, pairwise cosine similarity heatmap, and live task stream (`/v1/studio/tasks`).
  - HTTP (`axum`): `POST /v1/embeddings` (Matryoshka `dimensions` + `float` / `base64`), `POST /v1/rerank` (`strategy: "auto" | "maxsim"` + `top_n` + `return_documents`), `POST /v1/chat/completions` (`PagedAttention` decode + `fork_prefix` KV sharing + `temperature`/`top_k`/`top_p`/`repetition_penalty`/`stop` + `stream: true` SSE & JSON), `POST /v1/route` (`top_k` + batching), `POST /v1/routes/reload`, `GET /v1/models`, `POST /v1/models/load`, `DELETE /v1/models/{id}`, `GET /metrics`, `GET /healthz`, `GET /readyz`.
  - HTTP/2 gRPC (`tonic`): Binary Protobuf (`prost`) & JSON dual-codec support on `/embedroute.v1.EmbedRouteService/Embed`, `/EmbedStream` (server-streaming), `/Route`, `/RouteBatch`, `/Rerank`, and `/grpc.health.v1.Health/Check`.
- **Enterprise Hardening & Observability (`v3.0.0`):** `x-request-id` correlation headers, constant-time `EMBEDROUTE_API_KEY` Bearer authentication, `EMBEDROUTE_MAX_INFLIGHT` (`429` / `RESOURCE_EXHAUSTED`), `EMBEDROUTE_REQUEST_TIMEOUT_MS` (`504` / `DEADLINE_EXHAUSTED`), multi-model `ModelRegistry` (`EMBEDROUTE_MODELS_CONFIG`), two-stage off-thread tokenization pipeline, persistent `EMRTIDX1` / clustered `IVF` `EMRTIDX2` route index snapshotting (`EMBEDROUTE_IVF_CLUSTERS`), LRU-bounded `ModelRegistry` (`EMBEDROUTE_MAX_LOADED_MODELS`), async OTLP/HTTP span export (`OTEL_EXPORTER_OTLP_ENDPOINT`), Unix `SIGTERM` / `Ctrl+C` graceful drain, and prebuilt cross-platform release binaries.

---

## Architecture

```text
HTTP /v1/* (Axum) or gRPC (Tonic / EmbedStream)
  ├──► Request ID + Bearer Auth + Semaphore/Timeout Guard (429 / 504) + Async OTLP Spans
  ├──► /v1/models/{load,id} ──► LRU ModelRegistry (Pin Adapter via EMBEDROUTE_ADAPTER)
  ├──► /v1/route ──► L1 Exact (~200 ns) ──► L1.5 Semantic ──► L2 Flat / IVF (EMRTIDX2)
  ├──► /v1/embeddings ──► TokenBatcher ──► Varlen wgpu Engine (F32|F16|I8|I4) ──► Matryoshka/Base64
  ├──► /v1/rerank ──► Raw-Logit Pooler (skip_l2_norm) ──► RerankHead Classifier
  └──► /v1/chat/completions ──► GpuCausalDecoder (GQA + reshape_and_cache + PagedAttention SSE)
```

### Workspace Crates

| Crate | Purpose |
| --- | --- |
| `embedroute-core` ([crates/core](crates/core)) | Contiguous `Tensor` storage, WordPiece/BPE/Unigram tokenizers (`encode`/`encode_pair`/`decode`), HF loaders (`GQA` + `lm_head`), F16/I8/group-wise I4 packers, `PagedBlockAllocator`, and CPU golden ops |
| `embedroute-gpu` ([crates/gpu-kernels](crates/gpu-kernels)) | `wgpu` context (`EMBEDROUTE_ADAPTER` pinning), `33` portable WGSL shaders (`GQA`, ragged `cu_seqlens` varlen FlashAttention, `reshape_and_cache.wgsl` + `attention_paged.wgsl`, Split-K FlashDecoding, native `matmul_bias_q4_k.wgsl`, `maxsim.wgsl`, `GpuVitModel`, `GpuCausalDecoder`, `SpeculativeDecoder`, `PipelineCausalDecoder`, `matmul_bias_i4.wgsl`, `I8Packed`, `F16Auto`, SwiGLU, cosine scoring), and `naga` validation |
| `embedroute-router` ([crates/router](crates/router)) | L1/L1.5 caches, L2 cosine + Top-K lookup, spherical K-Means `IVF` clustering, query/document prefixes, and `EMRTIDX1`/`EMRTIDX2` persistent binary route indexes |
| `embedroute-server` ([crates/server](crates/server)) | Dual Axum HTTP + Tonic gRPC server, `/v1/embeddings`, `/v1/rerank`, `/v1/chat/completions` (SSE), `/v1/models/load`, `EmbedStream`, pipelined token-budgeted `TokenBatcher`, LRU `ModelRegistry`, OTLP traces, Prometheus metrics, and CLI subcommands |
| `embedroute-benches` ([benches](benches)) | `criterion` benchmarks comparing CPU golden references vs `wgpu` and router lookups |

---

## 5-Minute Quickstart

### 1. Prebuilt Binary or Source Build

Download a prebuilt release binary for Linux (`x86_64`), macOS (`aarch64`), or Windows (`x86_64`) from [GitHub Releases](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/releases/tag/v5.0.0), or build from source with Rust `1.88+`:

```bash
# Download a HuggingFace model (presets: bge-small, minilm, nomic, bge-reranker, modernbert)
python examples/fetch_model.py bge-small

# Start dual HTTP (8080) + gRPC (50051) server with 8x compressed group-wise INT4 (or i8 / f16 / f32)
export EMBEDROUTE_MODEL=models/bge-small-en-v1.5/model.safetensors
export EMBEDROUTE_VOCAB=models/bge-small-en-v1.5/vocab.txt
export EMBEDROUTE_ROUTES=examples/routes.json
export EMBEDROUTE_PRECISION=i4
cargo run -p embedroute-server --release -- serve
```

Benchmark HTTP batch throughput across batch sizes `1`, `8`, and `32` against any running server:

```bash
python examples/bench_compare.py --url http://127.0.0.1:8080 --iters 30
```

### 2. Docker

```bash
docker build -t embedroute:latest .
docker run --rm -p 8080:8080 -p 50051:50051 \
  -v "$(pwd)/models:/app/models:ro" \
  -e EMBEDROUTE_MODEL=/app/models/bge-small-en-v1.5/model.safetensors \
  -e EMBEDROUTE_VOCAB=/app/models/bge-small-en-v1.5/vocab.txt \
  -e EMBEDROUTE_PRECISION=i8 \
  embedroute:latest
```

---

## OpenAI-Compatible API Drop-In

Point any standard OpenAI client directly at EmbedRoute for Matryoshka (`dimensions`) or compact IEEE-754 `base64` embeddings:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="optional-key")

resp = client.embeddings.create(
    model="bge-small-en-v1.5",
    input=["Compile WGSL compute shaders for Vulkan", "Reset user billing password"],
    dimensions=256,
    encoding_format="float",
)
print(len(resp.data[0].embedding))  # 256 (unit L2-normalized)
```

Or route incoming prompts deterministically against your semantic policy manifest (`examples/routes.json`):

```bash
curl -s http://localhost:8080/v1/route \
  -H "Content-Type: application/json" \
  -d '{"input":"Compile WGSL compute shaders for Vulkan","top_k":2}'
```

```json
{
  "matched": true,
  "route": "gpu_compute",
  "score": 0.9219,
  "cache_hit": false,
  "latency_ms": 18.25,
  "top_k": [
    { "route": "gpu_compute", "score": 0.9219 },
    { "route": "auth_security", "score": 0.5255 }
  ]
}
```

Stream completions from causal `GQA` checkpoints (`qwen2`/`llama`/`mistral`) with `PagedAttention` KV reuse, or score document relevance with `/v1/rerank`:

```bash
# Unnormalized Cross-Encoder / bi-encoder reranking
curl -s http://localhost:8080/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{"query":"What is PagedAttention?","documents":["Cake recipe","Non-contiguous KV cache paging"],"top_n":1}'

# Streaming OpenAI chat completions (SSE) backed by reshape_and_cache + attention_paged
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Explain Vulkan compute shaders."}],"max_tokens":64,"stream":true}'
```

---

## Built-In CLI Diagnostics

Validate hardware parity, route accuracy, and raw throughput straight from the binary:

```bash
embedroute-server verify           # Compare CPU golden vs active GPU backend (cosine_similarity & max_abs_diff)
embedroute-server eval-routes      # Score routes.json utterances against active model & threshold table
embedroute-server bench 50         # Measure warmed p50/p95 single-request latency and throughput
embedroute-server bench-matrix 10  # Full CPU + f32/f16/f16_hw/i8/i4 matrix across batch=1/8/32 + Markdown table
embedroute-server serve            # Run dual HTTP + gRPC server + Studio UI at http://127.0.0.1:8080/
```

<details>
<summary>All Environment Variables</summary>

| Variable | Default | Purpose |
| --- | --- | --- |
| `EMBEDROUTE_MODEL` | — | Path to `.safetensors` weights |
| `EMBEDROUTE_VOCAB` | Auto-detected beside model | Path to `tokenizer.json` or `vocab.txt` |
| `EMBEDROUTE_ROUTES` | — | Path to JSON route manifest (`examples/routes.json`) |
| `EMBEDROUTE_CONFIG` | Auto-detected sibling `config.json` | Explicit HuggingFace `config.json` override |
| `EMBEDROUTE_ARCH` | Auto from `config.json` | Manual override: `bert`, `roberta`, `nomic`, `modernbert`, or `qwen2`/`llama` |
| `EMBEDROUTE_PRECISION` | `f32` | `f32`, `f16` (packed), `f16_hw` (`SHADER_F16` auto), `i8` (`4x` Q8), or `i4` (`8x` group-wise INT4) |
| `EMBEDROUTE_ADAPTER` | Auto-selected | Pin GPU adapter by numeric index or case-insensitive substring (e.g. `vulkan`, `nvidia`, `radeon`) |
| `EMBEDROUTE_POOLING` | Architecture default | Override pooling strategy: `cls`, `mean`, or `last_token` |
| `EMBEDROUTE_BACKEND` | GPU (`wgpu`) | Set `cpu` to force CPU golden fallback |
| `EMBEDROUTE_MAX_SEQ_LEN` | `128` | Maximum tokenized sequence length |
| `EMBEDROUTE_BATCH_MAX_SIZE` | `32` | Micro-batch coalescing item limit (`<= 1` disables) |
| `EMBEDROUTE_BATCH_MAX_TOKENS` | `4096` | Token-budgeted continuous batching limit per GPU step |
| `EMBEDROUTE_BATCH_WINDOW_MS` | `2` | Micro-batch collection window in milliseconds |
| `EMBEDROUTE_QUERY_PREFIX` | — | Optional prefix applied to route query embeddings (`"search_query: "`) |
| `EMBEDROUTE_DOC_PREFIX` | — | Optional prefix applied to indexed route utterances (`"search_document: "`) |
| `EMBEDROUTE_EXACT_CACHE_CAP` | `1024` | Override L1 exact cache entry capacity |
| `EMBEDROUTE_SEMANTIC_CACHE_CAP` | `0` | Override L1.5 semantic vector cache capacity |
| `EMBEDROUTE_SEMANTIC_CACHE_THRESHOLD` | `0.96` | Cosine similarity cutoff for L1.5 semantic cache hits |
| `EMBEDROUTE_ROUTE_INDEX` | — | Persistent `EMRTIDX1`/`EMRTIDX2` binary route index path (`routes.idx`) |
| `EMBEDROUTE_IVF_CLUSTERS` | `0` (flat scan) | Coarse K-Means IVF cluster count (`> 0` builds `EMRTIDX2`) |
| `EMBEDROUTE_IVF_NPROBE` | `1` | Number of nearest IVF centroids probed per query |
| `EMBEDROUTE_MODELS_CONFIG` | — | Path to JSON array registering additional hot models in `ModelRegistry` |
| `EMBEDROUTE_MAX_LOADED_MODELS` | Unbounded | LRU capacity limit for dynamically registered non-default models |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Disabled | OTLP/HTTP trace collector endpoint (exports `tracing` spans asynchronously) |
| `EMBEDROUTE_MAX_INFLIGHT` | Unbounded | Max concurrent requests before `429` / `RESOURCE_EXHAUSTED` |
| `EMBEDROUTE_RATE_LIMIT_RPS` | Unbounded | Token-bucket request limit per second (`429` + `retry-after: 1`) |
| `EMBEDROUTE_CORS_ORIGINS` | Disabled | Allowed `Access-Control-Allow-Origin` header + `OPTIONS` preflight handling |
| `EMBEDROUTE_REQUEST_TIMEOUT_MS` | Unbounded | Per-request timeout before `504` / `DEADLINE_EXCEEDED` |
| `EMBEDROUTE_API_KEY` | Open | Optional Bearer secret guarding `/v1/*` and gRPC RPCs |
| `EMBEDROUTE_HTTP_ADDR` | `0.0.0.0:8080` | Axum HTTP listen address |
| `EMBEDROUTE_GRPC_ADDR` | `0.0.0.0:50051` | Tonic gRPC listen address |
| `EMBEDROUTE_MODEL_NAME` | `bge-small-en-v1.5` | Reported model ID in `/v1/models` and responses |

</details>

---

## Verified Benchmarks

Measured end-to-end via `embedroute-server bench-matrix 10` on real **`BAAI/bge-small-en-v1.5`** (`384`-dim) and **`NVIDIA GeForce MX450` (Vulkan)**:

| Precision | Batch | p50 (ms) | p95 (ms) | Throughput (vec/s) | vs CPU | Cos |
| --- | --- | --- | --- | --- | --- | --- |
| `cpu_f32` | `32` | `1841.52` | `1861.54` | `17.4` | `1.00x` | `1.00000` |
| `f32` | `32` | `96.13` | `96.38` | `333.5` | `19.16x` | `1.00000` |
| `f16_packed` | `32` | `95.23` | `96.68` | `335.6` | `19.34x` | `1.00000` |
| **`f16_hw`** | **`32`** | **`81.86`** | **`82.65`** | **`390.5`** | **`22.50x`** | **`1.00000`** |
| `i8_packed` (`4x`) | `32` | `93.80` | `94.41` | `341.6` | `19.63x` | `0.99985` |
| `i4_packed` (`8x`) | `32` | `97.67` | `98.33` | `328.0` | `18.86x` | `0.98096` |

Kernel-level microbenchmarks measured via `cargo bench -p embedroute-benches --bench kernels` on the same **`NVIDIA GeForce MX450` (Vulkan)**:

| Workload | CPU golden | `wgpu` GPU | Speedup |
| --- | --- | --- | --- |
| `384`-dim `6L` (`seq64`, `F32`) | `89.52 ms` | `8.46 ms` | `10.6x` |
| `384`-dim `6L` (`seq64`, `F16Packed`) | `89.52 ms` | `8.65 ms` | `10.3x` |
| `384`-dim `6L` (`seq64`, `F16Auto`) | `89.52 ms` | `8.71 ms` | `10.3x` |
| `384`-dim `6L` batched (`batch=8`, `seq64`, `F16Packed`) | `714.10 ms` | `33.55 ms` (`4.19 ms/item`) | `21.3x` |
| `768`-dim `6L` (`seq64`, `F32`) | `556.57 ms` | `18.38 ms` | `30.3x` |
| `768`-dim `6L` (`seq64`, `F16Packed`) | `556.57 ms` | `18.20 ms` | `30.6x` |
| `768`-dim `6L` (`seq64`, `F16Auto`) | `556.57 ms` | `17.96 ms` | `31.0x` |
| **`768`-dim `6L` (`seq64`, `I8Packed` `4x` compressed)** | `556.57 ms` | **`17.53 ms`** | **`31.8x`** |
| **`384`-dim `6L` real `bge-small-en-v1.5` (`i4_packed` `8x` compressed)** | `cos = 0.9826` vs CPU | **`17.95 ms` (`p50`) / `65.6 vec/s`** | `100%` route accuracy |
| Shared-KV FlashAttention (`seq512`, `768`-dim) | `159.12 ms` | `36.86 ms` | `4.32x` |
| Utterance matrix cosine (`4096` x `384`) | `1.16 ms` | `1.02 ms` | `1.14x` |
| Router L1 exact cache hit | `200.58 ns` | n/a | n/a |
| Router L2 cosine lookup (`64` routes) | `17.88 µs` | n/a | n/a |
| Router coarse-to-fine `IVF` (`4,096` utterances, `k=64`, `nprobe=4`) | `169.04 µs` (vs `1.15 ms` flat) | n/a | `6.82x` |

---

## Verification Gates

Run all three verification gates locally (identical to CI on Linux Mesa Lavapipe Vulkan and macOS Metal):

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Validate all `33` `.wgsl` shaders to SPIR-V, MSL, and HLSL:

```bash
cargo install naga-cli --locked --version 31.0.1
for s in crates/gpu-kernels/src/shaders/*.wgsl; do naga "$s"; done
```

---

## Documentation & Governance

- [Architecture overview](ARCHITECTURE.md)
- [Domain glossary](GLOSSARY.md)
- [AI agent index (`llms.txt`)](llms.txt)
- [Roadmap](ROADMAP.md)
- [Changelog](CHANGELOG.md)
- [Security policy](SECURITY.md)
- [Contributing guide](CONTRIBUTING.md)
- [Architecture decision records](docs/adr) · [Tickets](docs/tickets) · [gRPC schema](proto/embedroute.proto)

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.

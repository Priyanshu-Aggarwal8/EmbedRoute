<div align="center">

# EmbedRoute

**Single-binary Rust + WGSL embedding and semantic routing server for any GPU (zero CUDA).**

Run `BERT`, `RoBERTa`, `Nomic`, and `ModernBERT` embeddings, semantic routing, and reranking across **Vulkan**, **Metal**, **DX12**, and **CPU Lavapipe** without Python, PyTorch, CUDA, or C++ tokenizer bindings.

[![CI](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/actions/workflows/ci.yml/badge.svg)](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Priyanshu-Aggarwal8/EmbedRoute?color=blue)](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/releases/latest)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Priyanshu-Aggarwal8/EmbedRoute/blob/main/examples/benchmarks/colab_t4_vs_backends.ipynb)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](https://www.rust-lang.org)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green.svg)](LICENSE-MIT)

[Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [API](#openai-compatible-api) · [Architecture](ARCHITECTURE.md) · [Colab T4 Benchmark](examples/benchmarks/colab_t4_vs_backends.ipynb)

</div>

---

> **Project status:** `main` is at `7.2.0` (latest tagged release: `v7.2.0`). `v7.2.0` adds FlashAttention-2 `d32`/`d64` WGSL kernels (`2.18×` long-prompt E2E on MX450 Vulkan, `+44.1%` long-prompt `f16_hw` and `2.97×`/`2.21×` `q4_k` on Tesla T4), unblocks `Qwen2.5-0.5B-Instruct` on 2 GB GPUs, and stabilizes the core embedding & semantic routing stack.

### Head-to-Head on Google Colab Tesla T4 (`BAAI/bge-small-en-v1.5` & `bge-base-en-v1.5`)

Same checkpoint, same HTTP workload (`batch_size=8`, `requests=120`, `concurrency=8`, `POST /v1/embeddings`), run sequentially on a T4 (`15,360 MiB`, driver `580.82.07`). [Reproduce in Colab](examples/benchmarks/colab_t4_vs_backends.ipynb)

| Model / Regime | Backend | Cold start | Throughput | p50 | p99 |
| --- | --- | ---: | ---: | ---: | ---: |
| `bge-small` (384d, short) | **EmbedRoute (`f16_hw`, Vulkan, zero CUDA)** | **`1.05 s`** | **`1,199.2 vec/s`** (`149.9 req/s`) | **`46.66 ms`** | **`87.19 ms`** |
| `bge-small` (384d, short) | vLLM (`--runner pooling`, CUDA `fp16`) | `89.62 s` | `861.6 vec/s` (`107.7 req/s`) | `71.63 ms` | `105.45 ms` |
| `bge-small` (384d, short) | Infinity (`v2 --url-prefix /v1`, CUDA) | `15.22 s` cached (`34.05 s` cold) | `461.9 vec/s` (`57.7 req/s`) | `128.14 ms` | `193.55 ms` |
| `bge-base` (768d, short, `seq=512`) | **EmbedRoute (`f16_hw` FA2, Vulkan)** | **`3.10 s`** | `432.8 vec/s` (`54.1 req/s`) | `142.40 ms` | `180.23 ms` |
| `bge-base` (768d, short, `seq=512`) | **EmbedRoute (`q4_k` `BM=4`, Vulkan)** | **`3.59 s`** | `216.7 vec/s` (`27.1 req/s`) | `292.28 ms` | `321.88 ms` |
| `bge-base` (768d, short, `seq=512`) | Infinity (`v2 --url-prefix /v1`, CUDA) | `39.64 s` | `419.8 vec/s` (`52.5 req/s`) | `136.42 ms` | `200.72 ms` |
| `bge-base` (768d, short, `seq=512`) | vLLM (`--runner pooling`, CUDA `fp16`) | `92.08 s` | **`569.1 vec/s`** (`71.1 req/s`) | **`109.77 ms`** | **`157.40 ms`** |
| `bge-base` (768d, ~256–320 tok) | **EmbedRoute (`f16_hw` FA2, Vulkan)** | **`3.10 s`** | `20.9 vec/s` (`2.6 req/s`) | `3,057.17 ms` | `3,148.85 ms` |
| `bge-base` (768d, ~256–320 tok) | **EmbedRoute (`q4_k` `BM=4`, Vulkan)** | **`3.59 s`** | `7.5 vec/s` (`0.9 req/s`) | `8,580.97 ms` | `8,749.14 ms` |
| `bge-base` (768d, ~256–320 tok) | Infinity (`v2 --url-prefix /v1`, CUDA) | `39.64 s` | **`39.9 vec/s`** (`5.0 req/s`) | **`1,603.04 ms`** | **`1,648.26 ms`** |
| `bge-base` (768d, ~256–320 tok) | vLLM (`--runner pooling`, CUDA `fp16`) | `92.08 s` | `26.7 vec/s` (`3.3 req/s`) | `2,459.22 ms` | `2,513.82 ms` |

*On `bge-small`, EmbedRoute delivers `+39.2%` throughput, `34.9%` lower p50, and `85×` faster cold start than vLLM (CUDA). On `bge-base` short prompts, `f16_hw` (`FA2 d64`) edges out Infinity with `12.8×–29.7×` faster cold start; on long prompts (~256–320 tok), `FA2 d64` lifted `f16_hw` by **`+44.1%`** (`14.5` → `20.9 vec/s`, narrowing the vLLM gap to `1.28×` and Infinity to `1.91×`), while `BM=4` tiling lifted `q4_k` by **`2.97×` short / `2.21×` long** (`73.0` → `216.7` / `3.4` → `7.5 vec/s`). Full tables & caveats (TEI pending Docker host) in [BENCHMARKS.md §4](BENCHMARKS.md#4-head-to-head-external-backend-comparison-google-colab-tesla-t4).*

## Why EmbedRoute?

Serving small embedding models and intent routing in production usually pulls in multi-GB CUDA containers, C++ tokenizer FFI, and a separate routing service. EmbedRoute puts tokenization, quantized `wgpu` inference, L1/L1.5 caching, and IVF/BM25 route lookup into **one static Rust binary**.

- **Any GPU, zero CUDA:** `wgpu` + `37` WGSL shaders validated by `naga` to SPIR-V, MSL, and HLSL (Vulkan, Metal, DX12, CPU Lavapipe).
- **Zero C++ dependencies:** Pure-Rust `WordPiece`, `BPE`, and `Unigram` tokenizers plus SafeTensors and GGUF (`F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`) loaders.
- **Compact quantization:** `f32`, `f16` (packed), `f16_hw` (`SHADER_F16`), `i8` (`4x`), `i4` (`8x`), and native `q4_k`.
- **Built-in durable semantic router:** L1 exact cache (`~6 µs`), L1.5 semantic cache, L2 flat cosine, spherical K-Means `IVF` (`EMRTIDX2`), hybrid BM25+dense (`EMRTIDX3`), and a CRC32-framed WAL with generation fencing.
- **Drop-in HTTP + gRPC:** OpenAI-compatible `/v1/embeddings`, `/v1/route`, and `/v1/rerank` over `axum`, plus binary Protobuf/JSON `tonic` gRPC (`Embed`, `EmbedStream`, `Route`, `RouteBatch`, `Rerank`).

## Quickstart

Install from `crates.io` (or build from source with Rust `1.88+`), fetch a model, and start serving:

```bash
cargo install embedroute-server --locked
python examples/fetch_model.py bge-small

export EMBEDROUTE_MODEL=models/bge-small-en-v1.5/model.safetensors
export EMBEDROUTE_VOCAB=models/bge-small-en-v1.5/vocab.txt
export EMBEDROUTE_ROUTES=examples/routes.json
export EMBEDROUTE_PRECISION=i8
embedroute-server serve
```

Verify parity, route accuracy, and raw throughput straight from the binary:

```bash
embedroute-server verify
embedroute-server eval-routes
embedroute-server bench-matrix 10
```

Run the head-to-head benchmark script against any OpenAI-compatible `/v1/embeddings` server:

```bash
python examples/bench_vs_backends.py \
  --target embedroute=http://127.0.0.1:8080 \
  --batch-size 8 --requests 60 --concurrency 8
```

## Benchmarks

Full tables live in [BENCHMARKS.md](BENCHMARKS.md). Highlighted measured results on `BAAI/bge-small-en-v1.5`:

| Hardware | Backend / Precision | Batch | Throughput | Latency |
| --- | --- | ---: | ---: | --- |
| RTX 4050 Laptop (6 GB) | DX12 `f16_packed` | `32` | `2,066.3 vec/s` (`162.7x` vs CPU) | `15.98 ms` p50 |
| RTX 4050 Laptop (6 GB) | Vulkan `i8_packed` (`4x`) | `32` | `1,779.4 vec/s` (`147.8x` vs CPU) | `18.07 ms` p50 |
| GeForce MX450 (Vulkan) | `soak_test.py` (`f16_packed`, 4 workers, `--mutate`) | `1` | `~867 req/s` (`8,668` OK, `0` err) | `2.65 ms` p50 / `28.14 ms` p99 |
| GeForce MX450 (Vulkan) | Full BEIR `SciFact` (`5,183 × 300`, `i4_packed`, `55.59 MB`) | `1` | `52.6 q/s` (dense) / `42.8 q/s` (hybrid) | `NDCG@10 0.675` (dense) / `0.735` (hybrid) |
| GeForce MX450 (Vulkan) | Full BEIR `NFCorpus` (`3,633 × 323`, `i4_packed` / `q4_k`) | `1` | `32.4 q/s` / `52.1 q/s` (dense) | `NDCG@10 0.358` / `0.352` (hybrid) |
| GeForce MX450 (Vulkan) | `/v1/route` L1 cache hit | `1` | — | `0.0063 ms` (`6.3 µs`) |
| Google Colab T4 (Vulkan, zero CUDA) | `embedroute-f16_hw` (`1.05s` cold) | `8` | **`1,199.2 vec/s`** (`149.9 req/s`) | **`46.66 ms` p50 / `87.19 ms` p99** |
| Google Colab T4 (CUDA, baseline) | `vllm-embed` (`89.62s` cold) | `8` | `861.6 vec/s` (`107.7 req/s`) | `71.63 ms` p50 / `105.45 ms` p99 |
| Google Colab T4 (CUDA, baseline) | `infinity` (`15.22s` cached / `34.05s` cold) | `8` | `461.9 vec/s` (`57.7 req/s`) | `128.14 ms` p50 / `193.55 ms` p99 |
| AMD RDNA / Apple M1–M4 | RADV / DX12 / Metal | — | *pending capture* | [Issue #1](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/issues/1) · [Issue #2](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/issues/2) |

*Note: Portable WGSL trades peak vendor-kernel FLOPs (cuBLAS/CUDA, MLX) for single-binary portability across Vulkan, Metal, and DX12.*

## OpenAI-Compatible API

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="optional-key")
resp = client.embeddings.create(
    model="bge-small-en-v1.5",
    input=["Compile WGSL compute shaders for Vulkan", "Reset billing password"],
    dimensions=256,
)
print(len(resp.data[0].embedding))  # 256 (L2-normalized)
```

Semantic routing with L1/L1.5 cache (captured live against `bge-small-en-v1.5` on MX450 Vulkan):

```bash
curl -s http://127.0.0.1:8080/v1/route \
  -H "Content-Type: application/json" \
  -d '{"input":"Compile WGSL compute shaders for Vulkan","top_k":2}'
```

```json
{
  "matched": true,
  "route": "gpu_compute",
  "score": 0.94204557,
  "cache_hit": true,
  "latency_ms": 0.0063,
  "top_k": [
    { "route": "gpu_compute", "score": 0.94204557 },
    { "route": "auth_security", "score": 0.52981955 }
  ]
}
```

Reranking (`auto` Cross-Encoder / bi-encoder or `maxsim` ColBERT late interaction):

```bash
curl -s http://127.0.0.1:8080/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{"query":"What is PagedAttention?","documents":["Cake recipe","Non-contiguous KV cache paging"],"top_n":1}'
```

## Architecture

| Crate | Purpose |
| --- | --- |
| `embedroute-core` ([crates/core](crates/core)) | `Tensor` storage, `WordPiece`/`BPE`/`Unigram` tokenizers, SafeTensors/GGUF loaders, quant packers (`f16`/`i8`/`i4`/`q4_k`), and CPU golden ops |
| `embedroute-gpu` ([crates/gpu-kernels](crates/gpu-kernels)) | `wgpu` context (`EMBEDROUTE_ADAPTER`), `35` WGSL shaders validated with `naga` (SPIR-V/MSL/HLSL), encoder/decoder kernels, and `PipelineCache` |
| `embedroute-router` ([crates/router](crates/router)) | L1/L1.5 caches, flat/IVF/hybrid BM25+dense lookup, CRC32 WAL `RouteStore`, `StateSnapshotBackend`, and `bench-retrieval` (`Recall@K`, `NDCG@10`, `MRR`) |
| `embedroute-server` ([crates/server](crates/server)) | Dual Axum HTTP + Tonic gRPC server, `TokenBatcher`, LRU `ModelRegistry`, OTLP traces, Prometheus metrics, and CLI diagnostics |
| `embedroute-benches` ([benches](benches)) | `criterion` microbenchmarks comparing CPU golden vs `wgpu` |

<details>
<summary>Additional modules (optional — gateway, vision, causal decode, HA)</summary>

EmbedRoute also includes optional modules that build on the same binary without pulling in extra runtimes:

- **vLLM Upstream Gateway (`EMBEDROUTE_UPSTREAMS_CONFIG`):** Sits in front of vLLM/OpenAI chat backends with per-upstream circuit breakers, fallback chains, tenant-scoped exact/semantic response caching, and optional PII redaction (`EMBEDROUTE_REDACT_PII=true`). See [examples/vllm_gateway](examples/vllm_gateway/README.md).
- **Multi-Tenant Auth & HA:** Pure-Rust SHA-256 `TenantRegistry` (`EMBEDROUTE_TENANTS_CONFIG`), per-tenant L1/L1.5 cache isolation, Kubernetes Coordination `v1` lease election (`K8sLeaseElector`), `HttpSnapshotBackend` (S3/MinIO presigned URLs), Helm chart ([deploy/helm/embedroute](deploy/helm/embedroute/Chart.yaml)), and Grafana dashboard ([deploy/grafana/embedroute-dashboard.json](deploy/grafana/embedroute-dashboard.json)). See [docs/architecture/ha-v7.md](docs/architecture/ha-v7.md) and [docs/architecture/enterprise-security.md](docs/architecture/enterprise-security.md).
- **Causal Decode (`/v1/chat/completions`):** `GQA` + `PagedAttention` + Split-K FlashDecoding, chunked prefill (`EMBEDROUTE_PREFILL_CHUNK_TOKENS`), GPU Gumbel-Max (`sample_gumbel.wgsl`) and bitset-masked sampling (`sample_masked.wgsl`), per-slot fault isolation, and bounded KV preemption.
- **Vision Patch Encoders:** `ViT` / `CLIP` / `SigLIP` via `POST /v1/vision/load` and `POST /v1/embeddings/image`.
- **EmbedRoute Studio UI (`GET /`):** Local web dashboard for model discovery, quantization switching, CPU/GPU parity checks, retrieval benchmarks, and live task auditing.

</details>

<details>
<summary>Common environment variables</summary>

| Variable | Default | Purpose |
| --- | --- | --- |
| `EMBEDROUTE_MODEL` | — | Path to `.safetensors` or `.gguf` weights |
| `EMBEDROUTE_VOCAB` | Auto beside model | Path to `tokenizer.json` or `vocab.txt` |
| `EMBEDROUTE_ROUTES` | — | Path to JSON route manifest (`examples/routes.json`) |
| `EMBEDROUTE_ROUTE_STATE_PATH` | — | Durable CRC32 WAL route store path |
| `EMBEDROUTE_PRECISION` | `f32` | `f32`, `f16`, `f16_hw`, `i8`, `i4`, or `q4_k` |
| `EMBEDROUTE_ADAPTER` | Auto | Pin GPU by index or substring (`vulkan`, `nvidia`, `radeon`, `metal`) |
| `EMBEDROUTE_IVF_CLUSTERS` | `0` | Spherical K-Means IVF cluster count (`> 0` enables `EMRTIDX2`) |
| `EMBEDROUTE_HYBRID_ALPHA` | `0.0` | BM25 + dense fusion weight (`EMRTIDX3`) |
| `EMBEDROUTE_API_KEY` / `EMBEDROUTE_ADMIN_KEY` | Open | Bearer auth (optional separate control-plane admin key) |
| `EMBEDROUTE_HTTP_ADDR` | `0.0.0.0:8080` | HTTP listen address |
| `EMBEDROUTE_GRPC_ADDR` | `0.0.0.0:50051` | gRPC listen address |

See [docs/architecture/enterprise-security.md](docs/architecture/enterprise-security.md) and [docs/architecture/ha-v7.md](docs/architecture/ha-v7.md) for gateway, tenant, and HA variables.

</details>

## Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Validate all `35` WGSL shaders to SPIR-V, MSL, and HLSL:

```bash
cargo install naga-cli --locked --version 31.0.1
for s in crates/gpu-kernels/src/shaders/*.wgsl; do naga "$s"; done
```

## Contributing

Open hardware and benchmark requests:
- [Issue #1](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/issues/1): AMD RDNA capture (Linux RADV / Windows DX12)
- [Issue #2](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/issues/2): Apple Silicon M1–M4 capture (macOS Metal)
- [Issue #3](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/issues/3): `Qwen2.5-0.5B-Instruct` golden test & chunked prefill ITL
- [Issue #4](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/issues/4): Head-to-head comparison vs TEI, Infinity, and vLLM ([Colab T4 notebook](examples/benchmarks/colab_t4_vs_backends.ipynb))
- [Issue #5](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/issues/5): Optional PostgreSQL / etcd / S3 `StateSnapshotBackend` adapters

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).

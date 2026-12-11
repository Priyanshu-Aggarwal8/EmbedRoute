# EmbedRoute Roadmap to `1.0.0`

## Completed Milestones
- **`v0.1.0`:** Pure-Rust `wgpu` BERT encoder, CPU golden references, `naga` cross-backend CI (Vulkan/Metal/HLSL), semantic router, dual Axum HTTP + Tonic gRPC server, `F16Packed` weights, `Nomic` RoPE + SwiGLU, dynamic micro-batcher, Docker image.
- **`v0.2.0`:** Zero-C++ HuggingFace `tokenizer.json` (`WordPiece` + byte-level `BPE`), GPU `cosine_scores` utterance matrix scorer, `top_k` routing candidates, `SHADER_F16` hardware FP16 tile fast path.
- **`v0.3.0`:** SentencePiece `Unigram` Viterbi tokenizer, `Dtype::F16` safetensors decoding, real `nomic-embed-text-v1.5` E2E verification (`Wqkv` + SwiGLU alignment), gRPC `RouteBatch` + `top_k` parity, zero-downtime `HotRouter` reload (`POST /v1/routes/reload`), 768-dim GPU benchmarks (`31.0x` speedup).

---

## `v0.4.0` — Kernel Tiling, Multilingual Encoders & MRL API
1. **Ticket #21 — Shared-Memory KV-Tiled FlashAttention:** Cooperative `var<workgroup>` KV staging in `attention.wgsl`, vectorized loads, `seq256`/`seq512` differential tests, and long-context Criterion benchmarks.
2. **Ticket #22 — `RoBERTa` / `XLM-RoBERTa` Architecture:** Position-ID `padding_idx + 1` offsetting, `roberta.` tensor prefix loading, optional `token_type_embeddings`, CPU + GPU differential verification.
3. **Ticket #23 — Matryoshka (`dimensions`), Instruction Prefixes & Router Telemetry:** OpenAI-compatible `dimensions` truncation + L2 re-normalization on HTTP/gRPC, `EMBEDROUTE_QUERY_PREFIX`/`DOC_PREFIX`, cache capacity/threshold env knobs, and `RouterStats` Prometheus `/metrics`.
4. **Ticket #24 — `v0.4.0` Verification & Release:** Full 3-gate verification, long-context benchmarks, `v0.4.0` tag/release, and `v0.4.0-walkthrough.md`.

---

## `v0.5.0` — Quantized VRAM Compression, Persistent Route Index & Async Pipeline
1. **Q8_0 / Per-Channel Int8 Quantized Linear Shaders:** `4x` VRAM reduction over `f32` (`w_i8` packed in `u32` + `f32` per-output-channel scale) verified against CPU golden within tolerance, enabling large `1024`-dim encoders on `4 GB` GPUs.
2. **Binary Route Index Persistence & Adaptive Batching:** Save/load pre-embedded utterance matrices to skip startup re-embedding on large route tables (`10k+` utterances), plus adaptive micro-batch windowing and graceful server drain on SIGTERM/SIGINT.
3. **Multi-Batch / Long-Context Pipeline Profiling:** Dispatch & readback profiling, optional `encoder.write_timestamp` GPU pass timing, and `v0.5.0` release.

---

## `v1.0.0` — Production Contract, Safety Guarantees & Ecosystem
1. **Semver `1.0.0` Stable HTTP & gRPC Contracts:** Full OpenAI `/v1/embeddings` parity (`encoding_format: float | base64`, `dimensions`, token usage, structured error envelopes), `grpc.health.v1.Health` + request correlation IDs (`X-Request-ID`).
2. **Runtime Hardening & Resilience:** Configurable request timeouts, queue-full backpressure (`429` / `RESOURCE_EXHAUSTED`), readiness (`/readyz`) vs liveness (`/healthz`) probes, and bounded input guards.
3. **CLI Subcommands & Production Packaging:** `embedroute-cli` / subcommands (`bench`, `verify`, `eval-routes`), `CHANGELOG.md`, `SECURITY.md`, production compose/helm examples, cross-backend release matrix, and `v1.0.0` GA release + walkthrough.

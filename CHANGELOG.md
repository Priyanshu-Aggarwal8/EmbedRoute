# Changelog

All notable releases of **EmbedRoute** are documented here.

## [Unreleased]
- **Durable Generation-Fenced Routing (`RouteStore` + `POST /v1/routes/mutate`):** Added `write_atomic` (temp file + `sync_all` + rename) for `save_index` and route snapshots, typed `Generation(u64)`, `RouteMutation` (`Upsert`/`Delete`), `RouteRecord::Tombstone`, cache purging on rebuild, `MatrixScorerFactory` GPU cosine scorer attachment (`>= 64` utterances), `EMBEDROUTE_ROUTE_STATE_PATH` startup seeding/recovery, and generation-fenced `POST /v1/routes/reload` returning `embed_ms` separately from `accept_to_visible_ms`.
- **Retrieval Quality & Memory Benchmark Harness (`bench-retrieval` + `POST /v1/studio/bench-retrieval`):** Added `crates/router/src/eval.rs` (`Recall@1/5/10`, `NDCG@10`, `MRR`, latency, throughput, `index_bytes`, Linux `VmRSS`), `BertEmbedder::weight_bytes()` for `BertGpu`, and verified `bge-small-en-v1.5` Vulkan telemetry (`i4_packed` `55.59 MB` weights vs `126.46 MB` `f32`; `hybrid(a=0.35)` lifted `Recall@1` `0.500 -> 0.688` and `NDCG@10` `0.893 -> 0.966`).
- **Windows DX12 CI Job & FXC `X3663` Shader Fix:** Added `test-windows-dx12` (`windows-latest`, `WGPU_BACKEND=dx12`, `RUST_TEST_THREADS=1`) in `.github/workflows/ci.yml` and replaced `tid`-bounded loops with uniform iteration bounds in `attention.wgsl` and `attention_varlen.wgsl`, taking local DX12 differential tests from `22/41` passing to `41/41` passing.
- **NVIDIA GeForce RTX 4050 Laptop GPU (`6 GB`) & Intel(R) Graphics iGPU Telemetry ([BENCHMARKS.md](BENCHMARKS.md)):** Consolidated all hardware benchmarks into `BENCHMARKS.md` with equal bare-metal Vulkan & DX12 `bench-matrix 10`, `bench-retrieval`, `bench 50`, and `criterion` kernel suites on `BAAI/bge-small-en-v1.5` (RTX 4050: `1779.4 vec/s` / `147.78x` Vulkan `i8_packed`, `2066.3 vec/s` / `162.66x` DX12 `f16_packed`; Intel(R) Graphics iGPU: `127.5 vec/s` / `6.42x` Vulkan `f16_hw`, `170.8 vec/s` / `7.71x` DX12 `f16_packed`).

## [5.0.0] - 2026-12-16
- **Enterprise Major Release & Native GPU K-Quant `Q4_K` Matmul Kernel (`33` WGSL Shaders):** Added `matmul_bias_q4_k.wgsl` (`unpack2x16float` `[d, dmin]`, bit-packed 6-bit sub-block scale/min extraction directly on GPU without expanding weights to FP32), `matmul_bias_q4_k_cpu`, and `matmul_bias_q4_k_gpu` verified by `naga` (SPIR-V/MSL/HLSL) and differential tests (`<= 1e-4`).
- **Enterprise Gateway Controls (`TokenBucketLimiter`, CORS, Audit Headers, Metrics):** Added configurable token-bucket rate limiting (`EMBEDROUTE_RATE_LIMIT_RPS`, returning `429` + `retry-after: 1` + `TaskLog` audit events), `EMBEDROUTE_CORS_ORIGINS` preflight & headers, gateway audit response headers (`x-request-id`, `x-embedroute-version`, `x-embedroute-adapter`, `x-embedroute-precision`), and expanded `/metrics` gauges (`embedroute_models_loaded`, `embedroute_vision_models_loaded`, `embedroute_tasks_recorded`, `embedroute_rate_limit_enabled`).
- **Unified Multimodal, Benchmarked & Observable Serving Stack:** Combines Studio UI (`GET /`), `ViT`/`CLIP`/`SigLIP` vision encoders, pure-Rust `.safetensors` + `.gguf` (`Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`), Split-K FlashDecoding, FP16 PagedAttention + LRU PrefixCache, Speculative Decode, Multi-GPU layer sharding, Hybrid BM25+IVF routing, and OTLP/Prometheus observability in one static binary.

## [4.3.0] - 2026-12-16
- **Multimodal Vision Encoders (`ViT` / `CLIP` / `SigLIP`):** Added pure-Rust `VitConfig`, `VitWeights`, `extract_patches_im2col_cpu`, and HuggingFace SafeTensors loaders (`vision_model.*` & `vit.*` layouts, automatic 4D Conv2D patch projection flattening, optional `cls_token`, `pre_layrnorm`, and `visual_projection`) in `embedroute-core::vit`, plus `GpuVitModel` in `embedroute-gpu` reusing portable WGSL kernels across `F32`, `F16Packed`, and `I8Packed` within `1e-4` CPU parity.
- **Vision HTTP APIs & Studio Tab:** Added `VisionEmbedder`, `VisionRegistry`, `GET /v1/vision/models`, `POST /v1/vision/load`, and `POST /v1/embeddings/image` (`float` & IEEE-754 `base64`) plus an interactive **Vision (ViT / SigLIP)** Canvas preprocessor & live task stream tab inside EmbedRoute Studio (`GET /`).

## [4.2.0] - 2026-12-16
- **Cross-Hardware Benchmark Matrix (`embedroute-server bench-matrix` + `POST /v1/studio/bench`):** Added unified multi-precision (`f32`, `f16`, `f16_hw`, `i8`, `i4`) and multi-batch (`1`, `8`, `32`) benchmark execution (`run_benchmark_matrix` in `embedroute-server`), CPU reference parity/speedup comparison, Markdown telemetry table generation, and a live **Hardware Benchmarks** tab inside EmbedRoute Studio (`GET /`).
- **Real Checkpoint Telemetry (`bge-small-en-v1.5`, NVIDIA MX450 Vulkan):** Verified `390.5 vec/s` (`22.50x` vs CPU, `cos = 1.00000`) in `f16_hw` at `batch=32`, `341.6 vec/s` (`19.63x`, `cos = 0.99985`) in `4x` `i8_packed`, and `328.0 vec/s` (`18.86x`, `cos = 0.98096`) in `8x` `i4_packed`.

## [4.1.0] - 2026-12-16
- **EmbedRoute Studio UI & Live Task Execution Stream (`GET /`):** Added a self-contained pure-Rust control workbench served directly at `/` (`crates/server/src/ui.html`), backed by `/v1/studio/catalog` (canonical local `.safetensors`/`.gguf` discovery + `ModelRegistry::details()`), `/v1/studio/verify` (live CPU-vs-GPU differential parity verification), `/v1/studio/routes`, and `/v1/studio/tasks` (120-entry ring buffer recording real-time task execution across all HTTP endpoints) with a 1-click 4-stage pipeline runner, live quantization selector (`f32`/`f16`/`f16_hw`/`i8`/`i4`), pairwise cosine similarity matrix, and semantic router score bars.
- **GGUF K-Quant Super-Blocks (`Q4_K` & `Q6_K`):** Extended `embedroute-core::gguf` (`GgmlType::Q4K = 12`, `GgmlType::Q6K = 14`) with exact 256-element GGML super-block dequantization (`get_scale_min_k4` 6-bit packed scales/mins for `Q4_K`; interleaved `ql`/`qh`/`i8` scales for `Q6_K`), unlocking mainstream community `Q4_K_M` and `Q6_K` GGUF checkpoints cleanly without C++ FFI.
- **Production Causal Sampling (`top_k`, `repetition_penalty`, `stop` sequences):** Added `top_k`, `repetition_penalty` (CTRL multiplicative scaling over seen prompt/generated history), `seed`, and OpenAI string/array `stop` sequences across `SamplingParams`, `sample_next_token_with_history`, `GpuCausalDecoder`, `CausalScheduler`, and `POST /v1/chat/completions` (both JSON and bounded-lookback SSE streaming).

## [4.0.0] - 2026-12-12
- **Split-K FlashDecoding (`attention_paged_splitk.wgsl` + `attention_paged_splitk_reduce.wgsl`):** Added two-stage Split-K KV partitioning across GPU compute units (`attention_paged_splitk_gpu`) with log-sum-exp partial rescaling matching `paged_attention_gqa_cpu` within `1e-4`.
- **Pure-Rust GGUF Quantized Loader (`embedroute-core::gguf`):** Added zero-dependency GGUF v2/v3 parser supporting `F32`, `F16`, `Q8_0`, and `Q4_0` block-quantized tensors, GGUF metadata inference, and automatic detection in `load_model_weights_auto` alongside `.safetensors`.
- **ColBERT Late-Interaction `MaxSim` (`maxsim.wgsl`) & Hybrid BM25+Dense `EMRTIDX3` Routing:** Added `forward_hidden_batch` across `GpuBertModel`/`GpuNomicModel`/`GpuModernBertModel`, `maxsim_gpu`/`maxsim_cpu`, `POST /v1/rerank` `strategy: "maxsim"`, plus BM25 sparse fusion (`RouterConfig.hybrid_alpha`, `EMBEDROUTE_HYBRID_ALPHA`) with backwards-compatible `EMRTIDX3` index snapshotting.
- **Speculative Decoding & Multi-GPU Layer Pipeline Sharding:** Added `SpeculativeDecoder` (`verify_trailing_argmax_gpu` multi-token single-pass verification with `EMBEDROUTE_DRAFT_MODEL` server hook) and `PipelineCausalDecoder` (`crates/gpu-kernels/src/pipeline.rs`, `EMBEDROUTE_ADAPTERS` multi-adapter layer splitting), expanding the `naga`-validated WGSL shader suite to `32` kernels.

## [3.2.0] - 2026-12-12
- **Iteration-Level Continuous Decode Batching (`CausalScheduler` & `generate_batch`):** Upgraded `GpuCausalDecoder` (`prefill_for_scheduler`, `step_batch_for_scheduler`, `generate_batch`) and `CausalEngine::Gpu` (`crates/server/src/backend.rs`) with an iteration-level continuous batch scheduler that admits new `/v1/chat/completions` JSON and SSE streams between decode steps and executes active sequences concurrently inside single batched `attention_paged` + `lm_head` passes.
- **FP16 Packed KV-Cache Pages (`KvCachePrecision::F16` / `EMBEDROUTE_KV_CACHE=f16`):** Added `reshape_and_cache_f16.wgsl` (`pack2x16float`) and `attention_paged_f16.wgsl` (`unpack2x16float`) in core WGSL without requiring optional `SHADER_F16`, cutting KV-cache VRAM in half (`2x`) across Vulkan, Metal, and DX12.
- **Fused Residual-RMSNorm & GPU Greedy Argmax (`29` WGSL Shaders):** Added `residual_rms_norm_fused.wgsl` (eliminating `2 * num_layers + 1` dispatches per forward pass in `GpuModernBertModel` and `GpuCausalDecoder`) and `argmax_vocab.wgsl` (`argmax_vocab_gpu`), reducing greedy decode PCIe readback from `batch * vocab * 4` bytes to `batch * 4` bytes.
- **Structured JSON Constrained Decoding (`response_format`):** Added pure-Rust `JsonMaskState` (`crates/core/src/json_mask.rs`), O(V) `Tokenizer::vocab_pieces` + `eos_token_id`, and `response_format: { "type": "json_object" | "json_schema" | "text" }` on `POST /v1/chat/completions`.

## [3.1.0] - 2026-12-12
- **Multi-Entry LRU Prefix KV Cache & Context Cap (`GpuCausalDecoder`):** Added `PrefixCache` in `embedroute-core::paged_kv` retaining multiple block-aligned prompt prefixes (`DEFAULT_PREFIX_CACHE_ENTRIES = 16`), matching longest shared prefix across interleaved conversations (`fork_prefix`), and automatically evicting LRU entries when free KV pages run low; added `EMBEDROUTE_MAX_CONTEXT` (`DEFAULT_DECODER_MAX_CONTEXT = 2048`) + `GpuCausalDecoder::from_weights_with_context` and raised `GpuContext` device buffer limits to adapter maximums so large-vocab causal models (`Qwen2.5` / `Llama-3`) load cleanly without exceeding 128 MB default binding caps.
- **Qwen2 / Llama Causal E2E Verification & Model Presets:** Extended `examples/fetch_model.py` with `qwen2.5` (`Qwen/Qwen2.5-0.5B-Instruct`) and `smollm2` (`HuggingFaceTB/SmolLM2-135M-Instruct`) presets, and added `crates/server/tests/causal_e2e.rs` covering HF `qwen2` `config.json` GQA detection, tied word embeddings (`tie_word_embeddings`), `I4Packed` `/v1/chat/completions` JSON & SSE streaming, and an opt-in real checkpoint golden test.
- **`crates.io` Packaging & Multi-Arch GHCR CI:** Added `homepage`, `readme`, `keywords`, `categories`, and workspace crate dependency versions across all 4 publishable crates (`embedroute-core`, `embedroute-gpu`, `embedroute-router`, `embedroute-server`), OCI image labels in `Dockerfile`, and multi-arch (`linux/amd64`, `linux/arm64`) GHCR container builds on `v*` tags in `.github/workflows/release.yml`.

## [3.0.0] - 2026-12-12
- **Grouped-Query Attention (`GQA`) & INT4 Group-Wise Quantization (`I4Packed`):** Added asymmetric `num_kv_heads` (`num_key_value_heads`) support across `ModernBertConfig`, `ModernBertWeights`, CPU golden ops, `split_qkv_rope_varlen.wgsl`, `attention_varlen.wgsl`, `attention_hw_f16_varlen.wgsl`, `attention.wgsl`, and `attention_paged.wgsl`, plus `pack_i4_matrix_row_major` (`I4_GROUP_SIZE = 32`) & `matmul_bias_i4.wgsl` (`WeightPrecision::I4Packed`, `EMBEDROUTE_PRECISION=i4`) delivering `8x` linear weight compression vs `F32`.
- **Paged KV Write Kernel, Causal Decode Loop & OpenAI `/v1/chat/completions`:** Added `reshape_and_cache.wgsl` (`reshape_and_cache_gpu`), `Tokenizer::decode` across WordPiece/BPE/Unigram, optional `lm_head` / tied word embeddings, `GpuCausalDecoder` multi-step prefill + paged decode with `PagedBlockAllocator::fork_prefix` shared-prefix KV reuse and greedy/top-p/temperature sampling, and OpenAI-compatible `POST /v1/chat/completions` (both `stream: true` SSE and JSON).
- **Unnormalized Cross-Encoder `RerankHead` Fix & Real Reranker E2E:** Added `PoolParams.skip_l2_norm` in `pool_l2_varlen.wgsl` and unnormalized pooled batch paths across core/GPU/server so Cross-Encoder classifiers score raw `[CLS]` logits before sigmoid; extended `examples/fetch_model.py` (`bge-reranker`, `modernbert`) and added `crates/server/tests/rerank_e2e.rs`.
- **Dynamic Runtime Model Ops, gRPC `EmbedStream` & OTLP Tracing:** Added Bearer-protected `POST /v1/models/load`, `DELETE /v1/models/{id}`, `EMBEDROUTE_MAX_LOADED_MODELS` LRU eviction on `ModelRegistry`, server-streaming gRPC `EmbedStream`, and zero-dependency `OTEL_EXPORTER_OTLP_ENDPOINT` span export.
- **Shader Consolidation, Multi-GPU Selection & Cross-Platform Release CI:** Subtracted `7` orphaned pre-varlen WGSL shaders (streamlining the `naga`-validated shader suite to `25` active kernels), added `EMBEDROUTE_ADAPTER` GPU selection, added `examples/bench_compare.py`, and added `.github/workflows/release.yml` publishing Linux/macOS/Windows release archives + SHA-256 checksums on `v*` tags.

## [2.1.0] - 2026-12-12
- **Ragged `cu_seqlens` Sequence Unpadding (TEI / vLLM Prefill Standard):** Replaced rectangular sequence zero-padding with contiguous unpadded token packing (`pack_varlen_batch`) and `cu_seqlens` varlen WGSL kernels (`embed_lookup_varlen.wgsl`, `nomic_embed_lookup_varlen.wgsl`, `split_qkv_rope_varlen.wgsl`, `attention_varlen.wgsl`, `attention_hw_f16_varlen.wgsl`, `pool_l2_varlen.wgsl`) across BERT, Nomic, and ModernBERT (`18.96 ms` on skewed `1x128 + 7x8` `384d` `6L` batch).
- **Token-Budgeted Continuous Batching (`max_batch_tokens`):** Upgraded `TokenBatcher` to enforce a strict `EMBEDROUTE_BATCH_MAX_TOKENS` token budget (`4096` default) alongside `max_batch_items` with deferred job queuing.
- **vLLM-Style PagedAttention Block Pool & WGSL Kernel:** Added `PagedBlockAllocator` (`KV_PAGE_SIZE = 16`, shared-prefix Copy-on-Write refcounting) + `paged_attention_cpu` + `attention_paged.wgsl` (`attention_paged_gpu`), expanding the `naga`-validated shader suite to `30` WGSL kernels.

## [2.0.0] - 2026-12-12
- **Clustered IVF Route Indexing & `EMRTIDX2` Persistence:** Added deterministic two-level spherical K-Means (`IvfIndex`) coarse-to-fine pruning (`RouterConfig.ivf_clusters` / `ivf_nprobe`, `EMBEDROUTE_IVF_CLUSTERS` / `EMBEDROUTE_IVF_NPROBE`) plus `EMRTIDX2` binary snapshots capturing centroids and cluster buckets—cutting `4,096`-utterance `384`-dim lookup from `1.15 ms` to `169.04 µs` (`6.82x` speedup).
- **Multi-Model Hot `ModelRegistry`:** Added `ModelRegistry` (`EMBEDROUTE_MODELS_CONFIG` JSON manifests), multi-model `GET /v1/models` enumeration, and per-request `"model"` routing (`404` / `NOT_FOUND` on unknown IDs) across `/v1/embeddings`, `/v1/rerank`, and gRPC `Embed`/`Rerank`.
- **Two-Stage Off-Thread Pre-Tokenization Batcher:** Upgraded `TokenBatcher` with a dedicated background tokenization stage (`TokenBatcher::with_tokenizer`) overlapping CPU tokenization of batch `N+1` with GPU compute of batch `N`.

## [1.2.0] - 2026-12-12
- **ModernBERT & Causal Decoder Embeddings (`RMSNorm` + `LastToken` Pooling):** Added `rms_norm_cpu`, `rms_norm.wgsl`, `residual_rms_norm.wgsl`, `PoolingStrategy::LastToken` (`pool_l2.wgsl` mode `2`, `EMBEDROUTE_POOLING=last_token`), `AttentionParams.is_causal` lower-triangular masking (`attention.wgsl` & `attention_hw_f16.wgsl`), and `ModelConfig::ModernBert` (`modernbert`, `qwen2`, `qwen3`, `llama`, `mistral` HF auto-detection + full `F32`/`F16`/`I8` GPU backend).
- **Cross-Encoder Reranking (`/v1/rerank` + gRPC `Rerank`):** Added `Tokenizer::encode_pair` across WordPiece/BPE/Unigram tokenizers, `RerankHead` safetensors classifier auto-loading (`classifier.*` / `classifier.out_proj.*`) with bi-encoder cosine fallback, HTTP `POST /v1/rerank`, and gRPC `EmbedRouteService/Rerank` (`HybridCodec` Protobuf + JSON).

## [1.1.0] - 2026-12-12
- **Native Binary Protobuf gRPC Codec:** Added `prost` Protobuf wire messages matching `proto/embedroute.proto` and a streaming `HybridCodec` in `embedroute-server` supporting both binary `application/grpc+proto` clients and JSON `application/grpc` clients simultaneously across `Embed`, `Route`, `RouteBatch`, and `/grpc.health.v1.Health/Check`.
- **WGSL Kernel Fusion & FP16 Workgroup Attention:** Added `residual_layer_norm.wgsl` (fusing residual add + LayerNorm across BERT & Nomic transformer blocks), `split_qkv.wgsl` and `split_qkv_rope.wgsl` (fusing Nomic `Wqkv` split + RoPE), and `attention_hw_f16.wgsl` (`enable f16;` KV workgroup staging for `F16Auto`), expanding the shader suite to `21` `naga`-validated WGSL kernels.

## [1.0.0] - 2026-12-12
- **OpenAI `/v1/embeddings` Encoding Parity:** Added `encoding_format: "float" | "base64"` with pure-Rust IEEE-754 little-endian Base64 serialization alongside Matryoshka `dimensions`.
- **Production HTTP & gRPC Hardening:** Added `GET /readyz`, `/grpc.health.v1.Health/Check`, `x-request-id` assignment/echo middleware, optional `EMBEDROUTE_API_KEY` bearer authentication on `/v1/*` and gRPC `EmbedRouteService/*`, bounded concurrency (`EMBEDROUTE_MAX_INFLIGHT` -> `429` / `RESOURCE_EXHAUSTED`), and configurable inference timeouts (`EMBEDROUTE_REQUEST_TIMEOUT_MS` -> `504` / `DEADLINE_EXCEEDED`).
- **Built-In CLI Diagnostics:** Added `embedroute-server verify`, `eval-routes`, `bench [iters]`, and `serve` modes.
- **Documentation & Governance:** Added [CHANGELOG.md](CHANGELOG.md), [SECURITY.md](SECURITY.md), and `1.0.0` workspace semver.

## [0.5.0] - 2026-12-12
- Added symmetric per-column Int8 linear quantization (`WeightPrecision::I8Packed`, `matmul_bias_i8.wgsl`, `EMBEDROUTE_PRECISION=i8`) cutting linear VRAM `4x` vs `f32` (`17.53 ms` vs `556.57 ms` CPU, `31.8x` speedup).
- Added persistent binary route index (`EMRTIDX1` / `EMBEDROUTE_ROUTE_INDEX`) with FNV-1a manifest/prefix/model fingerprinting.
- Added graceful Unix `SIGTERM` + `ctrl_c` shutdown draining.

## [0.4.0] - 2026-12-12
- Upgraded `attention.wgsl` to cooperative shared-memory KV-tiled FlashAttention (`36.86 ms` vs `159.12 ms` CPU on `seq512`, `4.32x` speedup).
- Added `RoBERTa` and `XLM-RoBERTa` (`pad_token_id + 1` position offset, `roberta.` prefix loading, optional `token_type_embeddings`).
- Added OpenAI-compatible Matryoshka `dimensions`, `EMBEDROUTE_QUERY_PREFIX`/`DOC_PREFIX`, cache env overrides, and Prometheus hit-ratio/utterance gauges.

## [0.3.0] - 2026-12-11
- Added pure-Rust SentencePiece `Unigram` Viterbi tokenizer and IEEE-754 `Dtype::F16` safetensors decoding.
- Aligned `nomic-embed-text-v1.5` fused `attn.Wqkv.weight` + SwiGLU (`fc11`/`fc12`) E2E inference.
- Added gRPC `top_k` parity, `RouteBatch`, `HotRouter` zero-downtime `POST /v1/routes/reload`, and `768`-dim benchmarks (`31.0x` speedup).

## [0.2.0] - 2026-12-11
- Added pure-Rust HuggingFace `tokenizer.json` (`WordPiece` + byte-level `BPE`), GPU `cosine_scores` matrix lookup, `top_k` candidates, and `SHADER_F16` (`f16_hw`) fast path.

## [0.1.0] - 2026-12-11
- Initial release: `wgpu` BERT/Nomic compute pipelines, CPU golden reference, `naga` SPIR-V/MSL/HLSL CI validation, L1/L1.5/L2 semantic router, dual Axum/Tonic server, micro-batcher, and `F16Packed` weights.

# EmbedRoute Roadmap

## Completed Milestones
- **`v0.1.0`:** Pure-Rust `wgpu` BERT encoder, CPU golden references, `naga` cross-backend CI (Vulkan/Metal/HLSL), semantic router, dual Axum HTTP + Tonic gRPC server, `F16Packed` weights, `Nomic` RoPE + SwiGLU, dynamic micro-batcher, Docker image.
- **`v0.2.0`:** Zero-C++ HuggingFace `tokenizer.json` (`WordPiece` + byte-level `BPE`), GPU `cosine_scores` utterance matrix scorer, `top_k` routing candidates, `SHADER_F16` hardware FP16 tile fast path.
- **`v0.3.0`:** SentencePiece `Unigram` Viterbi tokenizer, `Dtype::F16` safetensors decoding, real `nomic-embed-text-v1.5` E2E verification (`Wqkv` + SwiGLU alignment), gRPC `RouteBatch` + `top_k` parity, zero-downtime `HotRouter` reload (`POST /v1/routes/reload`), 768-dim GPU benchmarks (`31.0x` speedup).
- **`v0.4.0`:** Cooperative shared-memory KV-tiled FlashAttention (`seq512` `4.32x`), `RoBERTa` / `XLM-RoBERTa` (`position_offset` + `roberta.` prefix loading), Matryoshka `dimensions`, query/document instruction prefixes, and Prometheus router telemetry.
- **`v0.5.0`:** Symmetric per-column Q8 quantization (`I8Packed`, `4x` weight VRAM compression, `17.53 ms` / `31.8x` on `768`-dim `6L`), `EMRTIDX1` persistent binary route index snapshotting, and Unix `SIGTERM` graceful drain.
- **`v1.0.0` (GA):** Stable semver `1.0.0` workspace contracts, OpenAI `encoding_format` (`float` | `base64`), `GET /readyz`, `/grpc.health.v1.Health/Check`, `x-request-id` correlation headers, optional `EMBEDROUTE_API_KEY` bearer authentication, bounded `429` / `504` backpressure & timeouts, built-in CLI diagnostics (`serve`, `verify`, `eval-routes`, `bench`), `CHANGELOG.md`, and `SECURITY.md`.
- **`v1.1.0`:** Native binary Protobuf gRPC (`prost` + dual Protobuf/JSON `HybridCodec`), fused `residual_layer_norm.wgsl`, fused `split_qkv_rope.wgsl` for Nomic `Wqkv`, and hardware `f16` KV-staged `attention_hw_f16.wgsl` (`21` WGSL shaders).

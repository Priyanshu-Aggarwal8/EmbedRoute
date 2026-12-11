# 14: Attention 4x dot-product unroll, Docker runtime, and HuggingFace fetcher

**What to build:** Unroll the inner QK dot-product loop in `attention.wgsl` 4-at-a-time for instruction-level parallelism, exercise `BertEmbedder::with_micro_batching` on GPU in `server_integration`, add a multi-stage Vulkan-ready `Dockerfile` + `.dockerignore` and dependency-free `examples/fetch_model.py`, and finalize `README.md` for `v0.1.0`.

**Blocked by:** 13: Coalescing micro-batcher, Prometheus `/metrics`, and OpenAI `/v1/models`

**Status:** done

- [x] `attention.wgsl` 4x unrolled QK dot-product passes `naga-cli` (`spv`, `metal`, `hlsl`) and `1e-4` differential tests
- [x] Server integration verifies GPU `TokenBatcher` execution path end-to-end
- [x] Multi-stage `Dockerfile`, `.dockerignore`, `examples/fetch_model.py`, and updated `README.md` present
- [x] All quality gates (`no-comments`, `cargo fmt`, `cargo clippy -- -D warnings`, `naga-cli`, `cargo test --workspace`, `bge_small_e2e`) pass

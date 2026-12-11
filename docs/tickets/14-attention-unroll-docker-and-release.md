# 14: GPU TokenBatcher integration, Docker runtime, and HuggingFace fetcher

**What to build:** Exercise `BertEmbedder::with_micro_batching` on GPU in `server_integration`, add a multi-stage Vulkan-ready `Dockerfile` + `.dockerignore` and dependency-free `examples/fetch_model.py`, and finalize `README.md`.

**Blocked by:** 13: Coalescing micro-batcher, Prometheus `/metrics`, and OpenAI `/v1/models`

**Status:** done

- [x] `attention.wgsl` preserves Mesa Lavapipe + NVIDIA + Metal portability and passes `naga-cli` (`spv`, `metal`, `hlsl`) and `1e-4` differential tests
- [x] Server integration verifies GPU `TokenBatcher` execution path end-to-end
- [x] Multi-stage `Dockerfile`, `.dockerignore`, `examples/fetch_model.py`, and updated `README.md` present
- [x] All quality gates (`no-comments`, `cargo fmt`, `cargo clippy -- -D warnings`, `naga-cli`, `cargo test --workspace`, `bge_small_e2e`) pass

# 16: GPU cosine utterance matrix scoring and Top-K route candidates

**What to build:** Add `cosine_scores.wgsl` and `GpuCosineScorer` (`crates/gpu-kernels/src/kernels/cosine.rs`) computing batched normalized dot products `[B, D] x [U, D]^T -> [B, U]` on GPU; add `MatrixScorer` trait, `RouteCandidate { route, score }`, `top_k` candidate outputs, and `route_batch_with_top_k` to `SemanticRouter`; expose `top_k` on HTTP `POST /v1/route` and wire GPU scoring when enabled/large route tables exist.

**Blocked by:** 15: HuggingFace `tokenizer.json` (WordPiece + BPE) and NomicEmbed E2E

**Status:** done

- [x] `cosine_scores.wgsl` compiles via `naga-cli` (`spv`, `metal`, `hlsl`) and matches CPU cosine scoring within `1e-4`
- [x] `SemanticRouter::route_batch_with_top_k` works cleanly with both CPU fallback and GPU `MatrixScorer`
- [x] HTTP `POST /v1/route` accepts optional `top_k` and returns sorted `top_k` candidates cleanly
- [x] `cargo fmt`, `cargo clippy -- -D warnings`, `naga-cli`, and `cargo test --workspace` pass

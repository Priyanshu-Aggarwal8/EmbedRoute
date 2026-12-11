# ADR-0001: Initial encoder architecture (Classic BERT / BGE-small-en-v1.5)

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

EmbedRoute needs a production-useful embedding encoder whose math is minimal, readable, and fast to verify across CPU golden reference code and WGSL compute shaders. Modern architectures such as Nomic-embed-v1.5 and ModernBERT introduce rotary positional embeddings (RoPE), gated MLPs (SwiGLU/GeGLU), and alternating local/global sliding-window masks, which expand the initial shader surface before the core GPU runtime and differential test harness are proven.

## Decision

Target classic BERT-family encoders (`BAAI/bge-small-en-v1.5` and `sentence-transformers/all-MiniLM-L6-v2`) for v1:
- Learned token, position, and token-type embeddings
- Standard `LayerNorm` with affine `gamma` and `beta`
- Multi-head self-attention with explicit `Q`, `K`, `V`, and output linear projections
- Standard `GELU` feed-forward MLP (`hidden_dim -> 4 * hidden_dim -> hidden_dim`)
- `[CLS]` or attention-masked mean pooling followed by L2 normalization

RoPE, SwiGLU, and sliding-window attention are deferred to Phase 2 once the v1 pipeline passes end-to-end differential tests.

## Consequences

- Five core WGSL kernels cover the entire forward pass: tiled matmul, LayerNorm, softmax, GELU, and fused/scaled attention.
- `bge-small-en-v1.5` has 384 hidden dimensions and 33M parameters (~133 MB in `f32`), fitting comfortably on integrated GPUs, Apple Silicon, and CI software Vulkan.

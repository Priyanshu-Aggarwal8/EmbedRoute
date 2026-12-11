# Architecture

EmbedRoute is a hardware-agnostic GPU embedding and semantic routing server written in Rust on top of `wgpu` (Vulkan, Metal, and DX12). Every tensor operation has an explicit memory layout, a CPU reference implementation, and a matching WGSL compute shader verified within `1e-4` `f32` tolerance.

## Design goals

1. Portable GPU compute without CUDA lock-in across AMD, Apple Silicon, NVIDIA, and software Vulkan (`llvmpipe` / Mesa Lavapipe) in CI.
2. Transparent tensor math inspired by `llm.c` and `nanoGPT`, with flat contiguous buffers and zero hidden runtime graph magic.
3. Deterministic verification via three gates: `cargo clippy --workspace --all-targets -- -D warnings`, `naga` validation to SPIR-V/MSL/HLSL, and CPU-vs-GPU differential tests.

## Workspace layout

```text
EmbedRoute/
  crates/
    core/          Tensor shapes, row-major indexing, tokenizer interface, CPU golden ops
    gpu-kernels/   wgpu Instance/Device/Queue, WGSL shaders, naga cross-backend validation
    router/        Route manifest, L1 exact cache, L2 cosine similarity matrix lookup
    server/        axum HTTP (/v1/embeddings, /v1/route, /healthz) + tonic gRPC + tracing
  benches/         criterion benchmarks comparing CPU golden ops against wgpu kernels
  docs/
    adr/           Architecture decision records
    tickets/       Dependency-ordered vertical tracer-bullet tickets
```

## Crate boundaries and data flow

1. **Request ingestion (`embedroute-server`):** Receives JSON (`axum`) or Protobuf (`tonic`) payloads. Normalizes input strings and checks the L1 exact cache before touching GPU queues.
2. **Semantic routing (`embedroute-router`):** On L1 miss, dispatches embedding inference to the active compute backend (`embedroute-gpu` or `embedroute-core` CPU fallback), normalizes the output vector to unit L2 length, and computes a matrix-vector dot product against pre-embedded route utterances.
3. **Encoder execution (`embedroute-gpu`):** Uploads token IDs and attention masks into `wgpu::Buffer` storage, executes WGSL compute passes (embedding lookup, LayerNorm, QKV projection, scaled dot-product attention, GELU MLP, pooling, L2 normalize), and maps a staging buffer back to host `Vec<f32>`.
4. **Golden reference (`embedroute-core`):** Owns `TensorShape`, `Tensor` (`Vec<f32>` row-major), `safetensors` weight mapping, and scalar/SIMD-free CPU implementations of every kernel for tests and fallback execution.

## Memory and dispatch invariants

- All tensors are contiguous row-major `f32` arrays (`[batch, seq_len, hidden_dim]` or `[rows, cols]`).
- WGSL storage bindings use `array<f32>` with explicit uniform structs (`vec4<u32>` / `u32` padded to 16-byte alignment) carrying runtime dimensions so one compiled pipeline handles variable sequence lengths and batch sizes.
- Workgroup tile dimensions are fixed constants per shader (`16x16` for tiled matmul, `256` threads for row-wise reductions) with boundary checks for non-divisible matrix dimensions.

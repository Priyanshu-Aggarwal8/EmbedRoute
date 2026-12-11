# 08: Phase 2 kernels (packed f16 weights, RoPE, and SwiGLU)

**What to build:** Add core-WebGPU-portable `pack2x16float` `f16` weight storage with `f32` accumulation (`matmul_bias_f16.wgsl`), rotary positional embeddings (`rope.wgsl`), and SwiGLU gated activation (`swiglu.wgsl`) with matching CPU golden ops and differential tests, plus verify the live HTTP/gRPC server against `BAAI/bge-small-en-v1.5`.

**Blocked by:** 07: Register-tiled matmul and real BAAI/bge-small-en-v1.5 verification

**Status:** done

- [x] Live dual server starts against `BAAI/bge-small-en-v1.5` and serves `/healthz`, `/v1/embeddings`, and `/v1/route`
- [x] `f32_to_f16_bits` + `matmul_bias_f16_cpu` and `matmul_bias_f16.wgsl` (`unpack2x16float` with `f32` accumulation, zero `SHADER_F16` flags) pass `1e-4` parity
- [x] `rope_cpu` and `rope.wgsl` pass `1e-4` parity across multiple sequence lengths and head counts
- [x] `swiglu_cpu` and `swiglu.wgsl` pass `1e-4` parity including extreme values
- [x] All 13 WGSL shaders pass `naga` validation to SPIR-V, MSL, and HLSL

# Ticket 33: Fused QKV / Residual-LayerNorm Kernels and HW FP16 Attention

Status: done

## Goal
Eliminate redundant global memory reads and compute passes across Transformer layers by fusing `W_q|W_k|W_v` into single `[h, 3h]` QKV matmuls, fusing `residual + LayerNorm` into `residual_layer_norm.wgsl`, fusing `split_qkv` (+ Q/K RoPE for Nomic), and adding an `attention_hw_f16.wgsl` fast path for `SHADER_F16` adapters.

## Acceptance Criteria
1. `residual_layer_norm.wgsl`, `split_qkv.wgsl`, `split_qkv_rope.wgsl`, and `attention_hw_f16.wgsl` compile cleanly through `naga` (SPIR-V, MSL, HLSL).
2. Differential tests match CPU golden references within `1e-4` (`F32`) and `> 0.999` (`F16Auto`), and real-checkpoint E2E tests (`bge-small-en-v1.5`, `nomic-embed-text-v1.5`) pass across `F32`, `F16Packed`, and `I8Packed`.
3. Criterion benchmarks record the latency improvement from fused layer passes.

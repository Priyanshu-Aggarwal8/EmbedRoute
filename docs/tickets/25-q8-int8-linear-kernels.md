# Ticket 25: Per-Channel Int8 Quantized Linear Shaders (`I8Packed`)

Status: done

## Goal
Implement symmetric per-column `int8` weight packing (`4` `i8` columns packed per `u32` + per-column `f32` scale) and `matmul_bias_i8.wgsl` across `embedroute-core`, `embedroute-gpu`, and `embedroute-server` (`EMBEDROUTE_PRECISION=i8`).

## Acceptance Criteria
1. `pack_i8_matrix_row_major` + `matmul_bias_i8_cpu` in `embedroute-core` match `matmul_bias_i8_gpu` within `1e-4` across arbitrary `[M, K] x [K, N]` shapes.
2. `matmul_bias_i8.wgsl` validates through `naga` (SPIR-V, MSL, HLSL) with zero warnings.
3. `GpuBertModel` and `GpuNomicModel` support `WeightPrecision::I8Packed`, reducing linear weight bytes by `~4x` vs `F32` while preserving `> 0.995` cosine similarity on BERT and Nomic forward passes.

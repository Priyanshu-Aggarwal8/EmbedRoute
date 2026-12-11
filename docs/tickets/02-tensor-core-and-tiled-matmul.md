# 02: Contiguous Tensor core and tiled WGSL matmul

**What to build:** Implement `Tensor` and `TensorShape` in `embedroute-core` using flat row-major `f32` storage, add a scalar CPU golden `matmul` operation, and implement a shared-memory tiled `matmul` WGSL compute kernel in `embedroute-gpu` handling arbitrary non-tile-aligned matrix dimensions.

**Blocked by:** 01: Workspace bootstrap, naga validation, and zero-cost GPU CI

**Status:** done

- [x] `Tensor` validates shape invariants at construction and rejects dimension mismatches with typed errors
- [x] CPU golden `matmul` computes `C = A * B` for arbitrary `(M, K) x (K, N)` shapes
- [x] Tiled `matmul.wgsl` passes `naga` validation to SPIR-V, MSL, and HLSL
- [x] Failing-first differential test verifies CPU-vs-GPU parity within `1e-4` across aligned (`64x64`) and unaligned (`65x129 * 129x33`) dimensions

# 06: Fused matmul+bias kernel and persistent GPU scratch buffers

**What to build:** Add a fused `matmul_bias.wgsl` kernel (computing `C = A * B + bias` in one pass) with CPU golden parity, and preallocate `GpuBertModel` scratch buffers, uniform buffers, and bind groups so steady-state forward passes perform zero GPU buffer allocations.

**Blocked by:** 04: Safetensors loader, scaled attention, and BERT encoder forward pass

**Status:** done

- [x] `matmul_bias_cpu` and `matmul_bias.wgsl` match within `1e-4` across aligned and unaligned shapes
- [x] `matmul_bias.wgsl` passes `naga` validation to SPIR-V, MSL, and HLSL
- [x] `GpuBertModel` reuses preallocated scratch buffers, uniform buffers, and bind groups without per-request buffer creation
- [x] End-to-end `bert_forward_matches_cpu_golden_from_safetensors` passes across varying sequence lengths on the same `GpuBertModel`
- [x] `criterion` benchmarks show reduced `bert_6L_384d_seq64_gpu` latency (`11.621 ms` vs. `12.754 ms` baseline)

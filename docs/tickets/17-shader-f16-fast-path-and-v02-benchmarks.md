# 17: Hardware `SHADER_F16` compute path, GPU routing benchmarks, and `v0.2.0`

**What to build:** Detect `wgpu::Features::SHADER_F16` in `GpuContext`, add `matmul_bias_hw_f16.wgsl` (`enable f16;` mixed-precision FP16 shared tiles + FP32 accumulation), add `WeightPrecision::F16Auto` cleanly with portable `matmul_bias_f16.wgsl` fallback, expose `EMBEDROUTE_PRECISION=f16_hw` in `embedroute-server`, benchmark `GpuCosineScorer` and hardware FP16 vs `F16Packed`, and release `v0.2.0`.

**Blocked by:** 16: GPU cosine utterance matrix scoring and Top-K route candidates

**Status:** done

- [x] `matmul_bias_hw_f16.wgsl` validates under `naga-cli` and `naga_validation` (`Capabilities::SHADER_FLOAT16`)
- [x] `GpuContext` enables `SHADER_F16` when supported and `WeightPrecision::F16Auto` passes differential parity
- [x] Criterion benchmarks measure CPU vs GPU cosine routing and FP16 modes
- [x] `cargo fmt`, `cargo clippy -- -D warnings`, `naga-cli`, and `cargo test --workspace` pass

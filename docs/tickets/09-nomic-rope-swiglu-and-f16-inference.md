# 09: NomicEmbed (RoPE + SwiGLU) runner and packed f16 BERT inference

**What to build:** Implement `NomicConfig`, `NomicWeights` (`safetensors` loader + CPU golden forward using `rope_cpu` and `swiglu_cpu`), `GpuNomicModel` (reusing `rope.wgsl`, `swiglu.wgsl`, `attention.wgsl`, `matmul_bias.wgsl`, `layer_norm.wgsl`, and `pool_l2.wgsl`), and packed `f16` weight inference mode (`WeightPrecision::F16Packed`) on `GpuBertModel`.

**Blocked by:** 08: Phase 2 kernels (packed f16 weights, RoPE, and SwiGLU)

**Status:** done

- [x] `NomicWeights::from_safetensors_bytes` and `forward_cpu` execute RoPE + SwiGLU encoder layers and produce unit embeddings
- [x] `GpuNomicModel::forward` matches `NomicWeights::forward_cpu` within `1e-4` across varying sequence lengths
- [x] `GpuBertModel::from_weights_with_precision(..., WeightPrecision::F16Packed)` halves linear weight buffer bytes using `matmul_bias_f16.wgsl`
- [x] Real `BAAI/bge-small-en-v1.5` `F16Packed` GPU embeddings preserve `> 0.999` cosine similarity against `F32` golden embeddings
- [x] `cargo fmt`, `cargo clippy -- -D warnings`, `naga-cli`, and `cargo test --workspace` pass

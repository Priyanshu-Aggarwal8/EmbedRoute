# 10: Batched GPU inference for BERT and NomicEmbed

**What to build:** Extend `embed_lookup.wgsl`, `nomic_embed_lookup.wgsl`, `attention.wgsl`, `rope.wgsl`, `pool_l2.wgsl`, `gelu.wgsl`, `swiglu.wgsl`, and `vec_add.wgsl` for `[batch_size, seq_len, hidden_size]` batching; implement `GpuBertModel::forward_batch` and `GpuNomicModel::forward_batch` (right-padding variable-length items in one `queue.submit` and one staging readback); and wire `TextEmbedder::embed_batch` into `SemanticRouter` and `/v1/embeddings`.

**Blocked by:** 09: NomicEmbed (RoPE + SwiGLU) runner and packed f16 BERT inference

**Status:** done

- [x] `BertWeights::forward_batch_cpu` and `NomicWeights::forward_batch_cpu` provide batched CPU golden references
- [x] `GpuBertModel::forward_batch` matches `forward_batch_cpu` within `1e-4` (F32) and `> 0.999` cosine similarity (F16Packed) on variable-length padded batches
- [x] `GpuNomicModel::forward_batch` matches `forward_batch_cpu` within `1e-4` (F32) and `> 0.999` cosine similarity (F16Packed) on variable-length padded batches
- [x] `TextEmbedder::embed_batch` batches `/v1/embeddings` and `SemanticRouter::new` utterance initialization into single GPU submissions
- [x] `cargo fmt`, `cargo clippy -- -D warnings`, `naga-cli`, and `cargo test --workspace` pass

# 04: Safetensors loader, scaled attention, and BERT encoder forward pass

**What to build:** Load `bge-small-en-v1.5` / BERT `safetensors` weights into `embedroute-core`, implement attention-masked multi-head self-attention and pooling in both CPU golden reference and `embedroute-gpu`, and produce L2-normalized sentence embeddings end-to-end.

**Blocked by:** 03: LayerNorm, GELU, and Softmax reduction kernels

**Status:** ready-for-agent

- [ ] `safetensors` weight loader maps `f32` encoder weights and validates tensor shapes against model config
- [ ] Scaled dot-product attention kernel respects `attention_mask` padding positions
- [ ] Mean/CLS pooling and L2 normalization produce unit-length embedding vectors
- [ ] End-to-end synthetic-weight and real-model differential tests match CPU golden embeddings within `1e-4`

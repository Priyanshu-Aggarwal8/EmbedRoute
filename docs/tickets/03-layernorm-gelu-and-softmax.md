# 03: LayerNorm, GELU, and Softmax reduction kernels

**What to build:** Implement CPU golden reference and workgroup-reduced WGSL kernels for row-wise `LayerNorm`, elementwise `GELU`, and numerically stable `Softmax` (max-subtracted log-sum-exp normalization) with uniform dimension descriptors.

**Blocked by:** 02: Contiguous Tensor core and tiled WGSL matmul

**Status:** done

- [x] CPU golden `layer_norm`, `gelu`, and `softmax` handle arbitrary batch/sequence dimensions
- [x] WGSL shaders (`layer_norm.wgsl`, `gelu.wgsl`, `softmax.wgsl`) pass `naga` cross-backend validation
- [x] Differential tests prove CPU-vs-GPU agreement within `1e-4`, including large-magnitude inputs that test `Softmax` overflow stability

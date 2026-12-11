# 07: Register-tiled matmul and real BAAI/bge-small-en-v1.5 verification

**What to build:** Upgrade `matmul_bias.wgsl` to 4x4 register tiling (`BM=64, BN=64, BK=16`), add a runnable `examples/routes.json` semantic routing manifest, and verify real `BAAI/bge-small-en-v1.5` `model.safetensors` embeddings and routing parity within `1e-4` between CPU golden reference and `wgpu`.

**Blocked by:** 06: Fused matmul+bias kernel and persistent GPU scratch buffers

**Status:** done

- [x] `matmul_bias.wgsl` uses 4x4 register tiling (`64x64x16` block) and passes `naga` SPIR-V/MSL/HLSL validation
- [x] All `matmul_bias` differential tests and `bert_forward_matches_cpu_golden_from_safetensors` pass within `1e-4`
- [x] Real `BAAI/bge-small-en-v1.5` checkpoint loads cleanly and matches CPU golden embeddings within `1e-4`
- [x] Semantic routing distinguishes real domain queries (`billing`, `gpu_compute`, `auth_security`) with fallback behavior
- [x] `criterion` measures GPU latency improvement from register tiling (`8.3883 ms` vs. `11.621 ms` prior)

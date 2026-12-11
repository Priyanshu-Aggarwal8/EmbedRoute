# Ticket 21: Shared-Memory KV-Tiled FlashAttention & Long-Context Benchmarks

Status: done

## Goal
Upgrade `crates/gpu-kernels/src/shaders/attention.wgsl` to cooperatively stage Key and Value tiles in `var<workgroup>` shared memory across the 64-thread workgroup, eliminating redundant global memory reads per query head and accelerating `seq256`/`seq512` context windows.

## Acceptance Criteria
1. `attention.wgsl` compiles cleanly through `naga` (SPIR-V, MSL, HLSL) with zero warnings.
2. CPU-vs-GPU attention differential tests pass within `1e-4` across short (`seq=7`) and long (`seq=256`, `seq=512`, `head_dim=64`, `batch=2`) padded sequences.
3. `benches/kernels.rs` includes `attention_seq256` / `attention_seq512` benchmarks comparing CPU vs GPU.

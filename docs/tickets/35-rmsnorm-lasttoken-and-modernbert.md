# Ticket 35: RMSNorm, LastToken Pooling, Causal Attention & ModernBERT / Decoder Embeddings

Status: done

## Goal
Add `rms_norm_cpu`, `rms_norm.wgsl`, `residual_rms_norm.wgsl`, `PoolingStrategy::LastToken` (`pool_l2.wgsl` mode `2`), optional causal masking in multi-head attention (`AttentionParams.is_causal`), and `ModelConfig::ModernBert` (covering bias-free RoPE + RMSNorm/LayerNorm + SwiGLU + bidirectional/causal embedding models) with CPU-vs-GPU differential parity (`1e-4`).

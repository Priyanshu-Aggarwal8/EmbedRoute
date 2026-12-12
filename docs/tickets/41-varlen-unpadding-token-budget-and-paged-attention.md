# Ticket 41: Ragged cu_seqlens Varlen Unpadding, Token-Budgeted Continuous Batching & PagedAttention Block Pool

Status: done

## Goal
Adopt industry-standard serving primitives:
1. Ragged `cu_seqlens` sequence unpadding across BERT, Nomic, and ModernBERT GPU pipelines (`embed_lookup_varlen.wgsl`, `nomic_embed_lookup_varlen.wgsl`, `split_qkv_rope_varlen.wgsl`, `attention_varlen.wgsl`, `attention_hw_f16_varlen.wgsl`, `pool_l2_varlen.wgsl`).
2. Token-budgeted continuous batching (`EMBEDROUTE_BATCH_MAX_TOKENS`) in `TokenBatcher`.
3. vLLM-style physical `16`-token `PagedBlockAllocator` (with Copy-on-Write / shared-prefix refcounting) and `attention_paged.wgsl` (`attention_paged_gpu` / `paged_attention_cpu`).

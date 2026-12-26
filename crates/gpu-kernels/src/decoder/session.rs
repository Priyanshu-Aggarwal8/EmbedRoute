use embedroute_core::{KV_PAGE_SIZE, KvCachePrecision, PagedBlockAllocator, PrefixCache};

use super::DEFAULT_PREFIX_CACHE_ENTRIES;
use super::GpuCausalDecoder;
use super::kernels::{DecoderLayerBindGroups, LayerKvBuffers, buffer_dummy_bg};
use crate::bert::{LayerNormParams, MatmulParams, U32PairParams};
use crate::kernels::argmax::{ArgmaxParams, RowMaskedConfig, RowSampleConfig, SampleMaskedParams};
use crate::kernels::attention::AttentionParams;
use crate::kernels::paged_attention::{PagedAttentionParams, ReshapeAndCacheParams};
use crate::modernbert::RopeParams;
use crate::{GpuContext, GpuError, buffer};

pub(crate) struct DecoderSessionState {
    pub(super) alloc: PagedBlockAllocator,
    pub(super) _kv_caches: Vec<LayerKvBuffers>,
    pub(super) kv_cache_bytes: u64,
    pub(super) scratch_bytes: u64,
    pub(super) prefix_cache: PrefixCache,
    pub(super) next_seq_id: u64,
    pub(super) max_seq_len: usize,
    pub(super) max_blocks: usize,
    pub(super) max_decode_batch: usize,
    pub(super) splitk_min_ctx: usize,
    pub(super) splitk_splits: u32,
    pub(super) ids_buf: wgpu::Buffer,
    pub(super) pos_buf: wgpu::Buffer,
    pub(super) seq_idx_buf: wgpu::Buffer,
    pub(super) cu_seqlens_buf: wgpu::Buffer,
    pub(super) slot_mapping_buf: wgpu::Buffer,
    pub(super) block_table_buf: wgpu::Buffer,
    pub(super) context_len_buf: wgpu::Buffer,
    pub(super) norm_buf: wgpu::Buffer,
    pub(super) last_norm_buf: wgpu::Buffer,
    pub(super) logits_buf: wgpu::Buffer,
    pub(super) logits_staging: wgpu::Buffer,
    pub(super) argmax_ids_buf: wgpu::Buffer,
    pub(super) argmax_staging: wgpu::Buffer,
    pub(super) emb_params: wgpu::Buffer,
    pub(super) ln_params: wgpu::Buffer,
    pub(super) mm_qkv_params: wgpu::Buffer,
    pub(super) mm_hh_params: wgpu::Buffer,
    pub(super) mm_hi_params: wgpu::Buffer,
    pub(super) mm_ih_params: wgpu::Buffer,
    pub(super) mm_hv_params: wgpu::Buffer,
    pub(super) rope_params: wgpu::Buffer,
    pub(super) reshape_params: wgpu::Buffer,
    pub(super) attn_varlen_params: wgpu::Buffer,
    pub(super) attn_paged_params: wgpu::Buffer,
    pub(super) attn_splitk_params: wgpu::Buffer,
    pub(super) swiglu_params: wgpu::Buffer,
    pub(super) argmax_params: wgpu::Buffer,
    pub(super) sample_row_configs_buf: wgpu::Buffer,
    pub(super) sample_masked_params: wgpu::Buffer,
    pub(super) sample_masked_cfg_buf: wgpu::Buffer,
    pub(super) sample_allow_buf: wgpu::Buffer,
    pub(super) sample_seen_buf: wgpu::Buffer,
    pub(super) vocab_bitset_words: usize,
    pub(super) embed_bg: wgpu::BindGroup,
    pub(super) init_norm_bg: wgpu::BindGroup,
    pub(super) layer_bgs: Vec<DecoderLayerBindGroups>,
    pub(super) lm_head_bg: wgpu::BindGroup,
    pub(super) argmax_bg: wgpu::BindGroup,
    pub(super) sample_gumbel_bg: wgpu::BindGroup,
    pub(super) sample_masked_bg: wgpu::BindGroup,
}

impl DecoderSessionState {
    pub(super) fn new(
        ctx: &GpuContext,
        decoder: &GpuCausalDecoder,
        max_context_limit: usize,
    ) -> Result<Self, GpuError> {
        let cfg = &decoder.config;
        let max_seq_len = cfg.max_seq_len.min(max_context_limit).max(1);
        let max_blocks = max_seq_len.div_ceil(KV_PAGE_SIZE).max(1);
        let hidden = cfg.hidden_size;
        let kv_heads = cfg.effective_kv_heads();
        let head_dim = hidden / cfg.num_attention_heads;
        let kv_hidden = kv_heads * head_dim;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let cache_words_per_head_tok = match decoder.kv_precision {
            KvCachePrecision::F32 => head_dim,
            KvCachePrecision::F16 => head_dim / 2,
        };
        let bytes_per_page_all_layers = (2
            * decoder.layers.len().max(1)
            * kv_heads
            * KV_PAGE_SIZE
            * cache_words_per_head_tok
            * 4) as u64;
        let default_pages = (max_blocks * 4).max(16);
        let num_pages = if let Some(explicit) = std::env::var("EMBEDROUTE_KV_MAX_PAGES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
        {
            explicit.max(max_blocks)
        } else if let Some(vram_mb) = std::env::var("EMBEDROUTE_KV_VRAM_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&mb| mb > 0)
        {
            let budget_bytes = vram_mb.saturating_mul(1024 * 1024);
            ((budget_bytes / bytes_per_page_all_layers.max(1)) as usize).max(max_blocks)
        } else {
            default_pages
        };
        let budget_batch = ((32 * 1024 * 1024) / (vocab * 4).max(1)).clamp(1, 16);
        let max_decode_batch = std::env::var("EMBEDROUTE_MAX_DECODE_BATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .map_or(budget_batch, |n| n.min(budget_batch).max(1));
        let splitk_min_ctx = std::env::var("EMBEDROUTE_SPLITK_MIN_CTX")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(256);
        let splitk_splits = std::env::var("EMBEDROUTE_SPLITK_SPLITS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(4)
            .clamp(1, 8);

        let alloc = PagedBlockAllocator::new(num_pages)?;
        let cache_bytes =
            (num_pages * kv_heads * KV_PAGE_SIZE * cache_words_per_head_tok * 4) as u64;
        let kv_caches: Vec<LayerKvBuffers> = (0..decoder.layers.len())
            .map(|i| LayerKvBuffers {
                k_cache: buffer::storage_rw_buffer(ctx, &format!("dec-kcache-{i}"), cache_bytes),
                v_cache: buffer::storage_rw_buffer(ctx, &format!("dec-vcache-{i}"), cache_bytes),
            })
            .collect();

        let seq_slot_cap = max_seq_len.max(max_decode_batch);
        let u32_seq_bytes = (seq_slot_cap * 4) as u64;
        let cu_bytes = ((max_decode_batch + 1) * 4) as u64;
        let block_table_bytes = (max_decode_batch * max_blocks * 4) as u64;
        let ctx_len_bytes = (max_decode_batch * 4) as u64;
        let hidden_bytes = (seq_slot_cap * hidden * 4) as u64;
        let kv_bytes = (seq_slot_cap * kv_hidden * 4) as u64;
        let qkv_bytes = (seq_slot_cap * (hidden + 2 * kv_hidden) * 4) as u64;
        let inter_bytes = (seq_slot_cap * inter * 4) as u64;
        let batch_hidden_bytes = (max_decode_batch * hidden * 4) as u64;
        let logits_bytes = (max_decode_batch * vocab * 4) as u64;
        let argmax_bytes = (max_decode_batch * 4) as u64;

        let ids_buf = buffer::storage_dst_buffer(ctx, "dec-ids", u32_seq_bytes);
        let pos_buf = buffer::storage_dst_buffer(ctx, "dec-pos", u32_seq_bytes);
        let seq_idx_buf = buffer::storage_dst_buffer(ctx, "dec-seq-idx", u32_seq_bytes);
        let cu_seqlens_buf = buffer::storage_dst_buffer(ctx, "dec-cu", cu_bytes);
        let slot_mapping_buf = buffer::storage_dst_buffer(ctx, "dec-slots", u32_seq_bytes);
        let block_table_buf = buffer::storage_dst_buffer(ctx, "dec-bt", block_table_bytes);
        let context_len_buf = buffer::storage_dst_buffer(ctx, "dec-cl", ctx_len_bytes);

        let hidden_a = buffer::storage_rw_buffer(ctx, "dec-ha", hidden_bytes);
        let hidden_b = buffer::storage_rw_buffer(ctx, "dec-hb", hidden_bytes);
        let norm_buf = buffer::storage_rw_buffer(ctx, "dec-norm", hidden_bytes);
        let qkv_buf = buffer::storage_rw_buffer(ctx, "dec-qkv", qkv_bytes);
        let q_rot = buffer::storage_rw_buffer(ctx, "dec-q-rot", hidden_bytes);
        let k_rot = buffer::storage_rw_buffer(ctx, "dec-k-rot", kv_bytes);
        let v_buf = buffer::storage_rw_buffer(ctx, "dec-v", kv_bytes);
        let attn_buf = buffer::storage_rw_buffer(ctx, "dec-attn", hidden_bytes);
        let proj_buf = buffer::storage_rw_buffer(ctx, "dec-proj", hidden_bytes);
        let gate_buf = buffer::storage_rw_buffer(ctx, "dec-gate", inter_bytes);
        let up_buf = buffer::storage_rw_buffer(ctx, "dec-up", inter_bytes);
        let ffn_mid = buffer::storage_rw_buffer(ctx, "dec-mid", inter_bytes);
        let last_norm_buf = buffer::storage_dst_buffer(ctx, "dec-last-norm", batch_hidden_bytes);
        let logits_buf = buffer::storage_rw_buffer(ctx, "dec-logits", logits_bytes);
        let logits_staging = buffer::staging_read_buffer(ctx, "dec-logits-stage", logits_bytes);
        let argmax_ids_buf = buffer::storage_rw_buffer(ctx, "dec-argmax", argmax_bytes);
        let argmax_staging = buffer::staging_read_buffer(ctx, "dec-argmax-stage", argmax_bytes);
        let sample_row_configs_buf = buffer::storage_dst_buffer(
            ctx,
            "dec-sample-cfg",
            (max_decode_batch * std::mem::size_of::<RowSampleConfig>()) as u64,
        );
        let vocab_bitset_words = vocab.div_ceil(32).max(1);
        let bitset_bytes = (max_decode_batch * vocab_bitset_words * 4).max(4) as u64;
        let sample_masked_cfg_buf = buffer::storage_dst_buffer(
            ctx,
            "dec-sample-masked-cfg",
            (max_decode_batch * std::mem::size_of::<RowMaskedConfig>()).max(4) as u64,
        );
        let sample_allow_buf = buffer::storage_dst_buffer(ctx, "dec-sample-allow", bitset_bytes);
        let sample_seen_buf = buffer::storage_dst_buffer(ctx, "dec-sample-seen", bitset_bytes);
        let sample_masked_params = buffer::uniform_buffer(
            ctx,
            "dec-sample-masked-p",
            &SampleMaskedParams {
                rows: 1,
                cols: vocab as u32,
                bitset_words: vocab_bitset_words as u32,
                _pad0: 0,
            },
        );
        let splitk_slots = max_decode_batch * cfg.num_attention_heads * splitk_splits as usize;
        let splitk_partial_out = (decoder.kv_precision == KvCachePrecision::F32).then(|| {
            buffer::storage_rw_buffer(
                ctx,
                "dec-splitk-partial",
                (splitk_slots * head_dim * 4).max(4) as u64,
            )
        });
        let splitk_m = (decoder.kv_precision == KvCachePrecision::F32).then(|| {
            buffer::storage_rw_buffer(ctx, "dec-splitk-m", (splitk_slots * 4).max(4) as u64)
        });
        let splitk_l = (decoder.kv_precision == KvCachePrecision::F32).then(|| {
            buffer::storage_rw_buffer(ctx, "dec-splitk-l", (splitk_slots * 4).max(4) as u64)
        });

        let zero_pair = U32PairParams {
            a: 0,
            b: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let zero_mm = MatmulParams {
            m: 0,
            n: 0,
            k: 0,
            n_pairs: 0,
        };
        let emb_params = buffer::uniform_buffer(ctx, "dec-emb-p", &zero_pair);
        let ln_params = buffer::uniform_buffer(
            ctx,
            "dec-ln-p",
            &LayerNormParams {
                rows: 0,
                cols: 0,
                eps: cfg.norm_eps,
                _pad: 0,
            },
        );
        let mm_qkv_params = buffer::uniform_buffer(ctx, "dec-mm-qkv", &zero_mm);
        let mm_hh_params = buffer::uniform_buffer(ctx, "dec-mm-hh", &zero_mm);
        let mm_hi_params = buffer::uniform_buffer(ctx, "dec-mm-hi", &zero_mm);
        let mm_ih_params = buffer::uniform_buffer(ctx, "dec-mm-ih", &zero_mm);
        let mm_hv_params = buffer::uniform_buffer(ctx, "dec-mm-hv", &zero_mm);
        let rope_params = buffer::uniform_buffer(
            ctx,
            "dec-rope-p",
            &RopeParams {
                seq_len: 0,
                hidden_size: 0,
                head_dim: 0,
                base_theta: cfg.rope_theta,
                kv_hidden: 0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let reshape_params = buffer::uniform_buffer(
            ctx,
            "dec-reshape-p",
            &ReshapeAndCacheParams {
                num_tokens: 0,
                num_kv_heads: kv_heads as u32,
                head_dim: head_dim as u32,
                page_size: KV_PAGE_SIZE as u32,
            },
        );
        let attn_varlen_params = buffer::uniform_buffer(
            ctx,
            "dec-attn-vp",
            &AttentionParams {
                seq_len: 0,
                hidden_size: 0,
                num_heads: 0,
                head_dim: 0,
                is_causal: 1,
                num_kv_heads: 0,
                kv_hidden: 0,
                _pad2: 0,
            },
        );
        let attn_paged_params = buffer::uniform_buffer(
            ctx,
            "dec-attn-pp",
            &PagedAttentionParams {
                num_heads: 0,
                head_dim: 0,
                max_blocks_per_seq: max_blocks as u32,
                page_size: KV_PAGE_SIZE as u32,
                num_kv_heads: 0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let attn_splitk_params = buffer::uniform_buffer(
            ctx,
            "dec-attn-skp",
            &PagedAttentionParams {
                num_heads: 0,
                head_dim: 0,
                max_blocks_per_seq: max_blocks as u32,
                page_size: KV_PAGE_SIZE as u32,
                num_kv_heads: 0,
                _pad0: splitk_splits,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let swiglu_params = buffer::uniform_buffer(ctx, "dec-swiglu-p", &zero_pair);
        let argmax_params = buffer::uniform_buffer(
            ctx,
            "dec-argmax-p",
            &ArgmaxParams {
                rows: 1,
                cols: vocab as u32,
                _pad0: 0,
                _pad1: 0,
            },
        );

        let embed_bg = decoder.kernels.embed_lookup.bind(
            ctx,
            "dec-embed",
            &[
                &emb_params,
                &ids_buf,
                &decoder.word_embeddings,
                &decoder.zero_type_embeddings,
                &hidden_a,
            ],
        );

        let init_norm_w = decoder
            .layers
            .first()
            .map_or(&decoder.final_norm_w, |l| &l.attn_norm_w);
        let init_norm_bg = decoder.kernels.rms_norm.bind(
            ctx,
            "dec-init-norm",
            &[&ln_params, &hidden_a, init_norm_w, &norm_buf],
        );

        let layer_bgs = decoder
            .layers
            .iter()
            .zip(kv_caches.iter())
            .enumerate()
            .map(|(i, (layer, kv))| {
                let next_norm_w = decoder
                    .layers
                    .get(i + 1)
                    .map_or(&decoder.final_norm_w, |l| &l.attn_norm_w);
                DecoderLayerBindGroups {
                    qkv: decoder.kernels.matmul_bias.bind(
                        ctx,
                        "dec-qkv",
                        &[
                            &mm_qkv_params,
                            &norm_buf,
                            &layer.w_qkv,
                            &layer.b_qkv,
                            &qkv_buf,
                        ],
                    ),
                    split_qkv_rope: decoder.kernels.split_qkv_rope.bind(
                        ctx,
                        "dec-split-qkv-rope",
                        &[&rope_params, &pos_buf, &qkv_buf, &q_rot, &k_rot, &v_buf],
                    ),
                    reshape_and_cache: decoder.kernels.reshape_and_cache.bind(
                        ctx,
                        "dec-reshape-cache",
                        &[
                            &reshape_params,
                            &k_rot,
                            &v_buf,
                            &slot_mapping_buf,
                            &kv.k_cache,
                            &kv.v_cache,
                        ],
                    ),
                    attn_varlen: decoder.kernels.attention_varlen.bind(
                        ctx,
                        "dec-attn-varlen",
                        &[
                            &attn_varlen_params,
                            &q_rot,
                            &k_rot,
                            &v_buf,
                            &cu_seqlens_buf,
                            &seq_idx_buf,
                            &attn_buf,
                        ],
                    ),
                    attn_paged: decoder.kernels.attention_paged.bind(
                        ctx,
                        "dec-attn-paged",
                        &[
                            &attn_paged_params,
                            &q_rot,
                            &kv.k_cache,
                            &kv.v_cache,
                            &block_table_buf,
                            &context_len_buf,
                            &attn_buf,
                        ],
                    ),
                    attn_splitk: match (
                        decoder.kernels.attention_paged_splitk.as_ref(),
                        splitk_partial_out.as_ref(),
                        splitk_m.as_ref(),
                        splitk_l.as_ref(),
                    ) {
                        (Some(k), Some(po), Some(sm), Some(sl)) => Some(k.bind(
                            ctx,
                            "dec-attn-splitk",
                            &[
                                &attn_splitk_params,
                                &q_rot,
                                &kv.k_cache,
                                &kv.v_cache,
                                &block_table_buf,
                                &context_len_buf,
                                po,
                                sm,
                                sl,
                            ],
                        )),
                        _ => None,
                    },
                    attn_splitk_reduce: match (
                        decoder.kernels.attention_paged_splitk_reduce.as_ref(),
                        splitk_partial_out.as_ref(),
                        splitk_m.as_ref(),
                        splitk_l.as_ref(),
                    ) {
                        (Some(k), Some(po), Some(sm), Some(sl)) => Some(k.bind(
                            ctx,
                            "dec-attn-splitk-reduce",
                            &[&attn_splitk_params, po, sm, sl, &attn_buf],
                        )),
                        _ => None,
                    },
                    attn_o: decoder.kernels.matmul_bias.bind(
                        ctx,
                        "dec-attn-o",
                        &[&mm_hh_params, &attn_buf, &layer.w_o, &layer.b_o, &proj_buf],
                    ),
                    attn_res_ffn_norm: decoder.kernels.residual_rms_norm_fused.bind(
                        ctx,
                        "dec-attn-res-ffn-norm",
                        &[
                            &ln_params,
                            &hidden_a,
                            &proj_buf,
                            &layer.ffn_norm_w,
                            &hidden_b,
                            &norm_buf,
                        ],
                    ),
                    ffn_gate: decoder.kernels.matmul_bias.bind(
                        ctx,
                        "dec-ffn-gate",
                        &[
                            &mm_hi_params,
                            &norm_buf,
                            &layer.w_gate,
                            &layer.b_gate,
                            &gate_buf,
                        ],
                    ),
                    ffn_up: decoder.kernels.matmul_bias.bind(
                        ctx,
                        "dec-ffn-up",
                        &[&mm_hi_params, &norm_buf, &layer.w_up, &layer.b_up, &up_buf],
                    ),
                    ffn_swiglu: decoder.kernels.swiglu.bind(
                        ctx,
                        "dec-swiglu",
                        &[&swiglu_params, &gate_buf, &up_buf, &ffn_mid],
                    ),
                    ffn_down: decoder.kernels.matmul_bias.bind(
                        ctx,
                        "dec-ffn-down",
                        &[
                            &mm_ih_params,
                            &ffn_mid,
                            &layer.w_down,
                            &layer.b_down,
                            &proj_buf,
                        ],
                    ),
                    ffn_res_next_norm: decoder.kernels.residual_rms_norm_fused.bind(
                        ctx,
                        "dec-ffn-res-next-norm",
                        &[
                            &ln_params,
                            &hidden_b,
                            &proj_buf,
                            next_norm_w,
                            &hidden_a,
                            &norm_buf,
                        ],
                    ),
                }
            })
            .collect();

        let lm_head_bg = decoder.kernels.matmul_bias.bind(
            ctx,
            "dec-lm-head",
            &[
                &mm_hv_params,
                &last_norm_buf,
                &decoder.lm_head_w,
                &decoder.lm_head_b,
                &logits_buf,
            ],
        );
        let argmax_bg = decoder.kernels.argmax_vocab.bind(
            ctx,
            "dec-argmax",
            &[&argmax_params, &logits_buf, &argmax_ids_buf],
        );
        let sample_gumbel_bg = decoder.kernels.sample_gumbel.bind(
            ctx,
            "dec-sample-gumbel",
            &[
                &argmax_params,
                &logits_buf,
                &sample_row_configs_buf,
                &argmax_ids_buf,
            ],
        );
        let sample_masked_bg = decoder.kernels.sample_masked.bind(
            ctx,
            "dec-sample-masked",
            &[
                &sample_masked_params,
                &logits_buf,
                &sample_allow_buf,
                &sample_seen_buf,
                &sample_masked_cfg_buf,
                &argmax_ids_buf,
            ],
        );

        let kv_cache_bytes: u64 = kv_caches
            .iter()
            .map(|kv| kv.k_cache.size().saturating_add(kv.v_cache.size()))
            .sum();
        let scratch_bytes: u64 = [
            &ids_buf,
            &pos_buf,
            &seq_idx_buf,
            &cu_seqlens_buf,
            &slot_mapping_buf,
            &block_table_buf,
            &context_len_buf,
            &hidden_a,
            &hidden_b,
            &norm_buf,
            &qkv_buf,
            &q_rot,
            &k_rot,
            &v_buf,
            &attn_buf,
            &proj_buf,
            &gate_buf,
            &up_buf,
            &ffn_mid,
            &last_norm_buf,
            &logits_buf,
            &logits_staging,
            &argmax_ids_buf,
            &argmax_staging,
            &emb_params,
            &ln_params,
            &mm_qkv_params,
            &mm_hh_params,
            &mm_hi_params,
            &mm_ih_params,
            &mm_hv_params,
            &rope_params,
            &reshape_params,
            &attn_varlen_params,
            &attn_paged_params,
            &attn_splitk_params,
            &swiglu_params,
            &argmax_params,
            &sample_row_configs_buf,
            &sample_masked_params,
            &sample_masked_cfg_buf,
            &sample_allow_buf,
            &sample_seen_buf,
        ]
        .into_iter()
        .map(wgpu::Buffer::size)
        .fold(0_u64, u64::saturating_add)
        .saturating_add(
            splitk_partial_out.as_ref().map_or(0, wgpu::Buffer::size)
                + splitk_m.as_ref().map_or(0, wgpu::Buffer::size)
                + splitk_l.as_ref().map_or(0, wgpu::Buffer::size),
        );

        Ok(Self {
            alloc,
            _kv_caches: kv_caches,
            kv_cache_bytes,
            scratch_bytes,
            prefix_cache: PrefixCache::new(DEFAULT_PREFIX_CACHE_ENTRIES),
            next_seq_id: 1,
            max_seq_len,
            max_blocks,
            max_decode_batch,
            splitk_min_ctx,
            splitk_splits,
            ids_buf,
            pos_buf,
            seq_idx_buf,
            cu_seqlens_buf,
            slot_mapping_buf,
            block_table_buf,
            context_len_buf,
            norm_buf,
            last_norm_buf,
            logits_buf,
            logits_staging,
            argmax_ids_buf,
            argmax_staging,
            emb_params,
            ln_params,
            mm_qkv_params,
            mm_hh_params,
            mm_hi_params,
            mm_ih_params,
            mm_hv_params,
            rope_params,
            reshape_params,
            attn_varlen_params,
            attn_paged_params,
            attn_splitk_params,
            swiglu_params,
            argmax_params,
            sample_row_configs_buf,
            sample_masked_params,
            sample_masked_cfg_buf,
            sample_allow_buf,
            sample_seen_buf,
            vocab_bitset_words,
            embed_bg,
            init_norm_bg,
            layer_bgs,
            lm_head_bg,
            argmax_bg,
            sample_gumbel_bg,
            sample_masked_bg,
        })
    }

    pub(super) fn empty(ctx: &GpuContext) -> Result<Self, GpuError> {
        Ok(Self {
            alloc: PagedBlockAllocator::new(1)?,
            _kv_caches: Vec::new(),
            kv_cache_bytes: 0,
            scratch_bytes: 0,
            prefix_cache: PrefixCache::new(DEFAULT_PREFIX_CACHE_ENTRIES),
            next_seq_id: 1,
            max_seq_len: 1,
            max_blocks: 1,
            max_decode_batch: 1,
            splitk_min_ctx: 256,
            splitk_splits: 1,
            ids_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            pos_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            seq_idx_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            cu_seqlens_buf: buffer::storage_dst_buffer(ctx, "dec-init", 8),
            slot_mapping_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            block_table_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            context_len_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            norm_buf: buffer::storage_rw_buffer(ctx, "dec-init", 4),
            last_norm_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            logits_buf: buffer::storage_rw_buffer(ctx, "dec-init", 4),
            logits_staging: buffer::staging_read_buffer(ctx, "dec-init", 4),
            argmax_ids_buf: buffer::storage_rw_buffer(ctx, "dec-init", 4),
            argmax_staging: buffer::staging_read_buffer(ctx, "dec-init", 4),
            emb_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            ln_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            mm_qkv_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            mm_hh_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            mm_hi_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            mm_ih_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            mm_hv_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            rope_params: buffer::storage_dst_buffer(ctx, "dec-init", 32),
            reshape_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            attn_varlen_params: buffer::storage_dst_buffer(ctx, "dec-init", 32),
            attn_paged_params: buffer::storage_dst_buffer(ctx, "dec-init", 32),
            attn_splitk_params: buffer::storage_dst_buffer(ctx, "dec-init", 32),
            swiglu_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            argmax_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            sample_row_configs_buf: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            sample_masked_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            sample_masked_cfg_buf: buffer::storage_dst_buffer(ctx, "dec-init", 32),
            sample_allow_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            sample_seen_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            vocab_bitset_words: 1,
            embed_bg: buffer_dummy_bg(ctx),
            init_norm_bg: buffer_dummy_bg(ctx),
            layer_bgs: Vec::new(),
            lm_head_bg: buffer_dummy_bg(ctx),
            argmax_bg: buffer_dummy_bg(ctx),
            sample_gumbel_bg: buffer_dummy_bg(ctx),
            sample_masked_bg: buffer_dummy_bg(ctx),
        })
    }
}

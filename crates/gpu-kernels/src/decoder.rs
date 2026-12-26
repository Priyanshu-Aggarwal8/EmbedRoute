use std::sync::Mutex;

use embedroute_core::{
    CoreError, JsonMaskState, KV_PAGE_SIZE, KvCachePrecision, ModernBertConfig, ModernBertWeights,
    PagedBlockAllocator, PrefixCache, SamplingParams, Tensor, TensorShape,
    sample_next_token_with_history,
};

use crate::bert::{
    LayerNormParams, MAX_WG_1D, MatmulParams, U32PairParams, WeightPrecision, concat_qkv_weights,
    select_matmul_shader, select_varlen_attention_shader_for, upload_linear_and_bias,
    varlen_attention_workgroups,
};
use crate::kernels::argmax::{ArgmaxParams, RowMaskedConfig, RowSampleConfig, SampleMaskedParams};
use crate::kernels::attention::AttentionParams;
use crate::kernels::paged_attention::{PagedAttentionParams, ReshapeAndCacheParams};
use crate::modernbert::{GpuModernLayerWeights, RopeParams};
use crate::{GpuContext, GpuError, GpuMemoryBreakdown, buffer, dispatch::CompiledKernel};

const WG_64: u32 = 64;
pub const DEFAULT_DECODER_MAX_CONTEXT: usize = 2048;
pub const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 512;
const DEFAULT_PREFIX_CACHE_ENTRIES: usize = 16;

struct DecoderKernels {
    embed_lookup: CompiledKernel,
    rms_norm: CompiledKernel,
    residual_rms_norm_fused: CompiledKernel,
    matmul_bias: CompiledKernel,
    split_qkv_rope: CompiledKernel,
    attention_varlen: CompiledKernel,
    use_fa2_d64: bool,
    reshape_and_cache: CompiledKernel,
    attention_paged: CompiledKernel,
    attention_paged_splitk: Option<CompiledKernel>,
    attention_paged_splitk_reduce: Option<CompiledKernel>,
    swiglu: CompiledKernel,
    argmax_vocab: CompiledKernel,
    sample_gumbel: CompiledKernel,
    sample_masked: CompiledKernel,
}

impl DecoderKernels {
    fn new(
        ctx: &GpuContext,
        precision: WeightPrecision,
        kv_precision: KvCachePrecision,
        head_dim: usize,
    ) -> Self {
        let (reshape_shader, paged_shader) = match kv_precision {
            KvCachePrecision::F32 => (
                wgpu::include_wgsl!("shaders/reshape_and_cache.wgsl"),
                wgpu::include_wgsl!("shaders/attention_paged.wgsl"),
            ),
            KvCachePrecision::F16 => (
                wgpu::include_wgsl!("shaders/reshape_and_cache_f16.wgsl"),
                wgpu::include_wgsl!("shaders/attention_paged_f16.wgsl"),
            ),
        };
        Self {
            embed_lookup: CompiledKernel::new(
                ctx,
                "dec-embed-lookup",
                wgpu::include_wgsl!("shaders/nomic_embed_lookup_varlen.wgsl"),
            ),
            rms_norm: CompiledKernel::new(
                ctx,
                "dec-rms-norm",
                wgpu::include_wgsl!("shaders/rms_norm.wgsl"),
            ),
            residual_rms_norm_fused: CompiledKernel::new(
                ctx,
                "dec-res-rms-fused",
                wgpu::include_wgsl!("shaders/residual_rms_norm_fused.wgsl"),
            ),
            matmul_bias: CompiledKernel::new(
                ctx,
                "dec-matmul-bias",
                select_matmul_shader(ctx, precision),
            ),
            split_qkv_rope: CompiledKernel::new(
                ctx,
                "dec-split-qkv-rope",
                wgpu::include_wgsl!("shaders/split_qkv_rope_varlen.wgsl"),
            ),
            attention_varlen: {
                let (attn_shader, _) = select_varlen_attention_shader_for(ctx, precision, head_dim);
                CompiledKernel::new(ctx, "dec-attn-varlen", attn_shader)
            },
            use_fa2_d64: precision == WeightPrecision::F16Auto
                && ctx.supports_shader_f16
                && matches!(head_dim, 32 | 64),
            reshape_and_cache: CompiledKernel::new(ctx, "dec-reshape-and-cache", reshape_shader),
            attention_paged: CompiledKernel::new(ctx, "dec-attn-paged", paged_shader),
            attention_paged_splitk: (kv_precision == KvCachePrecision::F32).then(|| {
                CompiledKernel::new(
                    ctx,
                    "dec-attn-paged-splitk",
                    wgpu::include_wgsl!("shaders/attention_paged_splitk.wgsl"),
                )
            }),
            attention_paged_splitk_reduce: (kv_precision == KvCachePrecision::F32).then(|| {
                CompiledKernel::new(
                    ctx,
                    "dec-attn-paged-splitk-reduce",
                    wgpu::include_wgsl!("shaders/attention_paged_splitk_reduce.wgsl"),
                )
            }),
            swiglu: CompiledKernel::new(
                ctx,
                "dec-swiglu",
                wgpu::include_wgsl!("shaders/swiglu.wgsl"),
            ),
            argmax_vocab: CompiledKernel::new(
                ctx,
                "dec-argmax-vocab",
                wgpu::include_wgsl!("shaders/argmax_vocab.wgsl"),
            ),
            sample_gumbel: CompiledKernel::new(
                ctx,
                "dec-sample-gumbel",
                wgpu::include_wgsl!("shaders/sample_gumbel.wgsl"),
            ),
            sample_masked: CompiledKernel::new(
                ctx,
                "dec-sample-masked",
                wgpu::include_wgsl!("shaders/sample_masked.wgsl"),
            ),
        }
    }
}

struct LayerKvBuffers {
    k_cache: wgpu::Buffer,
    v_cache: wgpu::Buffer,
}

struct DecoderLayerBindGroups {
    qkv: wgpu::BindGroup,
    split_qkv_rope: wgpu::BindGroup,
    reshape_and_cache: wgpu::BindGroup,
    attn_varlen: wgpu::BindGroup,
    attn_paged: wgpu::BindGroup,
    attn_splitk: Option<wgpu::BindGroup>,
    attn_splitk_reduce: Option<wgpu::BindGroup>,
    attn_o: wgpu::BindGroup,
    attn_res_ffn_norm: wgpu::BindGroup,
    ffn_gate: wgpu::BindGroup,
    ffn_up: wgpu::BindGroup,
    ffn_swiglu: wgpu::BindGroup,
    ffn_down: wgpu::BindGroup,
    ffn_res_next_norm: wgpu::BindGroup,
}

struct PrefillStepRequest<'a> {
    tokens: &'a [u32],
    block_table: &'a [usize],
    trailing_rows: usize,
    emit_lm_head: bool,
    sample_modes: &'a [RowSampleMode],
}

struct PagedSubchunkRequest<'a> {
    tokens: &'a [u32],
    start_pos: usize,
    block_table: &'a [usize],
    emit_lm_head: bool,
    sample_mode: RowSampleMode,
}

#[derive(Debug, Clone)]
pub enum RowSampleMode {
    Argmax,
    GumbelTemp {
        inv_temp: f32,
        seed: u32,
        step: u32,
    },
    Masked {
        allow_bits: Option<Vec<u32>>,
        seen_bits: Option<Vec<u32>>,
        inv_temp: Option<f32>,
        rep_penalty: f32,
        seed: u32,
        step: u32,
    },
    HostLogits,
}

impl RowSampleMode {
    fn from_bool(use_argmax: bool) -> Self {
        if use_argmax {
            Self::Argmax
        } else {
            Self::HostLogits
        }
    }
}

#[derive(Debug, Clone)]
pub enum RowOutput {
    Argmax(u32),
    Logits(Vec<f32>),
}

#[derive(Debug, Clone)]
pub enum BatchSlotFailure {
    OutOfPages(String),
    Fatal(String),
}

impl BatchSlotFailure {
    pub fn message(&self) -> &str {
        match self {
            Self::OutOfPages(msg) | Self::Fatal(msg) => msg,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct KvPoolStats {
    pub used_pages: usize,
    pub total_pages: usize,
    pub cached_prefixes: usize,
}

#[derive(Debug)]
pub struct BatchStepOutcome {
    pub outputs: Vec<(usize, RowOutput)>,
    pub failed: Vec<(usize, BatchSlotFailure)>,
}

#[derive(Debug, Clone)]
pub struct PrefillChunkState {
    pub slot: DecodeActiveSlot,
    pub cursor: usize,
}

#[derive(Debug, Clone)]
pub struct DecodeActiveSlot {
    pub seq_id: u64,
    pub prompt_ids: Vec<u32>,
    pub cur_len: usize,
    pub next_token_pending: Option<u32>,
    pub block_table: Vec<usize>,
}

pub(crate) struct DecoderSessionState {
    alloc: PagedBlockAllocator,
    _kv_caches: Vec<LayerKvBuffers>,
    kv_cache_bytes: u64,
    scratch_bytes: u64,
    prefix_cache: PrefixCache,
    next_seq_id: u64,
    max_seq_len: usize,
    max_blocks: usize,
    max_decode_batch: usize,
    splitk_min_ctx: usize,
    splitk_splits: u32,
    ids_buf: wgpu::Buffer,
    pos_buf: wgpu::Buffer,
    seq_idx_buf: wgpu::Buffer,
    cu_seqlens_buf: wgpu::Buffer,
    slot_mapping_buf: wgpu::Buffer,
    block_table_buf: wgpu::Buffer,
    context_len_buf: wgpu::Buffer,
    norm_buf: wgpu::Buffer,
    last_norm_buf: wgpu::Buffer,
    logits_buf: wgpu::Buffer,
    logits_staging: wgpu::Buffer,
    argmax_ids_buf: wgpu::Buffer,
    argmax_staging: wgpu::Buffer,
    emb_params: wgpu::Buffer,
    ln_params: wgpu::Buffer,
    mm_qkv_params: wgpu::Buffer,
    mm_hh_params: wgpu::Buffer,
    mm_hi_params: wgpu::Buffer,
    mm_ih_params: wgpu::Buffer,
    mm_hv_params: wgpu::Buffer,
    rope_params: wgpu::Buffer,
    reshape_params: wgpu::Buffer,
    attn_varlen_params: wgpu::Buffer,
    attn_paged_params: wgpu::Buffer,
    attn_splitk_params: wgpu::Buffer,
    swiglu_params: wgpu::Buffer,
    argmax_params: wgpu::Buffer,
    sample_row_configs_buf: wgpu::Buffer,
    sample_masked_params: wgpu::Buffer,
    sample_masked_cfg_buf: wgpu::Buffer,
    sample_allow_buf: wgpu::Buffer,
    sample_seen_buf: wgpu::Buffer,
    vocab_bitset_words: usize,
    embed_bg: wgpu::BindGroup,
    init_norm_bg: wgpu::BindGroup,
    layer_bgs: Vec<DecoderLayerBindGroups>,
    lm_head_bg: wgpu::BindGroup,
    argmax_bg: wgpu::BindGroup,
    sample_gumbel_bg: wgpu::BindGroup,
    sample_masked_bg: wgpu::BindGroup,
}

impl DecoderSessionState {
    fn new(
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

    fn empty(ctx: &GpuContext) -> Result<Self, GpuError> {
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

pub struct GpuCausalDecoder {
    config: ModernBertConfig,
    precision: WeightPrecision,
    kv_precision: KvCachePrecision,
    kernels: DecoderKernels,
    word_embeddings: wgpu::Buffer,
    zero_type_embeddings: wgpu::Buffer,
    final_norm_w: wgpu::Buffer,
    lm_head_w: wgpu::Buffer,
    lm_head_b: wgpu::Buffer,
    layers: Vec<GpuModernLayerWeights>,
    session: Mutex<DecoderSessionState>,
}

impl GpuCausalDecoder {
    pub fn from_weights(ctx: &GpuContext, weights: &ModernBertWeights) -> Result<Self, GpuError> {
        Self::from_weights_with_precision(ctx, weights, WeightPrecision::F32)
    }

    pub fn from_weights_with_precision(
        ctx: &GpuContext,
        weights: &ModernBertWeights,
        precision: WeightPrecision,
    ) -> Result<Self, GpuError> {
        let env_cap = std::env::var("EMBEDROUTE_MAX_CONTEXT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_DECODER_MAX_CONTEXT);
        let kv_precision = std::env::var("EMBEDROUTE_KV_CACHE")
            .map(|v| KvCachePrecision::from_label(&v))
            .unwrap_or(KvCachePrecision::F32);
        Self::from_weights_full(ctx, weights, precision, kv_precision, env_cap)
    }

    pub fn from_weights_with_context(
        ctx: &GpuContext,
        weights: &ModernBertWeights,
        precision: WeightPrecision,
        max_context_limit: usize,
    ) -> Result<Self, GpuError> {
        let kv_precision = std::env::var("EMBEDROUTE_KV_CACHE")
            .map(|v| KvCachePrecision::from_label(&v))
            .unwrap_or(KvCachePrecision::F32);
        Self::from_weights_full(ctx, weights, precision, kv_precision, max_context_limit)
    }

    pub fn from_weights_full(
        ctx: &GpuContext,
        weights: &ModernBertWeights,
        precision: WeightPrecision,
        kv_precision: KvCachePrecision,
        max_context_limit: usize,
    ) -> Result<Self, GpuError> {
        weights.config.validate()?;
        if !weights.config.is_causal {
            return Err(CoreError::InvalidConfig(
                "GpuCausalDecoder requires is_causal=true model config".to_string(),
            )
            .into());
        }

        let head_dim = weights.config.hidden_size / weights.config.num_attention_heads;
        let kernels = DecoderKernels::new(ctx, precision, kv_precision, head_dim);
        let h = weights.config.hidden_size;
        let word_embeddings =
            buffer::storage_read_f32(ctx, "dec-word-emb", weights.word_embeddings.as_slice());
        let zeros = vec![0.0_f32; h];
        let zero_type_embeddings = buffer::storage_read_f32(ctx, "dec-type-zero", &zeros);
        let final_norm_w =
            buffer::storage_read_f32(ctx, "dec-final-norm-w", weights.final_norm_w.as_slice());
        let lm_head_tensor = weights.effective_lm_head()?;
        let lm_bias_zeros = Tensor::new(
            vec![0.0_f32; weights.config.vocab_size],
            TensorShape::new(vec![weights.config.vocab_size])?,
        )?;
        let (lm_head_w, lm_head_b, _) = upload_linear_and_bias(
            ctx,
            "dec-lm-head-w",
            "dec-lm-head-b",
            &lm_head_tensor,
            &lm_bias_zeros,
            precision,
        )?;

        let mut layers = Vec::with_capacity(weights.layers.len());
        for (i, l) in weights.layers.iter().enumerate() {
            let (w_qkv_tensor, b_qkv_tensor) =
                concat_qkv_weights(&l.w_q, &l.w_k, &l.w_v, &l.b_q, &l.b_k, &l.b_v)?;
            let (w_qkv, b_qkv, _) = upload_linear_and_bias(
                ctx,
                &format!("dec-l{i}-wqkv"),
                &format!("dec-l{i}-bqkv"),
                &w_qkv_tensor,
                &b_qkv_tensor,
                precision,
            )?;
            let (w_o, b_o, _) = upload_linear_and_bias(
                ctx,
                &format!("dec-l{i}-wo"),
                &format!("dec-l{i}-bo"),
                &l.w_o,
                &l.b_o,
                precision,
            )?;
            let (w_gate, b_gate, _) = upload_linear_and_bias(
                ctx,
                &format!("dec-l{i}-wg"),
                &format!("dec-l{i}-bg"),
                &l.w_gate,
                &l.b_gate,
                precision,
            )?;
            let (w_up, b_up, _) = upload_linear_and_bias(
                ctx,
                &format!("dec-l{i}-wu"),
                &format!("dec-l{i}-bu"),
                &l.w_up,
                &l.b_up,
                precision,
            )?;
            let (w_down, b_down, _) = upload_linear_and_bias(
                ctx,
                &format!("dec-l{i}-wd"),
                &format!("dec-l{i}-bd"),
                &l.w_down,
                &l.b_down,
                precision,
            )?;
            layers.push(GpuModernLayerWeights {
                attn_norm_w: buffer::storage_read_f32(
                    ctx,
                    &format!("dec-l{i}-attn-nw"),
                    l.attn_norm_w.as_slice(),
                ),
                w_qkv,
                b_qkv,
                w_o,
                b_o,
                ffn_norm_w: buffer::storage_read_f32(
                    ctx,
                    &format!("dec-l{i}-ffn-nw"),
                    l.ffn_norm_w.as_slice(),
                ),
                w_gate,
                b_gate,
                w_up,
                b_up,
                w_down,
                b_down,
            });
        }

        let mut decoder = Self {
            config: weights.config.clone(),
            precision,
            kv_precision,
            kernels,
            word_embeddings,
            zero_type_embeddings,
            final_norm_w,
            lm_head_w,
            lm_head_b,
            layers,
            session: Mutex::new(DecoderSessionState::empty(ctx)?),
        };
        let val_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let state_res = DecoderSessionState::new(ctx, &decoder, max_context_limit);
        let oom_err = pollster::block_on(oom_scope.pop());
        let val_err = pollster::block_on(val_scope.pop());
        if let Some(err) = oom_err {
            return Err(GpuError::Allocation(format!(
                "out of VRAM while allocating causal decoder KV/scratch buffers (max_context={max_context_limit}): {err}"
            )));
        }
        if let Some(err) = val_err {
            return Err(GpuError::Allocation(format!(
                "validation error while initializing causal decoder (max_context={max_context_limit}): {err}"
            )));
        }
        let state = state_res?;
        decoder.session = Mutex::new(state);
        Ok(decoder)
    }

    pub fn config(&self) -> &ModernBertConfig {
        &self.config
    }

    pub fn kv_precision(&self) -> KvCachePrecision {
        self.kv_precision
    }

    pub fn cached_prefix_count(&self) -> Result<usize, GpuError> {
        let session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        Ok(session.prefix_cache.len())
    }

    pub fn kv_pool_stats(&self) -> Result<KvPoolStats, GpuError> {
        let session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let total = session.alloc.total_pages();
        let free = session.alloc.free_pages();
        Ok(KvPoolStats {
            used_pages: total.saturating_sub(free),
            total_pages: total,
            cached_prefixes: session.prefix_cache.len(),
        })
    }

    pub fn max_context_len(&self) -> Result<usize, GpuError> {
        let session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        Ok(session.max_seq_len)
    }

    pub fn max_decode_batch(&self) -> Result<usize, GpuError> {
        let session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        Ok(session.max_decode_batch)
    }

    pub fn weight_bytes(&self) -> usize {
        let mut total = [
            &self.word_embeddings,
            &self.zero_type_embeddings,
            &self.final_norm_w,
            &self.lm_head_w,
            &self.lm_head_b,
        ]
        .into_iter()
        .map(wgpu::Buffer::size)
        .fold(0_u64, u64::saturating_add);
        for l in &self.layers {
            total = [
                &l.attn_norm_w,
                &l.w_qkv,
                &l.b_qkv,
                &l.w_o,
                &l.b_o,
                &l.ffn_norm_w,
                &l.w_gate,
                &l.b_gate,
                &l.w_up,
                &l.b_up,
                &l.w_down,
                &l.b_down,
            ]
            .into_iter()
            .map(wgpu::Buffer::size)
            .fold(total, u64::saturating_add);
        }
        usize::try_from(total).unwrap_or(usize::MAX)
    }

    pub fn memory_breakdown(&self) -> GpuMemoryBreakdown {
        let (scratch_bytes, kv_cache_bytes) = self
            .session
            .lock()
            .map(|s| (s.scratch_bytes, s.kv_cache_bytes))
            .unwrap_or((0, 0));
        GpuMemoryBreakdown {
            weight_bytes: self.weight_bytes(),
            scratch_bytes,
            kv_cache_bytes,
        }
    }

    pub fn next_token_logits_gpu(
        &self,
        ctx: &GpuContext,
        prompt_ids: &[u32],
    ) -> Result<Vec<f32>, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.validate_prompt(prompt_ids, s.max_seq_len)?;
        let needed_blocks = prompt_ids.len().div_ceil(KV_PAGE_SIZE);
        s.prefix_cache
            .evict_lru_for_pages(&mut s.alloc, needed_blocks);
        let seq_id = s.next_seq_id;
        s.next_seq_id += 1;
        let table = s.alloc.allocate_for_seq(seq_id, prompt_ids.len())?.to_vec();
        let res = self.run_prefill_step(
            ctx,
            s,
            PrefillStepRequest {
                tokens: prompt_ids,
                block_table: &table,
                trailing_rows: 1,
                emit_lm_head: true,
                sample_modes: &[RowSampleMode::HostLogits],
            },
        );
        s.alloc.free_seq(seq_id);
        match res?.and_then(|mut rows| rows.pop()) {
            Some(RowOutput::Logits(v)) => Ok(v),
            Some(RowOutput::Argmax(_)) | None => {
                Err(CoreError::InvalidConfig("expected logits row from prefill".into()).into())
            }
        }
    }

    pub fn verify_trailing_argmax_gpu(
        &self,
        ctx: &GpuContext,
        tokens: &[u32],
        trailing_count: usize,
    ) -> Result<Vec<u32>, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.validate_prompt(tokens, s.max_seq_len)?;
        if trailing_count == 0
            || trailing_count > tokens.len()
            || trailing_count > s.max_decode_batch
        {
            return Err(CoreError::InvalidConfig(format!(
                "verify_trailing_argmax count {trailing_count} invalid for len {} / batch cap {}",
                tokens.len(),
                s.max_decode_batch
            ))
            .into());
        }
        let needed_blocks = tokens.len().div_ceil(KV_PAGE_SIZE);
        s.prefix_cache
            .evict_lru_for_pages(&mut s.alloc, needed_blocks);
        let seq_id = s.next_seq_id;
        s.next_seq_id += 1;
        let table = s.alloc.allocate_for_seq(seq_id, tokens.len())?.to_vec();
        let argmax_flags = vec![RowSampleMode::Argmax; trailing_count];
        let res = self.run_prefill_step(
            ctx,
            s,
            PrefillStepRequest {
                tokens,
                block_table: &table,
                trailing_rows: trailing_count,
                emit_lm_head: true,
                sample_modes: &argmax_flags,
            },
        );
        s.alloc.free_seq(seq_id);
        let rows = res?.ok_or_else(|| {
            GpuError::from(CoreError::InvalidConfig(
                "expected argmax rows from prefill".into(),
            ))
        })?;
        rows.into_iter()
            .map(|r| match r {
                RowOutput::Argmax(id) => Ok(id),
                RowOutput::Logits(_) => {
                    Err(CoreError::InvalidConfig("expected argmax row".into()).into())
                }
            })
            .collect()
    }

    pub fn generate(
        &self,
        ctx: &GpuContext,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
    ) -> Result<Vec<u32>, GpuError> {
        self.generate_streaming(ctx, prompt_ids, sampling, eos_token_id, |_| true)
    }

    pub fn generate_streaming<F>(
        &self,
        ctx: &GpuContext,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
        on_token: F,
    ) -> Result<Vec<u32>, GpuError>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_streaming_with_mask(
            ctx,
            prompt_ids,
            sampling,
            eos_token_id,
            None,
            None,
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with_mask<F>(
        &self,
        ctx: &GpuContext,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
        vocab_pieces: Option<&[String]>,
        mut json_mask: Option<JsonMaskState>,
        mut on_token: F,
    ) -> Result<Vec<u32>, GpuError>
    where
        F: FnMut(u32) -> bool,
    {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.validate_prompt(prompt_ids, s.max_seq_len)?;

        let use_gpu_argmax = sampling.is_greedy_fast_path() && json_mask.is_none();
        let (mut slot, first_out) = self.begin_slot(ctx, s, prompt_ids, use_gpu_argmax)?;

        let mut seen = prompt_ids.to_vec();
        let mut cur_row_out = first_out;
        let run_result = (|| -> Result<Vec<u32>, GpuError> {
            let mut generated = Vec::new();
            for step in 0..sampling.max_tokens {
                let next_id = pick_next_token(
                    &cur_row_out,
                    sampling,
                    &seen,
                    step,
                    eos_token_id,
                    vocab_pieces,
                    json_mask.as_mut(),
                );
                if Some(next_id) == eos_token_id || slot.cur_len >= s.max_seq_len {
                    break;
                }
                generated.push(next_id);
                seen.push(next_id);
                if !on_token(next_id) || generated.len() >= sampling.max_tokens {
                    break;
                }
                if slot.cur_len + 1 >= s.max_seq_len {
                    break;
                }
                slot.next_token_pending = Some(next_id);
                let outcome = self.step_slots_decode_isolated(
                    ctx,
                    s,
                    std::slice::from_mut(&mut slot),
                    &[RowSampleMode::from_bool(use_gpu_argmax)],
                )?;
                if let Some((_, fail)) = outcome.failed.into_iter().next() {
                    return Err(CoreError::InvalidConfig(fail.message().to_string()).into());
                }
                cur_row_out = outcome
                    .outputs
                    .into_iter()
                    .next()
                    .map(|(_, out)| out)
                    .ok_or_else(|| {
                        GpuError::from(CoreError::InvalidConfig("missing decode output".into()))
                    })?;
            }
            Ok(generated)
        })();

        match run_result {
            Ok(g) => {
                self.finish_slot(s, slot, true);
                Ok(g)
            }
            Err(err) => {
                self.finish_slot(s, slot, false);
                Err(err)
            }
        }
    }

    pub fn generate_batch(
        &self,
        ctx: &GpuContext,
        prompts: &[&[u32]],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
    ) -> Result<Vec<Vec<u32>>, GpuError> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        if prompts.len() > s.max_decode_batch {
            return Err(CoreError::InvalidConfig(format!(
                "generate_batch size {} exceeds max_decode_batch {}",
                prompts.len(),
                s.max_decode_batch
            ))
            .into());
        }
        for p in prompts {
            self.validate_prompt(p, s.max_seq_len)?;
        }

        let use_gpu_argmax = sampling.is_greedy_fast_path();
        let mut active: Vec<Option<DecodeActiveSlot>> = Vec::with_capacity(prompts.len());
        let mut row_outs: Vec<Option<RowOutput>> = Vec::with_capacity(prompts.len());
        let mut generated = vec![Vec::new(); prompts.len()];
        let mut seen_all: Vec<Vec<u32>> = prompts.iter().map(|p| p.to_vec()).collect();

        for p in prompts {
            match self.begin_slot(ctx, s, p, use_gpu_argmax) {
                Ok((slot, out)) => {
                    active.push(Some(slot));
                    row_outs.push(Some(out));
                }
                Err(err) => {
                    for slot in active.into_iter().flatten() {
                        self.finish_slot(s, slot, false);
                    }
                    return Err(err);
                }
            }
        }

        for step in 0..sampling.max_tokens {
            let mut live_indices = Vec::new();
            for (idx, maybe_slot) in active.iter_mut().enumerate() {
                let Some(slot) = maybe_slot.as_mut() else {
                    continue;
                };
                let out_ref = row_outs[idx].as_ref().expect("active slot has output");
                let next_id = pick_next_token(
                    out_ref,
                    sampling,
                    &seen_all[idx],
                    step,
                    eos_token_id,
                    None,
                    None,
                );
                if Some(next_id) == eos_token_id || slot.cur_len >= s.max_seq_len {
                    let done = maybe_slot.take().unwrap();
                    self.finish_slot(s, done, true);
                    continue;
                }
                generated[idx].push(next_id);
                seen_all[idx].push(next_id);
                if generated[idx].len() >= sampling.max_tokens || slot.cur_len + 1 >= s.max_seq_len
                {
                    let done = maybe_slot.take().unwrap();
                    self.finish_slot(s, done, true);
                    continue;
                }
                slot.next_token_pending = Some(next_id);
                live_indices.push(idx);
            }

            if live_indices.is_empty() {
                break;
            }

            let mut batch_slots: Vec<DecodeActiveSlot> = live_indices
                .iter()
                .map(|&idx| active[idx].take().unwrap())
                .collect();
            let argmax_flags = vec![RowSampleMode::from_bool(use_gpu_argmax); batch_slots.len()];
            match self.step_slots_decode_isolated(ctx, s, &mut batch_slots, &argmax_flags) {
                Ok(outcome) => {
                    if let Some((_, fail)) = outcome.failed.into_iter().next() {
                        for slot in batch_slots {
                            self.finish_slot(s, slot, false);
                        }
                        for slot in active.into_iter().flatten() {
                            self.finish_slot(s, slot, false);
                        }
                        return Err(CoreError::InvalidConfig(fail.message().to_string()).into());
                    }
                    let mut out_map: Vec<Option<RowOutput>> =
                        (0..batch_slots.len()).map(|_| None).collect();
                    for (local_idx, out) in outcome.outputs {
                        out_map[local_idx] = Some(out);
                    }
                    for ((idx, slot), maybe_out) in
                        live_indices.into_iter().zip(batch_slots).zip(out_map)
                    {
                        active[idx] = Some(slot);
                        row_outs[idx] = maybe_out;
                    }
                }
                Err(err) => {
                    for slot in batch_slots {
                        self.finish_slot(s, slot, false);
                    }
                    for slot in active.into_iter().flatten() {
                        self.finish_slot(s, slot, false);
                    }
                    return Err(err);
                }
            }
        }

        for slot in active.into_iter().flatten() {
            self.finish_slot(s, slot, true);
        }
        Ok(generated)
    }

    pub fn begin_prefill_chunk_for_scheduler(
        &self,
        prompt_ids: &[u32],
    ) -> Result<PrefillChunkState, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.begin_prefill_chunk_inner(s, prompt_ids)
    }

    pub fn step_prefill_chunk_for_scheduler(
        &self,
        ctx: &GpuContext,
        state: &mut PrefillChunkState,
        chunk_tokens: usize,
        sample_mode: RowSampleMode,
    ) -> Result<Option<RowOutput>, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.step_prefill_chunk_inner(ctx, s, state, chunk_tokens, sample_mode)
    }

    pub fn step_batch_isolated_for_scheduler(
        &self,
        ctx: &GpuContext,
        slots: &mut [DecodeActiveSlot],
        sample_modes: &[RowSampleMode],
    ) -> Result<BatchStepOutcome, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.step_slots_decode_isolated(ctx, s, slots, sample_modes)
    }

    pub fn finish_slot_for_scheduler(
        &self,
        slot: DecodeActiveSlot,
        save_prefix: bool,
    ) -> Result<(), GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.finish_slot(s, slot, save_prefix);
        Ok(())
    }

    fn validate_prompt(&self, prompt_ids: &[u32], max_seq_len: usize) -> Result<(), GpuError> {
        if prompt_ids.is_empty() || prompt_ids.len() > max_seq_len {
            return Err(CoreError::InvalidConfig(format!(
                "prompt length {} outside [1, {}]",
                prompt_ids.len(),
                max_seq_len
            ))
            .into());
        }
        for &tok in prompt_ids {
            if (tok as usize) >= self.config.vocab_size {
                return Err(CoreError::InvalidConfig(format!(
                    "token id {tok} exceeds vocab_size {}",
                    self.config.vocab_size
                ))
                .into());
            }
        }
        Ok(())
    }

    fn begin_prefill_chunk_inner(
        &self,
        s: &mut DecoderSessionState,
        prompt_ids: &[u32],
    ) -> Result<PrefillChunkState, GpuError> {
        self.validate_prompt(prompt_ids, s.max_seq_len)?;
        let seq_id = s.next_seq_id;
        s.next_seq_id += 1;

        let shared_blocks = if let Some((prefix_seq_id, reuse_blocks)) =
            s.prefix_cache.match_longest(prompt_ids, KV_PAGE_SIZE)
        {
            s.alloc.fork_prefix(prefix_seq_id, seq_id, reuse_blocks)?;
            reuse_blocks
        } else {
            0
        };

        let needed_blocks = prompt_ids.len().div_ceil(KV_PAGE_SIZE);
        let extra_blocks = needed_blocks.saturating_sub(shared_blocks);
        if extra_blocks > 0 {
            s.prefix_cache
                .evict_lru_for_pages(&mut s.alloc, extra_blocks);
        }

        let table = match s.alloc.allocate_for_seq(seq_id, prompt_ids.len()) {
            Ok(t) => t.to_vec(),
            Err(err) => {
                s.alloc.free_seq(seq_id);
                return Err(err.into());
            }
        };

        let cursor = shared_blocks * KV_PAGE_SIZE;
        Ok(PrefillChunkState {
            slot: DecodeActiveSlot {
                seq_id,
                prompt_ids: prompt_ids.to_vec(),
                cur_len: cursor,
                next_token_pending: None,
                block_table: table,
            },
            cursor,
        })
    }

    fn step_prefill_chunk_inner(
        &self,
        ctx: &GpuContext,
        s: &mut DecoderSessionState,
        state: &mut PrefillChunkState,
        chunk_tokens: usize,
        sample_mode: RowSampleMode,
    ) -> Result<Option<RowOutput>, GpuError> {
        let total_len = state.slot.prompt_ids.len();
        if state.cursor >= total_len {
            return Err(CoreError::InvalidConfig("prefill chunk already complete".into()).into());
        }
        let budget = chunk_tokens.max(1);
        let out = if state.cursor == 0 {
            let end = budget.min(total_len);
            let is_final = end == total_len;
            let res = self.run_prefill_step(
                ctx,
                s,
                PrefillStepRequest {
                    tokens: &state.slot.prompt_ids[..end],
                    block_table: &state.slot.block_table,
                    trailing_rows: 1,
                    emit_lm_head: is_final,
                    sample_modes: &[sample_mode],
                },
            )?;
            state.cursor = end;
            state.slot.cur_len = end;
            res.and_then(|mut rows| rows.pop())
        } else {
            let sub_limit = budget.min(s.max_decode_batch);
            let end = (state.cursor + sub_limit).min(total_len);
            let is_final = end == total_len;
            let res = self.run_prefill_paged_subchunk(
                ctx,
                s,
                PagedSubchunkRequest {
                    tokens: &state.slot.prompt_ids[state.cursor..end],
                    start_pos: state.cursor,
                    block_table: &state.slot.block_table,
                    emit_lm_head: is_final,
                    sample_mode,
                },
            )?;
            state.cursor = end;
            state.slot.cur_len = end;
            res
        };
        Ok(out)
    }

    fn begin_slot(
        &self,
        ctx: &GpuContext,
        s: &mut DecoderSessionState,
        prompt_ids: &[u32],
        use_gpu_argmax: bool,
    ) -> Result<(DecodeActiveSlot, RowOutput), GpuError> {
        let mut state = self.begin_prefill_chunk_inner(s, prompt_ids)?;
        let chunk_budget = prompt_ids.len().max(1);
        let mode = RowSampleMode::from_bool(use_gpu_argmax);
        loop {
            match self.step_prefill_chunk_inner(ctx, s, &mut state, chunk_budget, mode.clone()) {
                Ok(Some(out)) => return Ok((state.slot, out)),
                Ok(None) => continue,
                Err(err) => {
                    s.alloc.free_seq(state.slot.seq_id);
                    return Err(err);
                }
            }
        }
    }

    fn finish_slot(&self, s: &mut DecoderSessionState, slot: DecodeActiveSlot, save_prefix: bool) {
        if save_prefix {
            let prompt_blocks = slot.prompt_ids.len() / KV_PAGE_SIZE;
            if prompt_blocks > 0 {
                let new_prefix_id = s.next_seq_id;
                s.next_seq_id += 1;
                if s.alloc
                    .fork_prefix(slot.seq_id, new_prefix_id, prompt_blocks)
                    .is_ok()
                {
                    let saved_len = prompt_blocks * KV_PAGE_SIZE;
                    s.prefix_cache.insert_or_replace(
                        &mut s.alloc,
                        slot.prompt_ids[..saved_len].to_vec(),
                        new_prefix_id,
                        KV_PAGE_SIZE,
                    );
                }
            }
        }
        s.alloc.free_seq(slot.seq_id);
    }

    fn step_slots_decode_isolated(
        &self,
        ctx: &GpuContext,
        s: &mut DecoderSessionState,
        slots: &mut [DecodeActiveSlot],
        sample_modes: &[RowSampleMode],
    ) -> Result<BatchStepOutcome, GpuError> {
        if slots.len() != sample_modes.len() {
            return Err(CoreError::InvalidConfig(format!(
                "slot count {} != sample mode count {}",
                slots.len(),
                sample_modes.len()
            ))
            .into());
        }
        let mut healthy_indices = Vec::with_capacity(slots.len());
        let mut healthy_slots = Vec::with_capacity(slots.len());
        let mut healthy_modes = Vec::with_capacity(slots.len());
        let mut failed = Vec::new();

        for (idx, slot) in slots.iter_mut().enumerate() {
            if slot.next_token_pending.is_none() {
                s.alloc.free_seq(slot.seq_id);
                failed.push((
                    idx,
                    BatchSlotFailure::Fatal("missing pending token for decode slot".to_string()),
                ));
                continue;
            }
            let next_len = slot.cur_len + 1;
            if slot.cur_len >= s.max_seq_len {
                s.alloc.free_seq(slot.seq_id);
                failed.push((
                    idx,
                    BatchSlotFailure::Fatal(format!("slot exceeded max_seq_len {}", s.max_seq_len)),
                ));
                continue;
            }
            let needed_blocks = next_len.div_ceil(KV_PAGE_SIZE);
            if needed_blocks > slot.block_table.len() {
                let delta = needed_blocks - slot.block_table.len();
                s.prefix_cache.evict_lru_for_pages(&mut s.alloc, delta);
                if s.alloc.free_pages() < delta {
                    s.alloc.free_seq(slot.seq_id);
                    failed.push((
                        idx,
                        BatchSlotFailure::OutOfPages(format!(
                            "KV pool exhausted: need {delta} pages, {} free",
                            s.alloc.free_pages()
                        )),
                    ));
                    continue;
                }
                match s.alloc.allocate_for_seq(slot.seq_id, next_len) {
                    Ok(t) => slot.block_table = t.to_vec(),
                    Err(err) => {
                        s.alloc.free_seq(slot.seq_id);
                        failed.push((idx, BatchSlotFailure::OutOfPages(err.to_string())));
                        continue;
                    }
                }
            }
            if slot.cur_len / KV_PAGE_SIZE >= slot.block_table.len() {
                s.alloc.free_seq(slot.seq_id);
                failed.push((
                    idx,
                    BatchSlotFailure::Fatal("slot block table out of bounds".to_string()),
                ));
                continue;
            }
            healthy_indices.push(idx);
            healthy_slots.push(slot.clone());
            healthy_modes.push(sample_modes[idx].clone());
        }

        if healthy_slots.is_empty() {
            return Ok(BatchStepOutcome {
                outputs: Vec::new(),
                failed,
            });
        }

        let rows = self.dispatch_batched_decode_raw(ctx, s, &mut healthy_slots, &healthy_modes)?;
        let mut outputs = Vec::with_capacity(rows.len());
        for (idx, row_out) in healthy_indices.into_iter().zip(rows) {
            slots[idx].cur_len += 1;
            slots[idx].next_token_pending = None;
            outputs.push((idx, row_out));
        }
        Ok(BatchStepOutcome { outputs, failed })
    }

    fn run_prefill_step(
        &self,
        ctx: &GpuContext,
        session: &mut DecoderSessionState,
        req: PrefillStepRequest<'_>,
    ) -> Result<Option<Vec<RowOutput>>, GpuError> {
        let PrefillStepRequest {
            tokens,
            block_table,
            trailing_rows,
            emit_lm_head,
            sample_modes,
        } = req;
        let num_tokens_usize = tokens.len();
        let trailing = trailing_rows.clamp(1, num_tokens_usize.min(session.max_decode_batch));
        let positions: Vec<u32> = (0..num_tokens_usize).map(|i| i as u32).collect();
        let slots: Vec<u32> = (0..num_tokens_usize)
            .map(|p| {
                let phys_blk = block_table[p / KV_PAGE_SIZE];
                (phys_blk * KV_PAGE_SIZE + (p % KV_PAGE_SIZE)) as u32
            })
            .collect();
        let seq_idx = vec![0_u32; num_tokens_usize];
        let cu_seqlens = [0_u32, num_tokens_usize as u32];

        ctx.queue
            .write_buffer(&session.ids_buf, 0, bytemuck::cast_slice(tokens));
        ctx.queue
            .write_buffer(&session.pos_buf, 0, bytemuck::cast_slice(&positions));
        ctx.queue
            .write_buffer(&session.slot_mapping_buf, 0, bytemuck::cast_slice(&slots));
        ctx.queue
            .write_buffer(&session.seq_idx_buf, 0, bytemuck::cast_slice(&seq_idx));
        ctx.queue.write_buffer(
            &session.cu_seqlens_buf,
            0,
            bytemuck::cast_slice(&cu_seqlens),
        );

        self.write_common_uniforms(ctx, session, num_tokens_usize, trailing);
        ctx.queue.write_buffer(
            &session.attn_varlen_params,
            0,
            bytemuck::bytes_of(&AttentionParams {
                seq_len: num_tokens_usize as u32,
                hidden_size: self.config.hidden_size as u32,
                num_heads: self.config.num_attention_heads as u32,
                head_dim: (self.config.hidden_size / self.config.num_attention_heads) as u32,
                is_causal: 1,
                num_kv_heads: self.config.effective_kv_heads() as u32,
                kv_hidden: (self.config.effective_kv_heads()
                    * (self.config.hidden_size / self.config.num_attention_heads))
                    as u32,
                _pad2: 0,
            }),
        );

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dec-prefill"),
            });
        self.encode_transformer_stack(&mut encoder, session, num_tokens_usize, 1, true, false);

        if !emit_lm_head {
            ctx.queue.submit(Some(encoder.finish()));
            return Ok(None);
        }

        let row_bytes = (self.config.hidden_size * 4) as u64;
        let start_offset = ((num_tokens_usize - trailing) * self.config.hidden_size * 4) as u64;
        encoder.copy_buffer_to_buffer(
            &session.norm_buf,
            start_offset,
            &session.last_norm_buf,
            0,
            row_bytes * trailing as u64,
        );
        self.encode_lm_head_and_readback_selective(ctx, session, encoder, trailing, sample_modes)
            .map(Some)
    }

    fn run_prefill_paged_subchunk(
        &self,
        ctx: &GpuContext,
        session: &mut DecoderSessionState,
        req: PagedSubchunkRequest<'_>,
    ) -> Result<Option<RowOutput>, GpuError> {
        let PagedSubchunkRequest {
            tokens,
            start_pos,
            block_table,
            emit_lm_head,
            sample_mode,
        } = req;
        let sub_len = tokens.len();
        if sub_len == 0 || sub_len > session.max_decode_batch {
            return Err(CoreError::InvalidConfig(format!(
                "paged prefill subchunk len {sub_len} outside [1, {}]",
                session.max_decode_batch
            ))
            .into());
        }
        let mut positions = Vec::with_capacity(sub_len);
        let mut kv_slots = Vec::with_capacity(sub_len);
        let mut context_lens = Vec::with_capacity(sub_len);
        let mut bt_padded = vec![0_u32; sub_len * session.max_blocks];
        for i in 0..sub_len {
            let pos = start_pos + i;
            let phys_blk = block_table[pos / KV_PAGE_SIZE];
            positions.push(pos as u32);
            kv_slots.push((phys_blk * KV_PAGE_SIZE + (pos % KV_PAGE_SIZE)) as u32);
            context_lens.push((pos + 1) as u32);
            for (col, &pblk) in block_table.iter().enumerate() {
                bt_padded[i * session.max_blocks + col] = pblk as u32;
            }
        }

        ctx.queue
            .write_buffer(&session.ids_buf, 0, bytemuck::cast_slice(tokens));
        ctx.queue
            .write_buffer(&session.pos_buf, 0, bytemuck::cast_slice(&positions));
        ctx.queue.write_buffer(
            &session.slot_mapping_buf,
            0,
            bytemuck::cast_slice(&kv_slots),
        );
        ctx.queue.write_buffer(
            &session.block_table_buf,
            0,
            bytemuck::cast_slice(&bt_padded),
        );
        ctx.queue.write_buffer(
            &session.context_len_buf,
            0,
            bytemuck::cast_slice(&context_lens),
        );

        let heads = self.config.num_attention_heads as u32;
        let kv_heads = self.config.effective_kv_heads() as u32;
        let head_dim = (self.config.hidden_size / self.config.num_attention_heads) as u32;
        self.write_common_uniforms(ctx, session, sub_len, 1);
        ctx.queue.write_buffer(
            &session.attn_paged_params,
            0,
            bytemuck::bytes_of(&PagedAttentionParams {
                num_heads: heads,
                head_dim,
                max_blocks_per_seq: session.max_blocks as u32,
                page_size: KV_PAGE_SIZE as u32,
                num_kv_heads: kv_heads,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
        );

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dec-prefill-chunk"),
            });
        self.encode_transformer_stack(&mut encoder, session, sub_len, sub_len, false, false);

        if !emit_lm_head {
            ctx.queue.submit(Some(encoder.finish()));
            return Ok(None);
        }

        let row_bytes = (self.config.hidden_size * 4) as u64;
        let last_offset = ((sub_len - 1) * self.config.hidden_size * 4) as u64;
        encoder.copy_buffer_to_buffer(
            &session.norm_buf,
            last_offset,
            &session.last_norm_buf,
            0,
            row_bytes,
        );
        let mut rows =
            self.encode_lm_head_and_readback_selective(ctx, session, encoder, 1, &[sample_mode])?;
        Ok(rows.pop())
    }

    fn dispatch_batched_decode_raw(
        &self,
        ctx: &GpuContext,
        session: &mut DecoderSessionState,
        slots_data: &mut [DecodeActiveSlot],
        sample_modes: &[RowSampleMode],
    ) -> Result<Vec<RowOutput>, GpuError> {
        let batch_size = slots_data.len();
        let mut tokens = Vec::with_capacity(batch_size);
        let mut positions = Vec::with_capacity(batch_size);
        let mut kv_slots = Vec::with_capacity(batch_size);
        let mut context_lens = Vec::with_capacity(batch_size);
        let mut bt_padded = vec![0_u32; batch_size * session.max_blocks];

        for (b, slot) in slots_data.iter().enumerate() {
            let tok = slot
                .next_token_pending
                .ok_or_else(|| GpuError::from(CoreError::InvalidConfig("missing token".into())))?;
            let pos = slot.cur_len;
            let phys_blk = slot.block_table[pos / KV_PAGE_SIZE];
            tokens.push(tok);
            positions.push(pos as u32);
            kv_slots.push((phys_blk * KV_PAGE_SIZE + (pos % KV_PAGE_SIZE)) as u32);
            context_lens.push((pos + 1) as u32);
            for (col, &pblk) in slot.block_table.iter().enumerate() {
                bt_padded[b * session.max_blocks + col] = pblk as u32;
            }
        }

        ctx.queue
            .write_buffer(&session.ids_buf, 0, bytemuck::cast_slice(&tokens));
        ctx.queue
            .write_buffer(&session.pos_buf, 0, bytemuck::cast_slice(&positions));
        ctx.queue.write_buffer(
            &session.slot_mapping_buf,
            0,
            bytemuck::cast_slice(&kv_slots),
        );
        ctx.queue.write_buffer(
            &session.block_table_buf,
            0,
            bytemuck::cast_slice(&bt_padded),
        );
        ctx.queue.write_buffer(
            &session.context_len_buf,
            0,
            bytemuck::cast_slice(&context_lens),
        );

        let heads = self.config.num_attention_heads as u32;
        let kv_heads = self.config.effective_kv_heads() as u32;
        let head_dim = (self.config.hidden_size / self.config.num_attention_heads) as u32;

        self.write_common_uniforms(ctx, session, batch_size, batch_size);
        ctx.queue.write_buffer(
            &session.attn_paged_params,
            0,
            bytemuck::bytes_of(&PagedAttentionParams {
                num_heads: heads,
                head_dim,
                max_blocks_per_seq: session.max_blocks as u32,
                page_size: KV_PAGE_SIZE as u32,
                num_kv_heads: kv_heads,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
        );

        let max_ctx_in_batch = context_lens.iter().copied().max().unwrap_or(0) as usize;
        let use_splitk = self.kv_precision == KvCachePrecision::F32
            && session.splitk_splits > 1
            && max_ctx_in_batch >= session.splitk_min_ctx;
        if use_splitk {
            ctx.queue.write_buffer(
                &session.attn_splitk_params,
                0,
                bytemuck::bytes_of(&PagedAttentionParams {
                    num_heads: heads,
                    head_dim,
                    max_blocks_per_seq: session.max_blocks as u32,
                    page_size: KV_PAGE_SIZE as u32,
                    num_kv_heads: kv_heads,
                    _pad0: session.splitk_splits,
                    _pad1: 0,
                    _pad2: 0,
                }),
            );
        }

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dec-batch-step"),
            });
        self.encode_transformer_stack(
            &mut encoder,
            session,
            batch_size,
            batch_size,
            false,
            use_splitk,
        );

        let batch_hidden_bytes = (batch_size * self.config.hidden_size * 4) as u64;
        encoder.copy_buffer_to_buffer(
            &session.norm_buf,
            0,
            &session.last_norm_buf,
            0,
            batch_hidden_bytes,
        );
        self.encode_lm_head_and_readback_selective(ctx, session, encoder, batch_size, sample_modes)
    }

    fn write_common_uniforms(
        &self,
        ctx: &GpuContext,
        session: &DecoderSessionState,
        num_tokens_usize: usize,
        lm_rows_usize: usize,
    ) {
        let num_tokens = num_tokens_usize as u32;
        let lm_rows = lm_rows_usize as u32;
        let hidden = self.config.hidden_size as u32;
        let inter = self.config.intermediate_size as u32;
        let vocab = self.config.vocab_size as u32;
        let heads = self.config.num_attention_heads as u32;
        let kv_heads = self.config.effective_kv_heads() as u32;
        let head_dim = hidden / heads;
        let kv_hidden = kv_heads * head_dim;
        let qkv_hidden = hidden + 2 * kv_hidden;
        ctx.queue.write_buffer(
            &session.emb_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: num_tokens,
                b: hidden,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        ctx.queue.write_buffer(
            &session.ln_params,
            0,
            bytemuck::bytes_of(&LayerNormParams {
                rows: num_tokens,
                cols: hidden,
                eps: self.config.norm_eps,
                _pad: 0,
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_qkv_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: qkv_hidden,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(qkv_hidden, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_hh_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: hidden,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(hidden, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_hi_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: inter,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(inter, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_ih_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: hidden,
                k: inter,
                n_pairs: self.precision.matmul_n_pairs(hidden, inter),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_hv_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: lm_rows,
                n: vocab,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(vocab, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &session.rope_params,
            0,
            bytemuck::bytes_of(&RopeParams {
                seq_len: num_tokens,
                hidden_size: hidden,
                head_dim,
                base_theta: self.config.rope_theta,
                kv_hidden,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
        );
        ctx.queue.write_buffer(
            &session.reshape_params,
            0,
            bytemuck::bytes_of(&ReshapeAndCacheParams {
                num_tokens,
                num_kv_heads: kv_heads,
                head_dim,
                page_size: KV_PAGE_SIZE as u32,
            }),
        );
        ctx.queue.write_buffer(
            &session.swiglu_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: num_tokens * inter,
                b: 0,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        ctx.queue.write_buffer(
            &session.argmax_params,
            0,
            bytemuck::bytes_of(&ArgmaxParams {
                rows: lm_rows,
                cols: vocab,
                _pad0: 0,
                _pad1: 0,
            }),
        );
    }

    fn encode_transformer_stack(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        session: &DecoderSessionState,
        num_tokens_usize: usize,
        batch_size_usize: usize,
        is_prefill: bool,
        use_splitk: bool,
    ) {
        let num_tokens = num_tokens_usize as u32;
        let batch_size = batch_size_usize as u32;
        let hidden = self.config.hidden_size as u32;
        let inter = self.config.intermediate_size as u32;
        let heads = self.config.num_attention_heads as u32;
        let kv_heads = self.config.effective_kv_heads() as u32;
        let head_dim = hidden / heads;
        let kv_hidden = kv_heads * head_dim;
        let qkv_hidden = hidden + 2 * kv_hidden;

        let wg_emb = [hidden.div_ceil(WG_64), num_tokens, 1];
        let wg_i = [(num_tokens * inter).div_ceil(WG_64).min(MAX_WG_1D), 1, 1];
        let wg_split_rope = [(hidden / 2).div_ceil(WG_64), num_tokens, 1];
        let reshape_items = match self.kv_precision {
            KvCachePrecision::F32 => num_tokens * kv_hidden,
            KvCachePrecision::F16 => num_tokens * kv_heads * (head_dim / 2),
        };
        let wg_reshape = [reshape_items.div_ceil(WG_64), 1, 1];
        let wg_mm_qkv = self.precision.matmul_workgroups(qkv_hidden, num_tokens);
        let wg_mm_hh = self.precision.matmul_workgroups(hidden, num_tokens);
        let wg_mm_hi = self.precision.matmul_workgroups(inter, num_tokens);
        let wg_mm_ih = self.precision.matmul_workgroups(hidden, num_tokens);

        self.kernels
            .embed_lookup
            .encode_bound(encoder, "dec-embed", &session.embed_bg, wg_emb);
        self.kernels.rms_norm.encode_bound(
            encoder,
            "dec-init-norm",
            &session.init_norm_bg,
            [num_tokens, 1, 1],
        );

        for bgs in &session.layer_bgs {
            self.kernels
                .matmul_bias
                .encode_bound(encoder, "dec-qkv", &bgs.qkv, wg_mm_qkv);
            self.kernels.split_qkv_rope.encode_bound(
                encoder,
                "dec-split-qkv-rope",
                &bgs.split_qkv_rope,
                wg_split_rope,
            );
            self.kernels.reshape_and_cache.encode_bound(
                encoder,
                "dec-reshape-cache",
                &bgs.reshape_and_cache,
                wg_reshape,
            );
            if is_prefill {
                self.kernels.attention_varlen.encode_bound(
                    encoder,
                    "dec-attn-varlen",
                    &bgs.attn_varlen,
                    varlen_attention_workgroups(self.kernels.use_fa2_d64, num_tokens, heads),
                );
            } else if use_splitk
                && let (Some(sk_k), Some(sk_r), Some(sk_bg), Some(skr_bg)) = (
                    self.kernels.attention_paged_splitk.as_ref(),
                    self.kernels.attention_paged_splitk_reduce.as_ref(),
                    bgs.attn_splitk.as_ref(),
                    bgs.attn_splitk_reduce.as_ref(),
                )
            {
                sk_k.encode_bound(
                    encoder,
                    "dec-attn-splitk",
                    sk_bg,
                    [batch_size, heads, session.splitk_splits],
                );
                sk_r.encode_bound(
                    encoder,
                    "dec-attn-splitk-reduce",
                    skr_bg,
                    [batch_size, heads, 1],
                );
            } else {
                self.kernels.attention_paged.encode_bound(
                    encoder,
                    "dec-attn-paged",
                    &bgs.attn_paged,
                    [batch_size, heads, 1],
                );
            }
            self.kernels
                .matmul_bias
                .encode_bound(encoder, "dec-attn-o", &bgs.attn_o, wg_mm_hh);
            self.kernels.residual_rms_norm_fused.encode_bound(
                encoder,
                "dec-attn-res-ffn-norm",
                &bgs.attn_res_ffn_norm,
                [num_tokens, 1, 1],
            );
            self.kernels
                .matmul_bias
                .encode_bound(encoder, "dec-ffn-gate", &bgs.ffn_gate, wg_mm_hi);
            self.kernels
                .matmul_bias
                .encode_bound(encoder, "dec-ffn-up", &bgs.ffn_up, wg_mm_hi);
            self.kernels
                .swiglu
                .encode_bound(encoder, "dec-swiglu", &bgs.ffn_swiglu, wg_i);
            self.kernels
                .matmul_bias
                .encode_bound(encoder, "dec-ffn-down", &bgs.ffn_down, wg_mm_ih);
            self.kernels.residual_rms_norm_fused.encode_bound(
                encoder,
                "dec-ffn-res-next-norm",
                &bgs.ffn_res_next_norm,
                [num_tokens, 1, 1],
            );
        }
    }

    fn encode_lm_head_and_readback_selective(
        &self,
        ctx: &GpuContext,
        session: &DecoderSessionState,
        mut encoder: wgpu::CommandEncoder,
        lm_rows: usize,
        sample_modes: &[RowSampleMode],
    ) -> Result<Vec<RowOutput>, GpuError> {
        if sample_modes.len() != lm_rows {
            return Err(CoreError::InvalidConfig(format!(
                "sample mode len {} != lm_rows {lm_rows}",
                sample_modes.len()
            ))
            .into());
        }
        let vocab = self.config.vocab_size as u32;
        let wg_mm_hv = self.precision.matmul_workgroups(vocab, lm_rows as u32);
        self.kernels.matmul_bias.encode_bound(
            &mut encoder,
            "dec-lm-head",
            &session.lm_head_bg,
            wg_mm_hv,
        );
        let any_argmax = sample_modes
            .iter()
            .any(|m| matches!(m, RowSampleMode::Argmax));
        let any_gumbel = sample_modes
            .iter()
            .any(|m| matches!(m, RowSampleMode::GumbelTemp { .. }));
        let any_masked = sample_modes
            .iter()
            .any(|m| matches!(m, RowSampleMode::Masked { .. }));
        let any_device_id = any_argmax || any_gumbel || any_masked;

        if any_argmax {
            self.kernels.argmax_vocab.encode_bound(
                &mut encoder,
                "dec-argmax",
                &session.argmax_bg,
                [lm_rows as u32, 1, 1],
            );
        }
        if any_gumbel {
            let cfgs: Vec<RowSampleConfig> = sample_modes
                .iter()
                .map(|m| match *m {
                    RowSampleMode::GumbelTemp {
                        inv_temp,
                        seed,
                        step,
                    } => RowSampleConfig {
                        seed,
                        step,
                        inv_temp,
                        enabled: 1,
                    },
                    RowSampleMode::Argmax
                    | RowSampleMode::Masked { .. }
                    | RowSampleMode::HostLogits => RowSampleConfig {
                        seed: 0,
                        step: 0,
                        inv_temp: 1.0,
                        enabled: 0,
                    },
                })
                .collect();
            ctx.queue.write_buffer(
                &session.sample_row_configs_buf,
                0,
                bytemuck::cast_slice(&cfgs),
            );
            self.kernels.sample_gumbel.encode_bound(
                &mut encoder,
                "dec-sample-gumbel",
                &session.sample_gumbel_bg,
                [lm_rows as u32, 1, 1],
            );
        }
        if any_masked {
            let bw = session.vocab_bitset_words;
            ctx.queue.write_buffer(
                &session.sample_masked_params,
                0,
                bytemuck::bytes_of(&SampleMaskedParams {
                    rows: lm_rows as u32,
                    cols: vocab,
                    bitset_words: bw as u32,
                    _pad0: 0,
                }),
            );
            let mut m_cfgs = Vec::with_capacity(lm_rows);
            for (row, mode) in sample_modes.iter().enumerate() {
                if let RowSampleMode::Masked {
                    allow_bits,
                    seen_bits,
                    inv_temp,
                    rep_penalty,
                    seed,
                    step,
                } = mode
                {
                    let mut flags = 8_u32;
                    if let Some(ab) = allow_bits {
                        if ab.len() != bw {
                            return Err(CoreError::InvalidConfig(format!(
                                "allow_bits len {} != expected {bw}",
                                ab.len()
                            ))
                            .into());
                        }
                        ctx.queue.write_buffer(
                            &session.sample_allow_buf,
                            (row * bw * 4) as u64,
                            bytemuck::cast_slice(ab),
                        );
                        flags |= 1;
                    }
                    if let Some(sb) = seen_bits {
                        if sb.len() != bw {
                            return Err(CoreError::InvalidConfig(format!(
                                "seen_bits len {} != expected {bw}",
                                sb.len()
                            ))
                            .into());
                        }
                        if *rep_penalty > 1.0 {
                            ctx.queue.write_buffer(
                                &session.sample_seen_buf,
                                (row * bw * 4) as u64,
                                bytemuck::cast_slice(sb),
                            );
                            flags |= 2;
                        }
                    }
                    let eff_inv_temp = match inv_temp {
                        Some(t) => {
                            flags |= 4;
                            *t
                        }
                        None => 1.0,
                    };
                    m_cfgs.push(RowMaskedConfig {
                        seed: *seed,
                        step: *step,
                        inv_temp: eff_inv_temp,
                        rep_penalty: *rep_penalty,
                        flags,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    });
                } else {
                    m_cfgs.push(RowMaskedConfig {
                        seed: 0,
                        step: 0,
                        inv_temp: 1.0,
                        rep_penalty: 1.0,
                        flags: 0,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    });
                }
            }
            ctx.queue.write_buffer(
                &session.sample_masked_cfg_buf,
                0,
                bytemuck::cast_slice(&m_cfgs),
            );
            self.kernels.sample_masked.encode_bound(
                &mut encoder,
                "dec-sample-masked",
                &session.sample_masked_bg,
                [lm_rows as u32, 1, 1],
            );
        }
        if any_device_id {
            let bytes = (lm_rows * 4) as u64;
            encoder.copy_buffer_to_buffer(
                &session.argmax_ids_buf,
                0,
                &session.argmax_staging,
                0,
                bytes,
            );
        }

        let row_bytes = (self.config.vocab_size * 4) as u64;
        let host_rows: Vec<usize> = sample_modes
            .iter()
            .enumerate()
            .filter_map(|(idx, m)| matches!(m, RowSampleMode::HostLogits).then_some(idx))
            .collect();

        if host_rows.len() == lm_rows {
            encoder.copy_buffer_to_buffer(
                &session.logits_buf,
                0,
                &session.logits_staging,
                0,
                lm_rows as u64 * row_bytes,
            );
        } else {
            for (packed_idx, &row) in host_rows.iter().enumerate() {
                encoder.copy_buffer_to_buffer(
                    &session.logits_buf,
                    row as u64 * row_bytes,
                    &session.logits_staging,
                    packed_idx as u64 * row_bytes,
                    row_bytes,
                );
            }
        }

        ctx.queue.submit(Some(encoder.finish()));

        let device_ids = if any_device_id {
            buffer::map_readback_u32_range(ctx, &session.argmax_staging, (lm_rows * 4) as u64)?
        } else {
            Vec::new()
        };
        let packed_logits = if host_rows.is_empty() {
            Vec::new()
        } else {
            buffer::map_readback_f32_range(
                ctx,
                &session.logits_staging,
                host_rows.len() as u64 * row_bytes,
            )?
        };

        let mut packed_cursor = 0usize;
        let mut out = Vec::with_capacity(lm_rows);
        for (row, mode) in sample_modes.iter().enumerate() {
            match mode {
                RowSampleMode::Argmax
                | RowSampleMode::GumbelTemp { .. }
                | RowSampleMode::Masked { .. } => {
                    out.push(RowOutput::Argmax(device_ids[row]));
                }
                RowSampleMode::HostLogits => {
                    let start = packed_cursor * self.config.vocab_size;
                    let end = start + self.config.vocab_size;
                    out.push(RowOutput::Logits(packed_logits[start..end].to_vec()));
                    packed_cursor += 1;
                }
            }
        }
        Ok(out)
    }
}

fn pick_next_token(
    out: &RowOutput,
    sampling: SamplingParams,
    seen_tokens: &[u32],
    step: usize,
    eos_token_id: Option<u32>,
    vocab_pieces: Option<&[String]>,
    json_mask: Option<&mut JsonMaskState>,
) -> u32 {
    match out {
        RowOutput::Argmax(id) => *id,
        RowOutput::Logits(row_logits) => {
            if let (Some(mask), Some(pieces)) = (json_mask, vocab_pieces) {
                let tok = mask.select_next_token(row_logits, pieces, eos_token_id, sampling, step);
                if Some(tok) != eos_token_id
                    && let Some(piece) = pieces.get(tok as usize)
                {
                    mask.feed_str(piece);
                }
                tok
            } else {
                sample_next_token_with_history(row_logits, sampling, seen_tokens, step)
            }
        }
    }
}

fn buffer_dummy_bg(ctx: &GpuContext) -> wgpu::BindGroup {
    let layout = ctx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dec-dummy-layout"),
            entries: &[],
        });
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dec-dummy-bg"),
        layout: &layout,
        entries: &[],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use embedroute_core::{ModernBertLayerWeights, PoolingStrategy};

    fn zeros(dims: &[usize]) -> Tensor {
        Tensor::zeros(TensorShape::new(dims.to_vec()).unwrap())
    }

    fn sample_causal_weights(max_seq_len: usize) -> ModernBertWeights {
        let h = 16;
        let kv_heads = 2;
        let heads = 4;
        let head_dim = h / heads;
        let kv_h = kv_heads * head_dim;
        let inter = 32;
        let det = |dims: &[usize], seed: f32| -> Tensor {
            let n: usize = dims.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.173 + seed).sin()) * 0.15)
                .collect();
            Tensor::new(data, TensorShape::new(dims.to_vec()).unwrap()).unwrap()
        };
        ModernBertWeights {
            config: ModernBertConfig {
                vocab_size: 32,
                hidden_size: h,
                num_hidden_layers: 2,
                num_attention_heads: heads,
                num_kv_heads: kv_heads,
                intermediate_size: inter,
                max_seq_len,
                norm_eps: 1e-5,
                rope_theta: 10_000.0,
                pooling: PoolingStrategy::LastToken,
                is_causal: true,
            },
            word_embeddings: det(&[32, h], 0.1),
            final_norm_w: Tensor::new(vec![1.0; h], TensorShape::new(vec![h]).unwrap()).unwrap(),
            lm_head_w: None,
            layers: (0..2)
                .map(|li| {
                    let s = (li + 1) as f32;
                    ModernBertLayerWeights {
                        attn_norm_w: Tensor::new(vec![1.0; h], TensorShape::new(vec![h]).unwrap())
                            .unwrap(),
                        w_q: det(&[h, h], s + 0.2),
                        b_q: zeros(&[h]),
                        w_k: det(&[h, kv_h], s + 0.3),
                        b_k: zeros(&[kv_h]),
                        w_v: det(&[h, kv_h], s + 0.4),
                        b_v: zeros(&[kv_h]),
                        w_o: det(&[h, h], s + 0.5),
                        b_o: zeros(&[h]),
                        ffn_norm_w: Tensor::new(vec![1.0; h], TensorShape::new(vec![h]).unwrap())
                            .unwrap(),
                        w_gate: det(&[h, inter], s + 0.6),
                        b_gate: zeros(&[inter]),
                        w_up: det(&[h, inter], s + 0.7),
                        b_up: zeros(&[inter]),
                        w_down: det(&[inter, h], s + 0.8),
                        b_down: zeros(&[h]),
                    }
                })
                .collect(),
        }
    }

    #[test]
    fn chunked_prefill_matches_single_shot_logits() {
        let weights = sample_causal_weights(32);
        let ctx = GpuContext::new().expect("GPU context required");
        let decoder = GpuCausalDecoder::from_weights(&ctx, &weights).expect("decoder init");
        let prompt = vec![1_u32, 4, 7, 11, 15, 2, 9, 13, 18, 5, 8];

        let expected = decoder.next_token_logits_gpu(&ctx, &prompt).unwrap();
        let mut state = decoder.begin_prefill_chunk_for_scheduler(&prompt).unwrap();
        let mut got = None;
        while got.is_none() {
            got = decoder
                .step_prefill_chunk_for_scheduler(&ctx, &mut state, 4, RowSampleMode::HostLogits)
                .unwrap();
        }
        let Some(RowOutput::Logits(actual)) = got else {
            panic!("expected logits from final chunk");
        };
        assert_eq!(actual.len(), expected.len());
        let max_diff = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff <= 1e-4, "chunked prefill max_diff={max_diff}");
        decoder
            .finish_slot_for_scheduler(state.slot, false)
            .unwrap();
    }

    #[test]
    fn mixed_argmax_and_isolated_slot_failure_preserve_healthy_slots() {
        let weights = sample_causal_weights(32);
        let ctx = GpuContext::new().expect("GPU context required");
        let decoder = GpuCausalDecoder::from_weights(&ctx, &weights).expect("decoder init");

        let mut s0 = decoder
            .begin_prefill_chunk_for_scheduler(&[1, 2, 3])
            .unwrap();
        let mut s1 = decoder
            .begin_prefill_chunk_for_scheduler(&[4, 5, 6])
            .unwrap();
        let mut s2 = decoder
            .begin_prefill_chunk_for_scheduler(&[7, 8, 9])
            .unwrap();
        let _ = decoder
            .step_prefill_chunk_for_scheduler(&ctx, &mut s0, 16, RowSampleMode::Argmax)
            .unwrap()
            .unwrap();
        let _ = decoder
            .step_prefill_chunk_for_scheduler(&ctx, &mut s1, 16, RowSampleMode::HostLogits)
            .unwrap()
            .unwrap();
        let _ = decoder
            .step_prefill_chunk_for_scheduler(&ctx, &mut s2, 16, RowSampleMode::Argmax)
            .unwrap()
            .unwrap();

        s0.slot.next_token_pending = Some(10);
        s1.slot.next_token_pending = Some(11);
        s2.slot.next_token_pending = None;

        let mut slots = vec![s0.slot, s1.slot, s2.slot];
        let outcome = decoder
            .step_batch_isolated_for_scheduler(
                &ctx,
                &mut slots,
                &[
                    RowSampleMode::Argmax,
                    RowSampleMode::HostLogits,
                    RowSampleMode::Argmax,
                ],
            )
            .unwrap();

        assert_eq!(outcome.failed.len(), 1);
        assert_eq!(outcome.failed[0].0, 2);
        assert_eq!(outcome.outputs.len(), 2);
        assert!(matches!(outcome.outputs[0], (0, RowOutput::Argmax(_))));
        match &outcome.outputs[1] {
            (1, RowOutput::Logits(v)) => assert_eq!(v.len(), weights.config.vocab_size),
            other => panic!("expected logits for slot 1, got {other:?}"),
        }
        decoder
            .finish_slot_for_scheduler(slots[0].clone(), false)
            .unwrap();
        decoder
            .finish_slot_for_scheduler(slots[1].clone(), false)
            .unwrap();
    }

    #[test]
    fn splitk_paged_decode_and_gumbel_sampling_match_expected() {
        let weights = sample_causal_weights(32);
        let ctx = GpuContext::new().expect("GPU context required");
        let decoder = GpuCausalDecoder::from_weights(&ctx, &weights).expect("decoder init");

        let prompt: Vec<u32> = (0..18).map(|i| (i % 30) as u32).collect();
        let mut s_std = decoder.begin_prefill_chunk_for_scheduler(&prompt).unwrap();
        let _ = decoder
            .step_prefill_chunk_for_scheduler(&ctx, &mut s_std, 32, RowSampleMode::HostLogits)
            .unwrap()
            .unwrap();
        s_std.slot.next_token_pending = Some(5);

        let mut s_sk = decoder.begin_prefill_chunk_for_scheduler(&prompt).unwrap();
        let _ = decoder
            .step_prefill_chunk_for_scheduler(&ctx, &mut s_sk, 32, RowSampleMode::HostLogits)
            .unwrap()
            .unwrap();
        s_sk.slot.next_token_pending = Some(5);

        let mut std_slots = vec![s_std.slot];
        let std_out = decoder
            .step_batch_isolated_for_scheduler(&ctx, &mut std_slots, &[RowSampleMode::HostLogits])
            .unwrap();
        let RowOutput::Logits(std_logits) = &std_out.outputs[0].1 else {
            panic!("expected logits");
        };

        {
            let mut session = decoder.session.lock().unwrap();
            session.splitk_min_ctx = 1;
            session.splitk_splits = 4;
        }
        let mut sk_slots = vec![s_sk.slot];
        let sk_out = decoder
            .step_batch_isolated_for_scheduler(&ctx, &mut sk_slots, &[RowSampleMode::HostLogits])
            .unwrap();
        let RowOutput::Logits(sk_logits) = &sk_out.outputs[0].1 else {
            panic!("expected splitk logits");
        };
        let max_diff = std_logits
            .iter()
            .zip(sk_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff <= 1e-4, "splitk vs paged max_diff={max_diff}");

        let gumbel_mode = RowSampleMode::GumbelTemp {
            inv_temp: 1.0 / 0.8,
            seed: 42,
            step: 3,
        };
        sk_slots[0].next_token_pending = Some(7);
        let gumbel_out = decoder
            .step_batch_isolated_for_scheduler(&ctx, &mut sk_slots, &[gumbel_mode])
            .unwrap();
        match &gumbel_out.outputs[0].1 {
            RowOutput::Argmax(tok) => assert!((*tok as usize) < weights.config.vocab_size),
            other => panic!("expected u32 token from GPU gumbel sampling, got {other:?}"),
        }

        let masked_mode = RowSampleMode::Masked {
            allow_bits: Some(vec![0b0000_0100_u32]),
            seen_bits: Some(vec![0b0000_0001_u32]),
            inv_temp: None,
            rep_penalty: 1.5,
            seed: 9,
            step: 0,
        };
        sk_slots[0].next_token_pending = Some(7);
        let masked_out = decoder
            .step_batch_isolated_for_scheduler(&ctx, &mut sk_slots, &[masked_mode])
            .unwrap();
        assert!(matches!(&masked_out.outputs[0].1, RowOutput::Argmax(2)));

        let stats = decoder.kv_pool_stats().unwrap();
        assert!(stats.total_pages >= 16);
        assert!(stats.used_pages >= 2);
        decoder
            .finish_slot_for_scheduler(std_slots.pop().unwrap(), false)
            .unwrap();
        decoder
            .finish_slot_for_scheduler(sk_slots.pop().unwrap(), false)
            .unwrap();
    }

    #[test]
    fn memory_breakdown_reports_weights_kv_and_scratch() {
        let h = 16;
        let kv_heads = 2;
        let heads = 4;
        let head_dim = h / heads;
        let kv_h = kv_heads * head_dim;
        let inter = 32;
        let max_seq_len = 16;
        let weights = ModernBertWeights {
            config: ModernBertConfig {
                vocab_size: 32,
                hidden_size: h,
                num_hidden_layers: 1,
                num_attention_heads: heads,
                num_kv_heads: kv_heads,
                intermediate_size: inter,
                max_seq_len,
                norm_eps: 1e-5,
                rope_theta: 10_000.0,
                pooling: PoolingStrategy::LastToken,
                is_causal: true,
            },
            word_embeddings: zeros(&[32, h]),
            final_norm_w: zeros(&[h]),
            lm_head_w: None,
            layers: vec![ModernBertLayerWeights {
                attn_norm_w: zeros(&[h]),
                w_q: zeros(&[h, h]),
                b_q: zeros(&[h]),
                w_k: zeros(&[h, kv_h]),
                b_k: zeros(&[kv_h]),
                w_v: zeros(&[h, kv_h]),
                b_v: zeros(&[kv_h]),
                w_o: zeros(&[h, h]),
                b_o: zeros(&[h]),
                ffn_norm_w: zeros(&[h]),
                w_gate: zeros(&[h, inter]),
                b_gate: zeros(&[inter]),
                w_up: zeros(&[h, inter]),
                b_up: zeros(&[inter]),
                w_down: zeros(&[inter, h]),
                b_down: zeros(&[h]),
            }],
        };

        let ctx = GpuContext::new().expect("GPU context required");
        let decoder = GpuCausalDecoder::from_weights(&ctx, &weights).expect("decoder init");
        let bd = decoder.memory_breakdown();

        let num_pages = (max_seq_len.div_ceil(KV_PAGE_SIZE).max(1) * 4).max(16);
        let expected_cache_bytes = (num_pages * kv_heads * KV_PAGE_SIZE * head_dim * 4) as u64;
        let expected_kv_bytes = 2 * weights.layers.len() as u64 * expected_cache_bytes;

        assert!(bd.weight_bytes > 0);
        assert_eq!(bd.weight_bytes, decoder.weight_bytes());
        assert_eq!(bd.kv_cache_bytes, expected_kv_bytes);
        assert!(bd.kv_cache_bytes > 0);
        assert!(bd.scratch_bytes > 0);
        assert_eq!(
            bd.peak_vram_estimate_bytes(),
            (bd.weight_bytes as u64)
                .saturating_add(bd.scratch_bytes)
                .saturating_add(bd.kv_cache_bytes)
        );
    }
}

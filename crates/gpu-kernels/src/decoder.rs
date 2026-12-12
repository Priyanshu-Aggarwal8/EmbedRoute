use std::sync::Mutex;

use embedroute_core::{
    CoreError, KV_PAGE_SIZE, ModernBertConfig, ModernBertWeights, PagedBlockAllocator, PrefixCache,
    SamplingParams, Tensor, TensorShape, sample_next_token,
};

use crate::bert::{
    LayerNormParams, MAX_WG_1D, MatmulParams, U32PairParams, WeightPrecision, concat_qkv_weights,
    select_matmul_shader, select_varlen_attention_shader, upload_linear_and_bias,
};
use crate::kernels::attention::AttentionParams;
use crate::kernels::paged_attention::{PagedAttentionParams, ReshapeAndCacheParams};
use crate::modernbert::{GpuModernLayerWeights, RopeParams};
use crate::{GpuContext, GpuError, buffer, dispatch::CompiledKernel};

const TILE_SIZE: u32 = 64;
const WG_64: u32 = 64;
pub const DEFAULT_DECODER_MAX_CONTEXT: usize = 2048;
const DEFAULT_PREFIX_CACHE_ENTRIES: usize = 16;

struct DecoderKernels {
    embed_lookup: CompiledKernel,
    rms_norm: CompiledKernel,
    matmul_bias: CompiledKernel,
    split_qkv_rope: CompiledKernel,
    attention_varlen: CompiledKernel,
    reshape_and_cache: CompiledKernel,
    attention_paged: CompiledKernel,
    vec_add: CompiledKernel,
    swiglu: CompiledKernel,
}

impl DecoderKernels {
    fn new(ctx: &GpuContext, precision: WeightPrecision) -> Self {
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
            attention_varlen: CompiledKernel::new(
                ctx,
                "dec-attn-varlen",
                select_varlen_attention_shader(ctx, precision),
            ),
            reshape_and_cache: CompiledKernel::new(
                ctx,
                "dec-reshape-and-cache",
                wgpu::include_wgsl!("shaders/reshape_and_cache.wgsl"),
            ),
            attention_paged: CompiledKernel::new(
                ctx,
                "dec-attn-paged",
                wgpu::include_wgsl!("shaders/attention_paged.wgsl"),
            ),
            vec_add: CompiledKernel::new(
                ctx,
                "dec-vec-add",
                wgpu::include_wgsl!("shaders/vec_add.wgsl"),
            ),
            swiglu: CompiledKernel::new(
                ctx,
                "dec-swiglu",
                wgpu::include_wgsl!("shaders/swiglu.wgsl"),
            ),
        }
    }
}

struct LayerKvBuffers {
    k_cache: wgpu::Buffer,
    v_cache: wgpu::Buffer,
}

struct DecoderLayerBindGroups {
    attn_norm: wgpu::BindGroup,
    qkv: wgpu::BindGroup,
    split_qkv_rope: wgpu::BindGroup,
    reshape_and_cache: wgpu::BindGroup,
    attn_varlen: wgpu::BindGroup,
    attn_paged: wgpu::BindGroup,
    attn_o: wgpu::BindGroup,
    attn_res: wgpu::BindGroup,
    ffn_norm: wgpu::BindGroup,
    ffn_gate: wgpu::BindGroup,
    ffn_up: wgpu::BindGroup,
    ffn_swiglu: wgpu::BindGroup,
    ffn_down: wgpu::BindGroup,
    ffn_res: wgpu::BindGroup,
}

struct DecoderSessionState {
    alloc: PagedBlockAllocator,
    _kv_caches: Vec<LayerKvBuffers>,
    prefix_cache: PrefixCache,
    next_seq_id: u64,
    max_seq_len: usize,
    max_blocks: usize,
    ids_buf: wgpu::Buffer,
    pos_buf: wgpu::Buffer,
    seq_idx_buf: wgpu::Buffer,
    cu_seqlens_buf: wgpu::Buffer,
    slot_mapping_buf: wgpu::Buffer,
    block_table_buf: wgpu::Buffer,
    context_len_buf: wgpu::Buffer,
    hidden_b: wgpu::Buffer,
    last_norm_buf: wgpu::Buffer,
    logits_buf: wgpu::Buffer,
    logits_staging: wgpu::Buffer,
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
    vec_h_params: wgpu::Buffer,
    swiglu_params: wgpu::Buffer,
    embed_bg: wgpu::BindGroup,
    layer_bgs: Vec<DecoderLayerBindGroups>,
    final_norm_bg: wgpu::BindGroup,
    lm_head_bg: wgpu::BindGroup,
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
        let num_pages = (max_blocks * 3).max(8);
        let hidden = cfg.hidden_size;
        let kv_heads = cfg.effective_kv_heads();
        let head_dim = hidden / cfg.num_attention_heads;
        let kv_hidden = kv_heads * head_dim;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;

        let alloc = PagedBlockAllocator::new(num_pages)?;
        let cache_bytes = (num_pages * kv_heads * KV_PAGE_SIZE * head_dim * 4) as u64;
        let kv_caches: Vec<LayerKvBuffers> = (0..decoder.layers.len())
            .map(|i| LayerKvBuffers {
                k_cache: buffer::storage_rw_buffer(ctx, &format!("dec-kcache-{i}"), cache_bytes),
                v_cache: buffer::storage_rw_buffer(ctx, &format!("dec-vcache-{i}"), cache_bytes),
            })
            .collect();

        let u32_seq_bytes = (max_seq_len * 4) as u64;
        let cu_bytes = 8_u64;
        let block_table_bytes = (max_blocks * 4) as u64;
        let hidden_bytes = (max_seq_len * hidden * 4) as u64;
        let kv_bytes = (max_seq_len * kv_hidden * 4) as u64;
        let qkv_bytes = (max_seq_len * (hidden + 2 * kv_hidden) * 4) as u64;
        let inter_bytes = (max_seq_len * inter * 4) as u64;
        let single_hidden_bytes = (hidden * 4) as u64;
        let logits_bytes = (vocab * 4) as u64;

        let ids_buf = buffer::storage_dst_buffer(ctx, "dec-ids", u32_seq_bytes);
        let pos_buf = buffer::storage_dst_buffer(ctx, "dec-pos", u32_seq_bytes);
        let seq_idx_buf = buffer::storage_dst_buffer(ctx, "dec-seq-idx", u32_seq_bytes);
        let cu_seqlens_buf = buffer::storage_dst_buffer(ctx, "dec-cu", cu_bytes);
        let slot_mapping_buf = buffer::storage_dst_buffer(ctx, "dec-slots", u32_seq_bytes);
        let block_table_buf = buffer::storage_dst_buffer(ctx, "dec-bt", block_table_bytes);
        let context_len_buf = buffer::storage_dst_buffer(ctx, "dec-cl", 4);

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
        let last_norm_buf = buffer::storage_dst_buffer(ctx, "dec-last-norm", single_hidden_bytes);
        let logits_buf = buffer::storage_rw_buffer(ctx, "dec-logits", logits_bytes);
        let logits_staging = buffer::staging_read_buffer(ctx, "dec-logits-stage", logits_bytes);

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
        let vec_h_params = buffer::uniform_buffer(ctx, "dec-vec-p", &zero_pair);
        let swiglu_params = buffer::uniform_buffer(ctx, "dec-swiglu-p", &zero_pair);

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

        let layer_bgs = decoder
            .layers
            .iter()
            .zip(kv_caches.iter())
            .map(|(layer, kv)| DecoderLayerBindGroups {
                attn_norm: decoder.kernels.rms_norm.bind(
                    ctx,
                    "dec-attn-norm",
                    &[&ln_params, &hidden_a, &layer.attn_norm_w, &norm_buf],
                ),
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
                attn_o: decoder.kernels.matmul_bias.bind(
                    ctx,
                    "dec-attn-o",
                    &[&mm_hh_params, &attn_buf, &layer.w_o, &layer.b_o, &proj_buf],
                ),
                attn_res: decoder.kernels.vec_add.bind(
                    ctx,
                    "dec-attn-res",
                    &[&vec_h_params, &hidden_a, &proj_buf, &hidden_b],
                ),
                ffn_norm: decoder.kernels.rms_norm.bind(
                    ctx,
                    "dec-ffn-norm",
                    &[&ln_params, &hidden_b, &layer.ffn_norm_w, &norm_buf],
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
                ffn_res: decoder.kernels.vec_add.bind(
                    ctx,
                    "dec-ffn-res",
                    &[&vec_h_params, &hidden_b, &proj_buf, &hidden_a],
                ),
            })
            .collect();

        let final_norm_bg = decoder.kernels.rms_norm.bind(
            ctx,
            "dec-final-norm",
            &[&ln_params, &hidden_a, &decoder.final_norm_w, &hidden_b],
        );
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

        Ok(Self {
            alloc,
            _kv_caches: kv_caches,
            prefix_cache: PrefixCache::new(DEFAULT_PREFIX_CACHE_ENTRIES),
            next_seq_id: 1,
            max_seq_len,
            max_blocks,
            ids_buf,
            pos_buf,
            seq_idx_buf,
            cu_seqlens_buf,
            slot_mapping_buf,
            block_table_buf,
            context_len_buf,
            hidden_b,
            last_norm_buf,
            logits_buf,
            logits_staging,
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
            vec_h_params,
            swiglu_params,
            embed_bg,
            layer_bgs,
            final_norm_bg,
            lm_head_bg,
        })
    }
}

impl DecoderSessionState {
    fn empty(ctx: &GpuContext) -> Result<Self, GpuError> {
        Ok(Self {
            alloc: PagedBlockAllocator::new(1)?,
            _kv_caches: Vec::new(),
            prefix_cache: PrefixCache::new(DEFAULT_PREFIX_CACHE_ENTRIES),
            next_seq_id: 1,
            max_seq_len: 1,
            max_blocks: 1,
            ids_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            pos_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            seq_idx_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            cu_seqlens_buf: buffer::storage_dst_buffer(ctx, "dec-init", 8),
            slot_mapping_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            block_table_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            context_len_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            hidden_b: buffer::storage_rw_buffer(ctx, "dec-init", 4),
            last_norm_buf: buffer::storage_dst_buffer(ctx, "dec-init", 4),
            logits_buf: buffer::storage_rw_buffer(ctx, "dec-init", 4),
            logits_staging: buffer::staging_read_buffer(ctx, "dec-init", 4),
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
            vec_h_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            swiglu_params: buffer::storage_dst_buffer(ctx, "dec-init", 16),
            embed_bg: buffer_dummy_bg(ctx),
            layer_bgs: Vec::new(),
            final_norm_bg: buffer_dummy_bg(ctx),
            lm_head_bg: buffer_dummy_bg(ctx),
        })
    }
}

pub struct GpuCausalDecoder {
    config: ModernBertConfig,
    precision: WeightPrecision,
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
        Self::from_weights_with_context(ctx, weights, precision, env_cap)
    }

    pub fn from_weights_with_context(
        ctx: &GpuContext,
        weights: &ModernBertWeights,
        precision: WeightPrecision,
        max_context_limit: usize,
    ) -> Result<Self, GpuError> {
        weights.config.validate()?;
        if !weights.config.is_causal {
            return Err(CoreError::InvalidConfig(
                "GpuCausalDecoder requires is_causal=true model config".to_string(),
            )
            .into());
        }

        let kernels = DecoderKernels::new(ctx, precision);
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
            kernels,
            word_embeddings,
            zero_type_embeddings,
            final_norm_w,
            lm_head_w,
            lm_head_b,
            layers,
            session: Mutex::new(DecoderSessionState::empty(ctx)?),
        };
        let state = DecoderSessionState::new(ctx, &decoder, max_context_limit)?;
        decoder.session = Mutex::new(state);
        Ok(decoder)
    }

    pub fn config(&self) -> &ModernBertConfig {
        &self.config
    }

    pub fn cached_prefix_count(&self) -> Result<usize, GpuError> {
        let session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        Ok(session.prefix_cache.len())
    }

    pub fn max_context_len(&self) -> Result<usize, GpuError> {
        let session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        Ok(session.max_seq_len)
    }

    pub fn next_token_logits_gpu(
        &self,
        ctx: &GpuContext,
        prompt_ids: &[u32],
    ) -> Result<Vec<f32>, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        if prompt_ids.is_empty() || prompt_ids.len() > s.max_seq_len {
            return Err(CoreError::InvalidConfig(format!(
                "prompt length {} outside [1, {}]",
                prompt_ids.len(),
                s.max_seq_len
            ))
            .into());
        }
        let needed_blocks = prompt_ids.len().div_ceil(KV_PAGE_SIZE);
        s.prefix_cache
            .evict_lru_for_pages(&mut s.alloc, needed_blocks);
        let seq_id = s.next_seq_id;
        s.next_seq_id += 1;
        let table = s.alloc.allocate_for_seq(seq_id, prompt_ids.len())?.to_vec();
        let res = self.run_forward_step(ctx, s, prompt_ids, 0, &table, true);
        s.alloc.free_seq(seq_id);
        res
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
        mut on_token: F,
    ) -> Result<Vec<u32>, GpuError>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_ids.is_empty() || prompt_ids.len() > self.config.max_seq_len {
            return Err(CoreError::InvalidConfig(format!(
                "prompt length {} outside [1, {}]",
                prompt_ids.len(),
                self.config.max_seq_len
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

        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        if prompt_ids.len() > s.max_seq_len {
            return Err(CoreError::InvalidConfig(format!(
                "prompt length {} exceeds decoder context limit {}",
                prompt_ids.len(),
                s.max_seq_len
            ))
            .into());
        }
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

        let run_result = (|| -> Result<Vec<u32>, GpuError> {
            let mut table = s.alloc.allocate_for_seq(seq_id, prompt_ids.len())?.to_vec();
            let mut logits = if shared_blocks == 0 {
                self.run_forward_step(ctx, s, prompt_ids, 0, &table, true)?
            } else {
                let start_pos = shared_blocks * KV_PAGE_SIZE;
                let mut last_logits = Vec::new();
                for (offset, &tok) in prompt_ids[start_pos..].iter().enumerate() {
                    let pos = start_pos + offset;
                    last_logits = self.run_forward_step(ctx, s, &[tok], pos, &table, false)?;
                }
                last_logits
            };

            let mut generated = Vec::new();
            for (cur_len, step) in (prompt_ids.len()..).zip(0..sampling.max_tokens) {
                let next_id = sample_next_token(&logits, sampling, step);
                if Some(next_id) == eos_token_id || cur_len >= s.max_seq_len {
                    break;
                }
                generated.push(next_id);
                if !on_token(next_id) || generated.len() >= sampling.max_tokens {
                    break;
                }
                if cur_len + 1 >= s.max_seq_len {
                    break;
                }
                if (cur_len + 1).div_ceil(KV_PAGE_SIZE) > table.len() {
                    s.prefix_cache.evict_lru_for_pages(&mut s.alloc, 1);
                }
                table = s.alloc.allocate_for_seq(seq_id, cur_len + 1)?.to_vec();
                logits = self.run_forward_step(ctx, s, &[next_id], cur_len, &table, false)?;
            }
            Ok(generated)
        })();

        let generated = match run_result {
            Ok(g) => g,
            Err(err) => {
                s.alloc.free_seq(seq_id);
                return Err(err);
            }
        };

        let prompt_blocks = prompt_ids.len() / KV_PAGE_SIZE;
        if prompt_blocks > 0 {
            let new_prefix_id = s.next_seq_id;
            s.next_seq_id += 1;
            if s.alloc
                .fork_prefix(seq_id, new_prefix_id, prompt_blocks)
                .is_ok()
            {
                let saved_len = prompt_blocks * KV_PAGE_SIZE;
                s.prefix_cache.insert_or_replace(
                    &mut s.alloc,
                    prompt_ids[..saved_len].to_vec(),
                    new_prefix_id,
                    KV_PAGE_SIZE,
                );
            }
        }
        s.alloc.free_seq(seq_id);
        Ok(generated)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_forward_step(
        &self,
        ctx: &GpuContext,
        session: &mut DecoderSessionState,
        tokens: &[u32],
        start_pos: usize,
        block_table: &[usize],
        is_prefill: bool,
    ) -> Result<Vec<f32>, GpuError> {
        let num_tokens_usize = tokens.len();
        let num_tokens = u32::try_from(num_tokens_usize)
            .map_err(|_| GpuError::LengthOverflow(num_tokens_usize))?;
        let hidden = u32::try_from(self.config.hidden_size)
            .map_err(|_| GpuError::LengthOverflow(self.config.hidden_size))?;
        let inter = u32::try_from(self.config.intermediate_size)
            .map_err(|_| GpuError::LengthOverflow(self.config.intermediate_size))?;
        let vocab = u32::try_from(self.config.vocab_size)
            .map_err(|_| GpuError::LengthOverflow(self.config.vocab_size))?;
        let heads = u32::try_from(self.config.num_attention_heads)
            .map_err(|_| GpuError::LengthOverflow(self.config.num_attention_heads))?;
        let kv_heads = u32::try_from(self.config.effective_kv_heads())
            .map_err(|_| GpuError::LengthOverflow(self.config.effective_kv_heads()))?;
        let head_dim = hidden / heads;
        let kv_hidden = kv_heads * head_dim;
        let qkv_hidden = hidden + 2 * kv_hidden;

        let positions: Vec<u32> = (0..num_tokens_usize)
            .map(|i| (start_pos + i) as u32)
            .collect();
        let slots: Vec<u32> = (0..num_tokens_usize)
            .map(|i| {
                let p = start_pos + i;
                let phys_blk = block_table[p / KV_PAGE_SIZE];
                (phys_blk * KV_PAGE_SIZE + (p % KV_PAGE_SIZE)) as u32
            })
            .collect();

        ctx.queue
            .write_buffer(&session.ids_buf, 0, bytemuck::cast_slice(tokens));
        ctx.queue
            .write_buffer(&session.pos_buf, 0, bytemuck::cast_slice(&positions));
        ctx.queue
            .write_buffer(&session.slot_mapping_buf, 0, bytemuck::cast_slice(&slots));

        if is_prefill {
            let seq_idx = vec![0_u32; num_tokens_usize];
            let cu_seqlens = [0_u32, num_tokens];
            ctx.queue
                .write_buffer(&session.seq_idx_buf, 0, bytemuck::cast_slice(&seq_idx));
            ctx.queue.write_buffer(
                &session.cu_seqlens_buf,
                0,
                bytemuck::cast_slice(&cu_seqlens),
            );
        } else {
            let mut bt_padded = vec![0_u32; session.max_blocks];
            for (dst, &src) in bt_padded.iter_mut().zip(block_table.iter()) {
                *dst = src as u32;
            }
            let context_len = [(start_pos + num_tokens_usize) as u32];
            ctx.queue.write_buffer(
                &session.block_table_buf,
                0,
                bytemuck::cast_slice(&bt_padded),
            );
            ctx.queue.write_buffer(
                &session.context_len_buf,
                0,
                bytemuck::cast_slice(&context_len),
            );
        }

        let cols_per_word = self.precision.cols_per_word();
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
                n_pairs: qkv_hidden.div_ceil(cols_per_word),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_hh_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: hidden,
                k: hidden,
                n_pairs: hidden.div_ceil(cols_per_word),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_hi_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: inter,
                k: hidden,
                n_pairs: inter.div_ceil(cols_per_word),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_ih_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: hidden,
                k: inter,
                n_pairs: hidden.div_ceil(cols_per_word),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_hv_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: 1,
                n: vocab,
                k: hidden,
                n_pairs: vocab.div_ceil(cols_per_word),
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
        if is_prefill {
            ctx.queue.write_buffer(
                &session.attn_varlen_params,
                0,
                bytemuck::bytes_of(&AttentionParams {
                    seq_len: num_tokens,
                    hidden_size: hidden,
                    num_heads: heads,
                    head_dim,
                    is_causal: 1,
                    num_kv_heads: kv_heads,
                    kv_hidden,
                    _pad2: 0,
                }),
            );
        } else {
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
        }
        ctx.queue.write_buffer(
            &session.vec_h_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: num_tokens * hidden,
                b: 0,
                _pad0: 0,
                _pad1: 0,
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

        let wg_emb = [hidden.div_ceil(WG_64), num_tokens, 1];
        let wg_h = [(num_tokens * hidden).div_ceil(WG_64).min(MAX_WG_1D), 1, 1];
        let wg_i = [(num_tokens * inter).div_ceil(WG_64).min(MAX_WG_1D), 1, 1];
        let wg_split_rope = [(hidden / 2).div_ceil(WG_64), num_tokens, 1];
        let wg_reshape = [(num_tokens * kv_hidden).div_ceil(WG_64), 1, 1];
        let wg_mm_qkv = [
            qkv_hidden.div_ceil(TILE_SIZE),
            num_tokens.div_ceil(TILE_SIZE),
            1,
        ];
        let wg_mm_hh = [
            hidden.div_ceil(TILE_SIZE),
            num_tokens.div_ceil(TILE_SIZE),
            1,
        ];
        let wg_mm_hi = [inter.div_ceil(TILE_SIZE), num_tokens.div_ceil(TILE_SIZE), 1];
        let wg_mm_ih = [
            hidden.div_ceil(TILE_SIZE),
            num_tokens.div_ceil(TILE_SIZE),
            1,
        ];
        let wg_mm_hv = [vocab.div_ceil(TILE_SIZE), 1, 1];

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dec-forward-step"),
            });

        self.kernels.embed_lookup.encode_bound(
            &mut encoder,
            "dec-embed",
            &session.embed_bg,
            wg_emb,
        );

        for bgs in &session.layer_bgs {
            self.kernels.rms_norm.encode_bound(
                &mut encoder,
                "dec-attn-norm",
                &bgs.attn_norm,
                [num_tokens, 1, 1],
            );
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "dec-qkv", &bgs.qkv, wg_mm_qkv);
            self.kernels.split_qkv_rope.encode_bound(
                &mut encoder,
                "dec-split-qkv-rope",
                &bgs.split_qkv_rope,
                wg_split_rope,
            );
            self.kernels.reshape_and_cache.encode_bound(
                &mut encoder,
                "dec-reshape-cache",
                &bgs.reshape_and_cache,
                wg_reshape,
            );
            if is_prefill {
                self.kernels.attention_varlen.encode_bound(
                    &mut encoder,
                    "dec-attn-varlen",
                    &bgs.attn_varlen,
                    [num_tokens, heads, 1],
                );
            } else {
                self.kernels.attention_paged.encode_bound(
                    &mut encoder,
                    "dec-attn-paged",
                    &bgs.attn_paged,
                    [1, heads, 1],
                );
            }
            self.kernels.matmul_bias.encode_bound(
                &mut encoder,
                "dec-attn-o",
                &bgs.attn_o,
                wg_mm_hh,
            );
            self.kernels
                .vec_add
                .encode_bound(&mut encoder, "dec-attn-res", &bgs.attn_res, wg_h);
            self.kernels.rms_norm.encode_bound(
                &mut encoder,
                "dec-ffn-norm",
                &bgs.ffn_norm,
                [num_tokens, 1, 1],
            );
            self.kernels.matmul_bias.encode_bound(
                &mut encoder,
                "dec-ffn-gate",
                &bgs.ffn_gate,
                wg_mm_hi,
            );
            self.kernels.matmul_bias.encode_bound(
                &mut encoder,
                "dec-ffn-up",
                &bgs.ffn_up,
                wg_mm_hi,
            );
            self.kernels
                .swiglu
                .encode_bound(&mut encoder, "dec-swiglu", &bgs.ffn_swiglu, wg_i);
            self.kernels.matmul_bias.encode_bound(
                &mut encoder,
                "dec-ffn-down",
                &bgs.ffn_down,
                wg_mm_ih,
            );
            self.kernels
                .vec_add
                .encode_bound(&mut encoder, "dec-ffn-res", &bgs.ffn_res, wg_h);
        }

        self.kernels.rms_norm.encode_bound(
            &mut encoder,
            "dec-final-norm",
            &session.final_norm_bg,
            [num_tokens, 1, 1],
        );
        let row_bytes = (self.config.hidden_size * 4) as u64;
        let last_offset = ((num_tokens_usize - 1) * self.config.hidden_size * 4) as u64;
        encoder.copy_buffer_to_buffer(
            &session.hidden_b,
            last_offset,
            &session.last_norm_buf,
            0,
            row_bytes,
        );
        self.kernels.matmul_bias.encode_bound(
            &mut encoder,
            "dec-lm-head",
            &session.lm_head_bg,
            wg_mm_hv,
        );
        let logits_bytes = (self.config.vocab_size * 4) as u64;
        encoder.copy_buffer_to_buffer(
            &session.logits_buf,
            0,
            &session.logits_staging,
            0,
            logits_bytes,
        );

        ctx.queue.submit(Some(encoder.finish()));
        buffer::map_readback_f32_range(ctx, &session.logits_staging, logits_bytes)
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

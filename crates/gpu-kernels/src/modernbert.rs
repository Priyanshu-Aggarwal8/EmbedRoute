use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use embedroute_core::{CoreError, ModernBertConfig, ModernBertWeights, PoolingStrategy};

use crate::bert::{
    LayerNormParams, MAX_WG_1D, MatmulParams, PoolParams, U32PairParams, WeightPrecision,
    concat_qkv_weights, pack_varlen_batch, run_chunked_batch, select_matmul_shader,
    select_varlen_attention_shader_for, upload_linear_and_bias, varlen_attention_workgroups,
};
use crate::{
    GpuContext, GpuError, GpuMemoryBreakdown, buffer, dispatch::CompiledKernel,
    kernels::attention::AttentionParams,
};

const WG_64: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct RopeParams {
    pub seq_len: u32,
    pub hidden_size: u32,
    pub head_dim: u32,
    pub base_theta: f32,
    pub kv_hidden: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

struct ModernKernelCache {
    embed_lookup: CompiledKernel,
    rms_norm: CompiledKernel,
    residual_rms_norm_fused: CompiledKernel,
    matmul_bias: CompiledKernel,
    split_qkv_rope: CompiledKernel,
    attention: CompiledKernel,
    use_fa2_d64: bool,
    swiglu: CompiledKernel,
    pool_l2: CompiledKernel,
}

impl ModernKernelCache {
    fn new(ctx: &GpuContext, precision: WeightPrecision, head_dim: usize) -> Self {
        let matmul_shader = select_matmul_shader(ctx, precision);
        let (attn_shader, use_fa2_d64) =
            select_varlen_attention_shader_for(ctx, precision, head_dim);
        Self {
            embed_lookup: CompiledKernel::new(
                ctx,
                "mb-embed-lookup-varlen",
                wgpu::include_wgsl!("shaders/nomic_embed_lookup_varlen.wgsl"),
            ),
            rms_norm: CompiledKernel::new(
                ctx,
                "mb-rms-norm",
                wgpu::include_wgsl!("shaders/rms_norm.wgsl"),
            ),
            residual_rms_norm_fused: CompiledKernel::new(
                ctx,
                "mb-res-rms-norm-fused",
                wgpu::include_wgsl!("shaders/residual_rms_norm_fused.wgsl"),
            ),
            matmul_bias: CompiledKernel::new(ctx, "mb-matmul-bias", matmul_shader),
            split_qkv_rope: CompiledKernel::new(
                ctx,
                "mb-split-qkv-rope-varlen",
                wgpu::include_wgsl!("shaders/split_qkv_rope_varlen.wgsl"),
            ),
            attention: CompiledKernel::new(ctx, "mb-attn-varlen", attn_shader),
            use_fa2_d64,
            swiglu: CompiledKernel::new(
                ctx,
                "mb-swiglu",
                wgpu::include_wgsl!("shaders/swiglu.wgsl"),
            ),
            pool_l2: CompiledKernel::new(
                ctx,
                "mb-pool-l2-varlen",
                wgpu::include_wgsl!("shaders/pool_l2_varlen.wgsl"),
            ),
        }
    }
}

pub(crate) struct GpuModernLayerWeights {
    pub attn_norm_w: wgpu::Buffer,
    pub w_qkv: wgpu::Buffer,
    pub b_qkv: wgpu::Buffer,
    pub w_o: wgpu::Buffer,
    pub b_o: wgpu::Buffer,
    pub ffn_norm_w: wgpu::Buffer,
    pub w_gate: wgpu::Buffer,
    pub b_gate: wgpu::Buffer,
    pub w_up: wgpu::Buffer,
    pub b_up: wgpu::Buffer,
    pub w_down: wgpu::Buffer,
    pub b_down: wgpu::Buffer,
}

struct ModernLayerBindGroups {
    qkv: wgpu::BindGroup,
    split_qkv_rope: wgpu::BindGroup,
    attn: wgpu::BindGroup,
    attn_o: wgpu::BindGroup,
    attn_res_ffn_norm: wgpu::BindGroup,
    ffn_gate: wgpu::BindGroup,
    ffn_up: wgpu::BindGroup,
    ffn_swiglu: wgpu::BindGroup,
    ffn_down: wgpu::BindGroup,
    ffn_res_next_norm: wgpu::BindGroup,
}

struct ModernScratchCache {
    capacity_tokens: usize,
    capacity_batch: usize,
    allocated_bytes: u64,
    ids_buf: wgpu::Buffer,
    pos_buf: wgpu::Buffer,
    seq_idx_buf: wgpu::Buffer,
    cu_seqlens_buf: wgpu::Buffer,
    token_hidden_buf: wgpu::Buffer,
    pooled_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    emb_params: wgpu::Buffer,
    ln_params: wgpu::Buffer,
    mm_qkv_params: wgpu::Buffer,
    mm_hh_params: wgpu::Buffer,
    mm_hi_params: wgpu::Buffer,
    mm_ih_params: wgpu::Buffer,
    rope_params: wgpu::Buffer,
    attn_params: wgpu::Buffer,
    swiglu_params: wgpu::Buffer,
    pool_params: wgpu::Buffer,
    embed_bg: wgpu::BindGroup,
    init_norm_bg: wgpu::BindGroup,
    layer_bgs: Vec<ModernLayerBindGroups>,
    pool_bg: wgpu::BindGroup,
}

impl ModernScratchCache {
    fn new(
        ctx: &GpuContext,
        model: &GpuModernBertModel,
        capacity_tokens: usize,
        capacity_batch: usize,
    ) -> Self {
        let hidden = model.config.hidden_size;
        let kv_heads = model.config.effective_kv_heads();
        let head_dim = hidden / model.config.num_attention_heads;
        let kv_hidden = kv_heads * head_dim;
        let inter = model.config.intermediate_size;
        let u32_bytes = (capacity_tokens.max(1) * std::mem::size_of::<u32>()) as u64;
        let cu_bytes = ((capacity_batch + 1) * std::mem::size_of::<u32>()) as u64;
        let hidden_bytes = (capacity_tokens.max(1) * hidden * std::mem::size_of::<f32>()) as u64;
        let kv_bytes = (capacity_tokens.max(1) * kv_hidden * std::mem::size_of::<f32>()) as u64;
        let qkv_bytes =
            (capacity_tokens.max(1) * (hidden + 2 * kv_hidden) * std::mem::size_of::<f32>()) as u64;
        let inter_bytes = (capacity_tokens.max(1) * inter * std::mem::size_of::<f32>()) as u64;
        let pooled_bytes = (capacity_batch * hidden * std::mem::size_of::<f32>()) as u64;

        let ids_buf = buffer::storage_dst_buffer(ctx, "mb-ids", u32_bytes);
        let pos_buf = buffer::storage_dst_buffer(ctx, "mb-pos", u32_bytes);
        let seq_idx_buf = buffer::storage_dst_buffer(ctx, "mb-seq", u32_bytes);
        let cu_seqlens_buf = buffer::storage_dst_buffer(ctx, "mb-cu", cu_bytes);
        let hidden_a = buffer::storage_rw_buffer(ctx, "mb-ha", hidden_bytes);
        let hidden_b = buffer::storage_rw_buffer(ctx, "mb-hb", hidden_bytes);
        let norm_buf = buffer::storage_rw_buffer(ctx, "mb-norm", hidden_bytes);
        let qkv_buf = buffer::storage_rw_buffer(ctx, "mb-qkv", qkv_bytes);
        let q_rot = buffer::storage_rw_buffer(ctx, "mb-q-rot", hidden_bytes);
        let k_rot = buffer::storage_rw_buffer(ctx, "mb-k-rot", kv_bytes);
        let v_buf = buffer::storage_rw_buffer(ctx, "mb-v", kv_bytes);
        let attn_buf = buffer::storage_rw_buffer(ctx, "mb-attn", hidden_bytes);
        let proj_buf = buffer::storage_rw_buffer(ctx, "mb-proj", hidden_bytes);
        let gate_buf = buffer::storage_rw_buffer(ctx, "mb-gate", inter_bytes);
        let up_buf = buffer::storage_rw_buffer(ctx, "mb-up", inter_bytes);
        let ffn_mid = buffer::storage_rw_buffer(ctx, "mb-mid", inter_bytes);
        let pooled_buf = buffer::storage_rw_buffer(ctx, "mb-pooled", pooled_bytes);
        let staging_buf = buffer::staging_read_buffer(ctx, "mb-staging", pooled_bytes);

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
        let emb_params = buffer::uniform_buffer(ctx, "mb-emb-p", &zero_pair);
        let ln_params = buffer::uniform_buffer(
            ctx,
            "mb-ln-p",
            &LayerNormParams {
                rows: 0,
                cols: 0,
                eps: model.config.norm_eps,
                _pad: 0,
            },
        );
        let mm_qkv_params = buffer::uniform_buffer(ctx, "mb-mm-qkv", &zero_mm);
        let mm_hh_params = buffer::uniform_buffer(ctx, "mb-mm-hh", &zero_mm);
        let mm_hi_params = buffer::uniform_buffer(ctx, "mb-mm-hi", &zero_mm);
        let mm_ih_params = buffer::uniform_buffer(ctx, "mb-mm-ih", &zero_mm);
        let rope_params = buffer::uniform_buffer(
            ctx,
            "mb-rope-p",
            &RopeParams {
                seq_len: 0,
                hidden_size: 0,
                head_dim: 0,
                base_theta: model.config.rope_theta,
                kv_hidden: 0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let attn_params = buffer::uniform_buffer(
            ctx,
            "mb-attn-p",
            &AttentionParams {
                seq_len: 0,
                hidden_size: 0,
                num_heads: 0,
                head_dim: 0,
                is_causal: 0,
                num_kv_heads: 0,
                kv_hidden: 0,
                _pad2: 0,
            },
        );
        let swiglu_params = buffer::uniform_buffer(ctx, "mb-swiglu-p", &zero_pair);
        let pool_params = buffer::uniform_buffer(
            ctx,
            "mb-pool-p",
            &PoolParams {
                seq_len: 0,
                hidden_size: 0,
                pooling_mode: 0,
                skip_l2_norm: 0,
            },
        );

        let embed_bg = model.kernels.embed_lookup.bind(
            ctx,
            "mb-embed",
            &[
                &emb_params,
                &ids_buf,
                &model.word_embeddings,
                &model.zero_type_embeddings,
                &hidden_a,
            ],
        );

        let init_norm_w = model
            .layers
            .first()
            .map_or(&model.final_norm_w, |l| &l.attn_norm_w);
        let init_norm_bg = model.kernels.rms_norm.bind(
            ctx,
            "mb-init-norm",
            &[&ln_params, &hidden_a, init_norm_w, &norm_buf],
        );

        let layer_bgs = model
            .layers
            .iter()
            .enumerate()
            .map(|(i, layer)| {
                let next_norm_w = model
                    .layers
                    .get(i + 1)
                    .map_or(&model.final_norm_w, |l| &l.attn_norm_w);
                ModernLayerBindGroups {
                    qkv: model.kernels.matmul_bias.bind(
                        ctx,
                        "mb-qkv",
                        &[
                            &mm_qkv_params,
                            &norm_buf,
                            &layer.w_qkv,
                            &layer.b_qkv,
                            &qkv_buf,
                        ],
                    ),
                    split_qkv_rope: model.kernels.split_qkv_rope.bind(
                        ctx,
                        "mb-split-qkv-rope",
                        &[&rope_params, &pos_buf, &qkv_buf, &q_rot, &k_rot, &v_buf],
                    ),
                    attn: model.kernels.attention.bind(
                        ctx,
                        "mb-attn",
                        &[
                            &attn_params,
                            &q_rot,
                            &k_rot,
                            &v_buf,
                            &cu_seqlens_buf,
                            &seq_idx_buf,
                            &attn_buf,
                        ],
                    ),
                    attn_o: model.kernels.matmul_bias.bind(
                        ctx,
                        "mb-attn-o",
                        &[&mm_hh_params, &attn_buf, &layer.w_o, &layer.b_o, &proj_buf],
                    ),
                    attn_res_ffn_norm: model.kernels.residual_rms_norm_fused.bind(
                        ctx,
                        "mb-attn-res-ffn-norm",
                        &[
                            &ln_params,
                            &hidden_a,
                            &proj_buf,
                            &layer.ffn_norm_w,
                            &hidden_b,
                            &norm_buf,
                        ],
                    ),
                    ffn_gate: model.kernels.matmul_bias.bind(
                        ctx,
                        "mb-ffn-gate",
                        &[
                            &mm_hi_params,
                            &norm_buf,
                            &layer.w_gate,
                            &layer.b_gate,
                            &gate_buf,
                        ],
                    ),
                    ffn_up: model.kernels.matmul_bias.bind(
                        ctx,
                        "mb-ffn-up",
                        &[&mm_hi_params, &norm_buf, &layer.w_up, &layer.b_up, &up_buf],
                    ),
                    ffn_swiglu: model.kernels.swiglu.bind(
                        ctx,
                        "mb-ffn-swiglu",
                        &[&swiglu_params, &gate_buf, &up_buf, &ffn_mid],
                    ),
                    ffn_down: model.kernels.matmul_bias.bind(
                        ctx,
                        "mb-ffn-down",
                        &[
                            &mm_ih_params,
                            &ffn_mid,
                            &layer.w_down,
                            &layer.b_down,
                            &proj_buf,
                        ],
                    ),
                    ffn_res_next_norm: model.kernels.residual_rms_norm_fused.bind(
                        ctx,
                        "mb-ffn-res-next-norm",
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

        let pool_bg = model.kernels.pool_l2.bind(
            ctx,
            "mb-pool",
            &[&pool_params, &norm_buf, &cu_seqlens_buf, &pooled_buf],
        );

        let allocated_bytes = ids_buf.size()
            + pos_buf.size()
            + seq_idx_buf.size()
            + cu_seqlens_buf.size()
            + hidden_a.size()
            + hidden_b.size()
            + norm_buf.size()
            + qkv_buf.size()
            + q_rot.size()
            + k_rot.size()
            + v_buf.size()
            + attn_buf.size()
            + proj_buf.size()
            + gate_buf.size()
            + up_buf.size()
            + ffn_mid.size()
            + pooled_buf.size()
            + staging_buf.size()
            + emb_params.size()
            + ln_params.size()
            + mm_qkv_params.size()
            + mm_hh_params.size()
            + mm_hi_params.size()
            + mm_ih_params.size()
            + rope_params.size()
            + attn_params.size()
            + swiglu_params.size()
            + pool_params.size();

        Self {
            capacity_tokens,
            capacity_batch,
            allocated_bytes,
            ids_buf,
            pos_buf,
            seq_idx_buf,
            cu_seqlens_buf,
            token_hidden_buf: norm_buf,
            pooled_buf,
            staging_buf,
            emb_params,
            ln_params,
            mm_qkv_params,
            mm_hh_params,
            mm_hi_params,
            mm_ih_params,
            rope_params,
            attn_params,
            swiglu_params,
            pool_params,
            embed_bg,
            init_norm_bg,
            layer_bgs,
            pool_bg,
        }
    }
}

pub struct GpuModernBertModel {
    pub config: ModernBertConfig,
    pub precision: WeightPrecision,
    weight_bytes: usize,
    kernels: ModernKernelCache,
    word_embeddings: wgpu::Buffer,
    zero_type_embeddings: wgpu::Buffer,
    final_norm_w: wgpu::Buffer,
    layers: Vec<GpuModernLayerWeights>,
    scratch: Mutex<Option<ModernScratchCache>>,
}

impl GpuModernBertModel {
    pub fn from_weights(ctx: &GpuContext, weights: &ModernBertWeights) -> Result<Self, GpuError> {
        Self::from_weights_with_precision(ctx, weights, WeightPrecision::F32)
    }

    pub fn from_weights_with_precision(
        ctx: &GpuContext,
        weights: &ModernBertWeights,
        precision: WeightPrecision,
    ) -> Result<Self, GpuError> {
        weights.config.validate()?;
        let head_dim = weights.config.hidden_size / weights.config.num_attention_heads;
        let kernels = ModernKernelCache::new(ctx, precision, head_dim);
        let h = weights.config.hidden_size;
        let mut total_bytes = 0_usize;

        let word_embeddings =
            buffer::storage_read_f32(ctx, "mb-word-emb", weights.word_embeddings.as_slice());
        total_bytes += word_embeddings.size() as usize;
        let zeros = vec![0.0_f32; h];
        let zero_type_embeddings = buffer::storage_read_f32(ctx, "mb-type-zero", &zeros);
        total_bytes += zero_type_embeddings.size() as usize;
        let final_norm_w =
            buffer::storage_read_f32(ctx, "mb-final-norm-w", weights.final_norm_w.as_slice());
        total_bytes += final_norm_w.size() as usize;

        let mut layers = Vec::with_capacity(weights.layers.len());
        for (i, l) in weights.layers.iter().enumerate() {
            let (w_qkv_tensor, b_qkv_tensor) =
                concat_qkv_weights(&l.w_q, &l.w_k, &l.w_v, &l.b_q, &l.b_k, &l.b_v)?;
            let (w_qkv, b_qkv, qkv_bytes) = upload_linear_and_bias(
                ctx,
                &format!("mb-l{i}-wqkv"),
                &format!("mb-l{i}-bqkv"),
                &w_qkv_tensor,
                &b_qkv_tensor,
                precision,
            )?;
            let (w_o, b_o, o_bytes) = upload_linear_and_bias(
                ctx,
                &format!("mb-l{i}-wo"),
                &format!("mb-l{i}-bo"),
                &l.w_o,
                &l.b_o,
                precision,
            )?;
            let (w_gate, b_gate, gate_bytes) = upload_linear_and_bias(
                ctx,
                &format!("mb-l{i}-wg"),
                &format!("mb-l{i}-bg"),
                &l.w_gate,
                &l.b_gate,
                precision,
            )?;
            let (w_up, b_up, up_bytes) = upload_linear_and_bias(
                ctx,
                &format!("mb-l{i}-wu"),
                &format!("mb-l{i}-bu"),
                &l.w_up,
                &l.b_up,
                precision,
            )?;
            let (w_down, b_down, down_bytes) = upload_linear_and_bias(
                ctx,
                &format!("mb-l{i}-wd"),
                &format!("mb-l{i}-bd"),
                &l.w_down,
                &l.b_down,
                precision,
            )?;
            let attn_norm_w = buffer::storage_read_f32(
                ctx,
                &format!("mb-l{i}-attn-nw"),
                l.attn_norm_w.as_slice(),
            );
            let ffn_norm_w =
                buffer::storage_read_f32(ctx, &format!("mb-l{i}-ffn-nw"), l.ffn_norm_w.as_slice());
            total_bytes += qkv_bytes
                + o_bytes
                + gate_bytes
                + up_bytes
                + down_bytes
                + (b_qkv.size()
                    + b_o.size()
                    + b_gate.size()
                    + b_up.size()
                    + b_down.size()
                    + attn_norm_w.size()
                    + ffn_norm_w.size()) as usize;

            layers.push(GpuModernLayerWeights {
                attn_norm_w,
                w_qkv,
                b_qkv,
                w_o,
                b_o,
                ffn_norm_w,
                w_gate,
                b_gate,
                w_up,
                b_up,
                w_down,
                b_down,
            });
        }

        Ok(Self {
            config: weights.config.clone(),
            precision,
            weight_bytes: total_bytes,
            kernels,
            word_embeddings,
            zero_type_embeddings,
            final_norm_w,
            layers,
            scratch: Mutex::new(None),
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub fn scratch_bytes(&self) -> u64 {
        self.scratch
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|c| c.allocated_bytes))
            .unwrap_or(0)
    }

    pub fn memory_breakdown(&self) -> GpuMemoryBreakdown {
        GpuMemoryBreakdown {
            weight_bytes: self.weight_bytes,
            scratch_bytes: self.scratch_bytes(),
            kv_cache_bytes: 0,
        }
    }

    pub fn forward(
        &self,
        ctx: &GpuContext,
        input_ids: &[u32],
        attention_mask: &[u32],
    ) -> Result<Vec<f32>, GpuError> {
        let mut results = self.forward_batch(ctx, &[(input_ids, attention_mask)])?;
        results
            .pop()
            .ok_or_else(|| CoreError::InvalidConfig("empty forward output".to_string()).into())
    }

    pub fn forward_batch(
        &self,
        ctx: &GpuContext,
        batch: &[(&[u32], &[u32])],
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        self.forward_batch_with_norm(ctx, batch, true)
    }

    pub fn forward_batch_with_norm(
        &self,
        ctx: &GpuContext,
        batch: &[(&[u32], &[u32])],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        run_chunked_batch(batch, |chunk| {
            self.forward_batch_chunk(ctx, chunk, normalize, false)
        })
    }

    pub fn forward_hidden_batch(
        &self,
        ctx: &GpuContext,
        batch: &[(&[u32], &[u32])],
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        run_chunked_batch(batch, |chunk| {
            self.forward_batch_chunk(ctx, chunk, false, true)
        })
    }

    fn forward_batch_chunk(
        &self,
        ctx: &GpuContext,
        batch: &[(&[u32], &[u32])],
        normalize: bool,
        return_tokens: bool,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let varlen = pack_varlen_batch(batch, self.config.max_seq_len, self.config.vocab_size)?;
        let total_tokens_usize = varlen.total_tokens;
        let total_tokens = u32::try_from(total_tokens_usize)
            .map_err(|_| GpuError::LengthOverflow(total_tokens_usize))?;
        let batch_len = u32::try_from(varlen.batch_size)
            .map_err(|_| GpuError::LengthOverflow(varlen.batch_size))?;
        let hidden = u32::try_from(self.config.hidden_size)
            .map_err(|_| GpuError::LengthOverflow(self.config.hidden_size))?;
        let inter = u32::try_from(self.config.intermediate_size)
            .map_err(|_| GpuError::LengthOverflow(self.config.intermediate_size))?;
        let heads = u32::try_from(self.config.num_attention_heads)
            .map_err(|_| GpuError::LengthOverflow(self.config.num_attention_heads))?;
        let kv_heads = u32::try_from(self.config.effective_kv_heads())
            .map_err(|_| GpuError::LengthOverflow(self.config.effective_kv_heads()))?;
        let head_dim = hidden / heads;
        let kv_hidden = kv_heads * head_dim;
        let qkv_hidden = hidden + 2 * kv_hidden;
        let pooled_bytes =
            (varlen.batch_size * self.config.hidden_size * std::mem::size_of::<f32>()) as u64;

        let mut guard = self.scratch.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let needs_alloc = guard.as_ref().is_none_or(|cache| {
            cache.capacity_tokens < total_tokens_usize || cache.capacity_batch < varlen.batch_size
        });
        if needs_alloc {
            let cap_tokens = guard
                .as_ref()
                .map_or(0, |c| c.capacity_tokens)
                .max(total_tokens_usize.next_power_of_two());
            let cap_batch = guard
                .as_ref()
                .map_or(0, |c| c.capacity_batch)
                .max(varlen.batch_size.next_power_of_two());
            *guard = Some(ModernScratchCache::new(ctx, self, cap_tokens, cap_batch));
        }
        let cache = guard.as_ref().expect("scratch initialized");

        ctx.queue
            .write_buffer(&cache.ids_buf, 0, bytemuck::cast_slice(&varlen.ids));
        ctx.queue
            .write_buffer(&cache.pos_buf, 0, bytemuck::cast_slice(&varlen.token_pos));
        ctx.queue.write_buffer(
            &cache.seq_idx_buf,
            0,
            bytemuck::cast_slice(&varlen.token_seq_idx),
        );
        ctx.queue.write_buffer(
            &cache.cu_seqlens_buf,
            0,
            bytemuck::cast_slice(&varlen.cu_seqlens),
        );
        ctx.queue.write_buffer(
            &cache.emb_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: total_tokens,
                b: hidden,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        ctx.queue.write_buffer(
            &cache.ln_params,
            0,
            bytemuck::bytes_of(&LayerNormParams {
                rows: total_tokens,
                cols: hidden,
                eps: self.config.norm_eps,
                _pad: 0,
            }),
        );
        ctx.queue.write_buffer(
            &cache.mm_qkv_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: total_tokens,
                n: qkv_hidden,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(qkv_hidden, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &cache.mm_hh_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: total_tokens,
                n: hidden,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(hidden, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &cache.mm_hi_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: total_tokens,
                n: inter,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(inter, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &cache.mm_ih_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: total_tokens,
                n: hidden,
                k: inter,
                n_pairs: self.precision.matmul_n_pairs(hidden, inter),
            }),
        );
        ctx.queue.write_buffer(
            &cache.rope_params,
            0,
            bytemuck::bytes_of(&RopeParams {
                seq_len: total_tokens,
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
            &cache.attn_params,
            0,
            bytemuck::bytes_of(&AttentionParams {
                seq_len: total_tokens,
                hidden_size: hidden,
                num_heads: heads,
                head_dim,
                is_causal: u32::from(self.config.is_causal),
                num_kv_heads: kv_heads,
                kv_hidden,
                _pad2: 0,
            }),
        );
        ctx.queue.write_buffer(
            &cache.swiglu_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: total_tokens * inter,
                b: 0,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        ctx.queue.write_buffer(
            &cache.pool_params,
            0,
            bytemuck::bytes_of(&PoolParams {
                seq_len: batch_len,
                hidden_size: hidden,
                pooling_mode: match self.config.pooling {
                    PoolingStrategy::Cls => 0,
                    PoolingStrategy::Mean => 1,
                    PoolingStrategy::LastToken => 2,
                },
                skip_l2_norm: u32::from(!normalize),
            }),
        );

        let wg_emb = [hidden.div_ceil(WG_64), total_tokens, 1];
        let wg_i = [(total_tokens * inter).div_ceil(WG_64).min(MAX_WG_1D), 1, 1];
        let wg_split_rope = [(hidden / 2).div_ceil(WG_64), total_tokens, 1];
        let wg_mm_qkv = self.precision.matmul_workgroups(qkv_hidden, total_tokens);
        let wg_mm_hh = self.precision.matmul_workgroups(hidden, total_tokens);
        let wg_mm_hi = self.precision.matmul_workgroups(inter, total_tokens);
        let wg_mm_ih = self.precision.matmul_workgroups(hidden, total_tokens);

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mb-forward-batch"),
            });

        self.kernels
            .embed_lookup
            .encode_bound(&mut encoder, "mb-embed", &cache.embed_bg, wg_emb);
        self.kernels.rms_norm.encode_bound(
            &mut encoder,
            "mb-init-norm",
            &cache.init_norm_bg,
            [total_tokens, 1, 1],
        );

        for bgs in &cache.layer_bgs {
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "mb-qkv", &bgs.qkv, wg_mm_qkv);
            self.kernels.split_qkv_rope.encode_bound(
                &mut encoder,
                "mb-split-qkv-rope",
                &bgs.split_qkv_rope,
                wg_split_rope,
            );
            self.kernels.attention.encode_bound(
                &mut encoder,
                "mb-attn",
                &bgs.attn,
                varlen_attention_workgroups(self.kernels.use_fa2_d64, total_tokens, heads),
            );
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "mb-attn-o", &bgs.attn_o, wg_mm_hh);
            self.kernels.residual_rms_norm_fused.encode_bound(
                &mut encoder,
                "mb-attn-res-ffn-norm",
                &bgs.attn_res_ffn_norm,
                [total_tokens, 1, 1],
            );
            self.kernels.matmul_bias.encode_bound(
                &mut encoder,
                "mb-ffn-gate",
                &bgs.ffn_gate,
                wg_mm_hi,
            );
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "mb-ffn-up", &bgs.ffn_up, wg_mm_hi);
            self.kernels
                .swiglu
                .encode_bound(&mut encoder, "mb-ffn-swiglu", &bgs.ffn_swiglu, wg_i);
            self.kernels.matmul_bias.encode_bound(
                &mut encoder,
                "mb-ffn-down",
                &bgs.ffn_down,
                wg_mm_ih,
            );
            self.kernels.residual_rms_norm_fused.encode_bound(
                &mut encoder,
                "mb-ffn-res-next-norm",
                &bgs.ffn_res_next_norm,
                [total_tokens, 1, 1],
            );
        }

        if return_tokens {
            ctx.queue.submit(Some(encoder.finish()));
            let flat = buffer::readback_f32(
                ctx,
                &cache.token_hidden_buf,
                total_tokens_usize * self.config.hidden_size,
            )?;
            let mut out = Vec::with_capacity(varlen.batch_size);
            for w in varlen.cu_seqlens.windows(2) {
                let s = (w[0] as usize) * self.config.hidden_size;
                let e = (w[1] as usize) * self.config.hidden_size;
                out.push(flat[s..e].to_vec());
            }
            return Ok(out);
        }

        self.kernels.pool_l2.encode_bound(
            &mut encoder,
            "mb-pool",
            &cache.pool_bg,
            [batch_len, 1, 1],
        );

        encoder.copy_buffer_to_buffer(&cache.pooled_buf, 0, &cache.staging_buf, 0, pooled_bytes);
        ctx.queue.submit(Some(encoder.finish()));

        let flat = buffer::map_readback_f32_range(ctx, &cache.staging_buf, pooled_bytes)?;
        Ok(flat
            .chunks(self.config.hidden_size)
            .map(|c| c.to_vec())
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use embedroute_core::{ModernBertLayerWeights, Tensor, TensorShape};

    fn zeros(dims: &[usize]) -> Tensor {
        Tensor::zeros(TensorShape::new(dims.to_vec()).unwrap())
    }

    #[test]
    fn weight_bytes_quantized_smaller_than_f32() {
        let ctx = GpuContext::new().expect("wgpu adapter should initialize");
        let h = 32;
        let kv_h = 16;
        let inter = 64;
        let config = ModernBertConfig {
            vocab_size: 64,
            hidden_size: h,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_kv_heads: 2,
            intermediate_size: inter,
            max_seq_len: 32,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::Mean,
            is_causal: false,
        };
        let weights = ModernBertWeights {
            config,
            word_embeddings: zeros(&[64, h]),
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

        let f32_model =
            GpuModernBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F32)
                .unwrap();
        let i8_model = GpuModernBertModel::from_weights_with_precision(
            &ctx,
            &weights,
            WeightPrecision::I8Packed,
        )
        .unwrap();
        let i4_model = GpuModernBertModel::from_weights_with_precision(
            &ctx,
            &weights,
            WeightPrecision::I4Packed,
        )
        .unwrap();

        assert_eq!(
            f32_model.weight_bytes(),
            weights.weight_bytes() + h * std::mem::size_of::<f32>()
        );
        assert!(i8_model.weight_bytes() > 0);
        assert!(i8_model.weight_bytes() < f32_model.weight_bytes());
        assert!(i4_model.weight_bytes() > 0);
        assert!(i4_model.weight_bytes() < i8_model.weight_bytes());
    }

    #[test]
    fn scratch_bytes_grows_with_capacity_and_matches_breakdown() {
        let ctx = GpuContext::new().expect("wgpu adapter should initialize");
        let h = 32;
        let kv_h = 16;
        let inter = 64;
        let config = ModernBertConfig {
            vocab_size: 64,
            hidden_size: h,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_kv_heads: 2,
            intermediate_size: inter,
            max_seq_len: 32,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::Mean,
            is_causal: false,
        };
        let weights = ModernBertWeights {
            config,
            word_embeddings: zeros(&[64, h]),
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

        let model = GpuModernBertModel::from_weights(&ctx, &weights).unwrap();
        assert_eq!(model.scratch_bytes(), 0);
        let init_bd = model.memory_breakdown();
        assert_eq!(init_bd.weight_bytes, model.weight_bytes());
        assert_eq!(init_bd.scratch_bytes, 0);
        assert_eq!(init_bd.kv_cache_bytes, 0);
        assert_eq!(
            init_bd.peak_vram_estimate_bytes(),
            model.weight_bytes() as u64
        );

        let expected_for = |cap_tokens: usize, cap_batch: usize| -> u64 {
            let u32_b = (cap_tokens * std::mem::size_of::<u32>()) as u64;
            let cu_b = ((cap_batch + 1) * std::mem::size_of::<u32>()) as u64;
            let h_b = (cap_tokens * h * std::mem::size_of::<f32>()) as u64;
            let kv_b = (cap_tokens * kv_h * std::mem::size_of::<f32>()) as u64;
            let qkv_b = (cap_tokens * (h + 2 * kv_h) * std::mem::size_of::<f32>()) as u64;
            let i_b = (cap_tokens * inter * std::mem::size_of::<f32>()) as u64;
            let p_b = (cap_batch * h * std::mem::size_of::<f32>()) as u64;
            let uniforms = (8 * 16 + 2 * 32) as u64;
            3 * u32_b + cu_b + 6 * h_b + 2 * kv_b + qkv_b + 3 * i_b + 2 * p_b + uniforms
        };

        model.forward(&ctx, &[1, 2], &[1, 1]).unwrap();
        let small = model.scratch_bytes();
        assert_eq!(small, expected_for(2, 1));

        model
            .forward_batch(
                &ctx,
                &[
                    (&[1, 2, 3, 4], &[1, 1, 1, 1]),
                    (&[5, 6, 7, 8], &[1, 1, 1, 1]),
                ],
            )
            .unwrap();
        let large = model.scratch_bytes();
        assert_eq!(large, expected_for(8, 2));
        assert!(large > small);

        let bd = model.memory_breakdown();
        assert_eq!(bd.weight_bytes, model.weight_bytes());
        assert_eq!(bd.scratch_bytes, large);
        assert_eq!(bd.kv_cache_bytes, 0);
        assert_eq!(
            bd.peak_vram_estimate_bytes(),
            bd.weight_bytes as u64 + bd.scratch_bytes + bd.kv_cache_bytes
        );
    }
}

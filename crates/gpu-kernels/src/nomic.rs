use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use embedroute_core::{CoreError, NomicConfig, NomicWeights, PoolingStrategy};

use crate::bert::{
    LayerNormParams, MAX_WG_1D, MatmulParams, PoolParams, U32PairParams, WeightPrecision,
    pack_padded_batch, run_chunked_batch, select_matmul_shader, upload_linear_and_bias,
};
use crate::{
    GpuContext, GpuError, buffer, dispatch::CompiledKernel, kernels::attention::AttentionParams,
};

const TILE_SIZE: u32 = 64;
const WG_64: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RopeParams {
    seq_len: u32,
    hidden_size: u32,
    head_dim: u32,
    base_theta: f32,
}

struct NomicKernelCache {
    embed_lookup: CompiledKernel,
    layer_norm: CompiledKernel,
    matmul_bias: CompiledKernel,
    rope: CompiledKernel,
    attention: CompiledKernel,
    vec_add: CompiledKernel,
    swiglu: CompiledKernel,
    pool_l2: CompiledKernel,
}

impl NomicKernelCache {
    fn new(ctx: &GpuContext, precision: WeightPrecision) -> Self {
        let matmul_shader = select_matmul_shader(ctx, precision);
        Self {
            embed_lookup: CompiledKernel::new(
                ctx,
                "nomic-embed-lookup",
                wgpu::include_wgsl!("shaders/nomic_embed_lookup.wgsl"),
            ),
            layer_norm: CompiledKernel::new(
                ctx,
                "nomic-ln",
                wgpu::include_wgsl!("shaders/layer_norm.wgsl"),
            ),
            matmul_bias: CompiledKernel::new(ctx, "nomic-matmul-bias", matmul_shader),
            rope: CompiledKernel::new(ctx, "nomic-rope", wgpu::include_wgsl!("shaders/rope.wgsl")),
            attention: CompiledKernel::new(
                ctx,
                "nomic-attn",
                wgpu::include_wgsl!("shaders/attention.wgsl"),
            ),
            vec_add: CompiledKernel::new(
                ctx,
                "nomic-vec-add",
                wgpu::include_wgsl!("shaders/vec_add.wgsl"),
            ),
            swiglu: CompiledKernel::new(
                ctx,
                "nomic-swiglu",
                wgpu::include_wgsl!("shaders/swiglu.wgsl"),
            ),
            pool_l2: CompiledKernel::new(
                ctx,
                "nomic-pool-l2",
                wgpu::include_wgsl!("shaders/pool_l2.wgsl"),
            ),
        }
    }
}

struct GpuNomicLayerWeights {
    w_q: wgpu::Buffer,
    b_q: wgpu::Buffer,
    w_k: wgpu::Buffer,
    b_k: wgpu::Buffer,
    w_v: wgpu::Buffer,
    b_v: wgpu::Buffer,
    w_o: wgpu::Buffer,
    b_o: wgpu::Buffer,
    attn_ln_gamma: wgpu::Buffer,
    attn_ln_beta: wgpu::Buffer,
    w_gate: wgpu::Buffer,
    b_gate: wgpu::Buffer,
    w_up: wgpu::Buffer,
    b_up: wgpu::Buffer,
    w_down: wgpu::Buffer,
    b_down: wgpu::Buffer,
    ffn_ln_gamma: wgpu::Buffer,
    ffn_ln_beta: wgpu::Buffer,
}

struct NomicLayerBindGroups {
    q_proj: wgpu::BindGroup,
    k_proj: wgpu::BindGroup,
    q_rope: wgpu::BindGroup,
    k_rope: wgpu::BindGroup,
    v_proj: wgpu::BindGroup,
    attn: wgpu::BindGroup,
    attn_o: wgpu::BindGroup,
    attn_res: wgpu::BindGroup,
    attn_ln: wgpu::BindGroup,
    ffn_gate: wgpu::BindGroup,
    ffn_up: wgpu::BindGroup,
    ffn_swiglu: wgpu::BindGroup,
    ffn_down: wgpu::BindGroup,
    ffn_res: wgpu::BindGroup,
    ffn_ln: wgpu::BindGroup,
}

struct NomicScratchCache {
    capacity_tokens: usize,
    capacity_batch: usize,
    ids_buf: wgpu::Buffer,
    mask_buf: wgpu::Buffer,
    pooled_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    emb_params: wgpu::Buffer,
    ln_params: wgpu::Buffer,
    mm_hh_params: wgpu::Buffer,
    mm_hi_params: wgpu::Buffer,
    mm_ih_params: wgpu::Buffer,
    rope_params: wgpu::Buffer,
    attn_params: wgpu::Buffer,
    vec_h_params: wgpu::Buffer,
    swiglu_params: wgpu::Buffer,
    pool_params: wgpu::Buffer,
    embed_bg: wgpu::BindGroup,
    emb_ln_bg: wgpu::BindGroup,
    layer_bgs: Vec<NomicLayerBindGroups>,
    pool_bg: wgpu::BindGroup,
}

impl NomicScratchCache {
    fn new(
        ctx: &GpuContext,
        model: &GpuNomicModel,
        capacity_tokens: usize,
        capacity_batch: usize,
    ) -> Self {
        let hidden = model.config.hidden_size;
        let inter = model.config.intermediate_size;
        let u32_bytes = (capacity_tokens * std::mem::size_of::<u32>()) as u64;
        let hidden_bytes = (capacity_tokens * hidden * std::mem::size_of::<f32>()) as u64;
        let inter_bytes = (capacity_tokens * inter * std::mem::size_of::<f32>()) as u64;
        let pooled_bytes = (capacity_batch * hidden * std::mem::size_of::<f32>()) as u64;

        let ids_buf = buffer::storage_dst_buffer(ctx, "nomic-ids", u32_bytes);
        let mask_buf = buffer::storage_dst_buffer(ctx, "nomic-mask", u32_bytes);
        let hidden_a = buffer::storage_rw_buffer(ctx, "nomic-ha", hidden_bytes);
        let hidden_b = buffer::storage_rw_buffer(ctx, "nomic-hb", hidden_bytes);
        let q_raw = buffer::storage_rw_buffer(ctx, "nomic-q-raw", hidden_bytes);
        let k_raw = buffer::storage_rw_buffer(ctx, "nomic-k-raw", hidden_bytes);
        let q_rot = buffer::storage_rw_buffer(ctx, "nomic-q-rot", hidden_bytes);
        let k_rot = buffer::storage_rw_buffer(ctx, "nomic-k-rot", hidden_bytes);
        let v_buf = buffer::storage_rw_buffer(ctx, "nomic-v", hidden_bytes);
        let attn_buf = buffer::storage_rw_buffer(ctx, "nomic-attn", hidden_bytes);
        let proj_buf = buffer::storage_rw_buffer(ctx, "nomic-proj", hidden_bytes);
        let gate_buf = buffer::storage_rw_buffer(ctx, "nomic-gate", inter_bytes);
        let up_buf = buffer::storage_rw_buffer(ctx, "nomic-up", inter_bytes);
        let ffn_mid = buffer::storage_rw_buffer(ctx, "nomic-mid", inter_bytes);
        let pooled_buf = buffer::storage_rw_buffer(ctx, "nomic-pooled", pooled_bytes);
        let staging_buf = buffer::staging_read_buffer(ctx, "nomic-staging", pooled_bytes);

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
        let emb_params = buffer::uniform_buffer(ctx, "nomic-emb-p", &zero_pair);
        let ln_params = buffer::uniform_buffer(
            ctx,
            "nomic-ln-p",
            &LayerNormParams {
                rows: 0,
                cols: 0,
                eps: model.config.layer_norm_eps,
                _pad: 0,
            },
        );
        let mm_hh_params = buffer::uniform_buffer(ctx, "nomic-mm-hh", &zero_mm);
        let mm_hi_params = buffer::uniform_buffer(ctx, "nomic-mm-hi", &zero_mm);
        let mm_ih_params = buffer::uniform_buffer(ctx, "nomic-mm-ih", &zero_mm);
        let rope_params = buffer::uniform_buffer(
            ctx,
            "nomic-rope-p",
            &RopeParams {
                seq_len: 0,
                hidden_size: 0,
                head_dim: 0,
                base_theta: model.config.rope_theta,
            },
        );
        let attn_params = buffer::uniform_buffer(
            ctx,
            "nomic-attn-p",
            &AttentionParams {
                seq_len: 0,
                hidden_size: 0,
                num_heads: 0,
                head_dim: 0,
            },
        );
        let vec_h_params = buffer::uniform_buffer(ctx, "nomic-vec-p", &zero_pair);
        let swiglu_params = buffer::uniform_buffer(ctx, "nomic-swiglu-p", &zero_pair);
        let pool_params = buffer::uniform_buffer(
            ctx,
            "nomic-pool-p",
            &PoolParams {
                seq_len: 0,
                hidden_size: 0,
                pooling_mode: 0,
                _pad: 0,
            },
        );

        let embed_bg = model.kernels.embed_lookup.bind(
            ctx,
            "nomic-embed",
            &[
                &emb_params,
                &ids_buf,
                &model.word_embeddings,
                &model.token_type_embeddings,
                &hidden_b,
            ],
        );
        let emb_ln_bg = model.kernels.layer_norm.bind(
            ctx,
            "nomic-emb-ln",
            &[
                &ln_params,
                &hidden_b,
                &model.emb_ln_gamma,
                &model.emb_ln_beta,
                &hidden_a,
            ],
        );

        let layer_bgs = model
            .layers
            .iter()
            .map(|layer| NomicLayerBindGroups {
                q_proj: model.kernels.matmul_bias.bind(
                    ctx,
                    "nomic-q-proj",
                    &[&mm_hh_params, &hidden_a, &layer.w_q, &layer.b_q, &q_raw],
                ),
                k_proj: model.kernels.matmul_bias.bind(
                    ctx,
                    "nomic-k-proj",
                    &[&mm_hh_params, &hidden_a, &layer.w_k, &layer.b_k, &k_raw],
                ),
                q_rope: model.kernels.rope.bind(
                    ctx,
                    "nomic-q-rope",
                    &[&rope_params, &q_raw, &q_rot],
                ),
                k_rope: model.kernels.rope.bind(
                    ctx,
                    "nomic-k-rope",
                    &[&rope_params, &k_raw, &k_rot],
                ),
                v_proj: model.kernels.matmul_bias.bind(
                    ctx,
                    "nomic-v-proj",
                    &[&mm_hh_params, &hidden_a, &layer.w_v, &layer.b_v, &v_buf],
                ),
                attn: model.kernels.attention.bind(
                    ctx,
                    "nomic-attn",
                    &[&attn_params, &q_rot, &k_rot, &v_buf, &mask_buf, &attn_buf],
                ),
                attn_o: model.kernels.matmul_bias.bind(
                    ctx,
                    "nomic-o",
                    &[&mm_hh_params, &attn_buf, &layer.w_o, &layer.b_o, &proj_buf],
                ),
                attn_res: model.kernels.vec_add.bind(
                    ctx,
                    "nomic-attn-res",
                    &[&vec_h_params, &hidden_a, &proj_buf, &hidden_b],
                ),
                attn_ln: model.kernels.layer_norm.bind(
                    ctx,
                    "nomic-attn-ln",
                    &[
                        &ln_params,
                        &hidden_b,
                        &layer.attn_ln_gamma,
                        &layer.attn_ln_beta,
                        &hidden_a,
                    ],
                ),
                ffn_gate: model.kernels.matmul_bias.bind(
                    ctx,
                    "nomic-gate",
                    &[
                        &mm_hi_params,
                        &hidden_a,
                        &layer.w_gate,
                        &layer.b_gate,
                        &gate_buf,
                    ],
                ),
                ffn_up: model.kernels.matmul_bias.bind(
                    ctx,
                    "nomic-up",
                    &[&mm_hi_params, &hidden_a, &layer.w_up, &layer.b_up, &up_buf],
                ),
                ffn_swiglu: model.kernels.swiglu.bind(
                    ctx,
                    "nomic-swiglu",
                    &[&swiglu_params, &gate_buf, &up_buf, &ffn_mid],
                ),
                ffn_down: model.kernels.matmul_bias.bind(
                    ctx,
                    "nomic-down",
                    &[
                        &mm_ih_params,
                        &ffn_mid,
                        &layer.w_down,
                        &layer.b_down,
                        &proj_buf,
                    ],
                ),
                ffn_res: model.kernels.vec_add.bind(
                    ctx,
                    "nomic-ffn-res",
                    &[&vec_h_params, &hidden_a, &proj_buf, &hidden_b],
                ),
                ffn_ln: model.kernels.layer_norm.bind(
                    ctx,
                    "nomic-ffn-ln",
                    &[
                        &ln_params,
                        &hidden_b,
                        &layer.ffn_ln_gamma,
                        &layer.ffn_ln_beta,
                        &hidden_a,
                    ],
                ),
            })
            .collect();

        let pool_bg = model.kernels.pool_l2.bind(
            ctx,
            "nomic-pool",
            &[&pool_params, &hidden_a, &mask_buf, &pooled_buf],
        );

        Self {
            capacity_tokens,
            capacity_batch,
            ids_buf,
            mask_buf,
            pooled_buf,
            staging_buf,
            emb_params,
            ln_params,
            mm_hh_params,
            mm_hi_params,
            mm_ih_params,
            rope_params,
            attn_params,
            vec_h_params,
            swiglu_params,
            pool_params,
            embed_bg,
            emb_ln_bg,
            layer_bgs,
            pool_bg,
        }
    }
}

pub struct GpuNomicModel {
    config: NomicConfig,
    precision: WeightPrecision,
    kernels: NomicKernelCache,
    word_embeddings: wgpu::Buffer,
    token_type_embeddings: wgpu::Buffer,
    emb_ln_gamma: wgpu::Buffer,
    emb_ln_beta: wgpu::Buffer,
    layers: Vec<GpuNomicLayerWeights>,
    scratch: Mutex<Option<NomicScratchCache>>,
}

impl GpuNomicModel {
    pub fn from_weights(ctx: &GpuContext, weights: &NomicWeights) -> Result<Self, GpuError> {
        Self::from_weights_with_precision(ctx, weights, WeightPrecision::F32)
    }

    pub fn from_weights_with_precision(
        ctx: &GpuContext,
        weights: &NomicWeights,
        precision: WeightPrecision,
    ) -> Result<Self, GpuError> {
        weights.config.validate()?;
        let head_dim = weights.config.hidden_size / weights.config.num_attention_heads;
        if head_dim > 256 {
            return Err(CoreError::InvalidConfig(format!(
                "head_dim {head_dim} exceeds WGSL shared scratch limit 256"
            ))
            .into());
        }

        let kernels = NomicKernelCache::new(ctx, precision);
        let word_embeddings =
            buffer::storage_read_f32(ctx, "nomic-word", weights.word_embeddings.as_slice());
        let token_type_embeddings =
            buffer::storage_read_f32(ctx, "nomic-type", weights.token_type_embeddings.as_slice());
        let emb_ln_gamma =
            buffer::storage_read_f32(ctx, "nomic-ln-g", weights.emb_ln_gamma.as_slice());
        let emb_ln_beta =
            buffer::storage_read_f32(ctx, "nomic-ln-b", weights.emb_ln_beta.as_slice());

        let mut layers = Vec::with_capacity(weights.layers.len());
        for (i, l) in weights.layers.iter().enumerate() {
            let (w_q, b_q, _) = upload_linear_and_bias(
                ctx,
                &format!("nl{i}-wq"),
                &format!("nl{i}-bq"),
                &l.w_q,
                &l.b_q,
                precision,
            )?;
            let (w_k, b_k, _) = upload_linear_and_bias(
                ctx,
                &format!("nl{i}-wk"),
                &format!("nl{i}-bk"),
                &l.w_k,
                &l.b_k,
                precision,
            )?;
            let (w_v, b_v, _) = upload_linear_and_bias(
                ctx,
                &format!("nl{i}-wv"),
                &format!("nl{i}-bv"),
                &l.w_v,
                &l.b_v,
                precision,
            )?;
            let (w_o, b_o, _) = upload_linear_and_bias(
                ctx,
                &format!("nl{i}-wo"),
                &format!("nl{i}-bo"),
                &l.w_o,
                &l.b_o,
                precision,
            )?;
            let (w_gate, b_gate, _) = upload_linear_and_bias(
                ctx,
                &format!("nl{i}-wg"),
                &format!("nl{i}-bg"),
                &l.w_gate,
                &l.b_gate,
                precision,
            )?;
            let (w_up, b_up, _) = upload_linear_and_bias(
                ctx,
                &format!("nl{i}-wu"),
                &format!("nl{i}-bu"),
                &l.w_up,
                &l.b_up,
                precision,
            )?;
            let (w_down, b_down, _) = upload_linear_and_bias(
                ctx,
                &format!("nl{i}-wd"),
                &format!("nl{i}-bd"),
                &l.w_down,
                &l.b_down,
                precision,
            )?;

            layers.push(GpuNomicLayerWeights {
                w_q,
                b_q,
                w_k,
                b_k,
                w_v,
                b_v,
                w_o,
                b_o,
                attn_ln_gamma: buffer::storage_read_f32(
                    ctx,
                    &format!("nl{i}-n1g"),
                    l.attn_ln_gamma.as_slice(),
                ),
                attn_ln_beta: buffer::storage_read_f32(
                    ctx,
                    &format!("nl{i}-n1b"),
                    l.attn_ln_beta.as_slice(),
                ),
                w_gate,
                b_gate,
                w_up,
                b_up,
                w_down,
                b_down,
                ffn_ln_gamma: buffer::storage_read_f32(
                    ctx,
                    &format!("nl{i}-n2g"),
                    l.ffn_ln_gamma.as_slice(),
                ),
                ffn_ln_beta: buffer::storage_read_f32(
                    ctx,
                    &format!("nl{i}-n2b"),
                    l.ffn_ln_beta.as_slice(),
                ),
            });
        }

        Ok(Self {
            config: weights.config.clone(),
            precision,
            kernels,
            word_embeddings,
            token_type_embeddings,
            emb_ln_gamma,
            emb_ln_beta,
            layers,
            scratch: Mutex::new(None),
        })
    }

    pub fn forward(
        &self,
        ctx: &GpuContext,
        input_ids: &[u32],
        attention_mask: &[u32],
    ) -> Result<Vec<f32>, GpuError> {
        self.forward_batch(ctx, &[(input_ids, attention_mask)])?
            .into_iter()
            .next()
            .ok_or(GpuError::ScratchPoisoned)
    }

    pub fn forward_batch(
        &self,
        ctx: &GpuContext,
        batch: &[(&[u32], &[u32])],
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        run_chunked_batch(batch, |chunk| self.forward_batch_chunk(ctx, chunk))
    }

    fn forward_batch_chunk(
        &self,
        ctx: &GpuContext,
        batch: &[(&[u32], &[u32])],
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let padded = pack_padded_batch(batch, self.config.max_seq_len, self.config.vocab_size)?;
        let total_tokens_usize = padded.batch_size * padded.max_seq;

        let batch_len = u32::try_from(padded.batch_size)
            .map_err(|_| GpuError::LengthOverflow(padded.batch_size))?;
        let seq_len =
            u32::try_from(padded.max_seq).map_err(|_| GpuError::LengthOverflow(padded.max_seq))?;
        let total_tokens = u32::try_from(total_tokens_usize)
            .map_err(|_| GpuError::LengthOverflow(total_tokens_usize))?;
        let hidden = u32::try_from(self.config.hidden_size)
            .map_err(|_| GpuError::LengthOverflow(self.config.hidden_size))?;
        let inter = u32::try_from(self.config.intermediate_size)
            .map_err(|_| GpuError::LengthOverflow(self.config.intermediate_size))?;
        let heads = u32::try_from(self.config.num_attention_heads)
            .map_err(|_| GpuError::LengthOverflow(self.config.num_attention_heads))?;
        let head_dim = hidden / heads;
        let pooled_bytes =
            (padded.batch_size * self.config.hidden_size * std::mem::size_of::<f32>()) as u64;

        let mut guard = self.scratch.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let needs_alloc = guard.as_ref().is_none_or(|cache| {
            cache.capacity_tokens < total_tokens_usize || cache.capacity_batch < padded.batch_size
        });
        if needs_alloc {
            let cap_tokens = guard
                .as_ref()
                .map_or(0, |c| c.capacity_tokens)
                .max(total_tokens_usize.next_power_of_two());
            let cap_batch = guard
                .as_ref()
                .map_or(0, |c| c.capacity_batch)
                .max(padded.batch_size.next_power_of_two());
            *guard = Some(NomicScratchCache::new(ctx, self, cap_tokens, cap_batch));
        }
        let cache = guard.as_ref().expect("nomic scratch initialized");

        ctx.queue
            .write_buffer(&cache.ids_buf, 0, bytemuck::cast_slice(&padded.padded_ids));
        ctx.queue.write_buffer(
            &cache.mask_buf,
            0,
            bytemuck::cast_slice(&padded.padded_mask),
        );
        ctx.queue.write_buffer(
            &cache.emb_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: seq_len,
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
                eps: self.config.layer_norm_eps,
                _pad: 0,
            }),
        );
        let cols_per_word = if self.precision == WeightPrecision::I8Packed {
            4
        } else {
            2
        };
        ctx.queue.write_buffer(
            &cache.mm_hh_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: total_tokens,
                n: hidden,
                k: hidden,
                n_pairs: hidden.div_ceil(cols_per_word),
            }),
        );
        ctx.queue.write_buffer(
            &cache.mm_hi_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: total_tokens,
                n: inter,
                k: hidden,
                n_pairs: inter.div_ceil(cols_per_word),
            }),
        );
        ctx.queue.write_buffer(
            &cache.mm_ih_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: total_tokens,
                n: hidden,
                k: inter,
                n_pairs: hidden.div_ceil(cols_per_word),
            }),
        );
        ctx.queue.write_buffer(
            &cache.rope_params,
            0,
            bytemuck::bytes_of(&RopeParams {
                seq_len,
                hidden_size: hidden,
                head_dim,
                base_theta: self.config.rope_theta,
            }),
        );
        ctx.queue.write_buffer(
            &cache.attn_params,
            0,
            bytemuck::bytes_of(&AttentionParams {
                seq_len,
                hidden_size: hidden,
                num_heads: heads,
                head_dim,
            }),
        );
        ctx.queue.write_buffer(
            &cache.vec_h_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: total_tokens * hidden,
                b: 0,
                _pad0: 0,
                _pad1: 0,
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
                seq_len,
                hidden_size: hidden,
                pooling_mode: match self.config.pooling {
                    PoolingStrategy::Cls => 0,
                    PoolingStrategy::Mean => 1,
                },
                _pad: 0,
            }),
        );

        let wg_emb = [(seq_len * hidden).div_ceil(WG_64), batch_len, 1];
        let wg_h = [(total_tokens * hidden).div_ceil(WG_64).min(MAX_WG_1D), 1, 1];
        let wg_i = [(total_tokens * inter).div_ceil(WG_64).min(MAX_WG_1D), 1, 1];
        let wg_rope = [(seq_len * (hidden / 2)).div_ceil(WG_64), batch_len, 1];
        let wg_mm_hh = [
            hidden.div_ceil(TILE_SIZE),
            total_tokens.div_ceil(TILE_SIZE),
            1,
        ];
        let wg_mm_hi = [
            inter.div_ceil(TILE_SIZE),
            total_tokens.div_ceil(TILE_SIZE),
            1,
        ];
        let wg_mm_ih = [
            hidden.div_ceil(TILE_SIZE),
            total_tokens.div_ceil(TILE_SIZE),
            1,
        ];

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nomic-forward-batch"),
            });

        self.kernels.embed_lookup.encode_bound(
            &mut encoder,
            "nomic-embed",
            &cache.embed_bg,
            wg_emb,
        );
        self.kernels.layer_norm.encode_bound(
            &mut encoder,
            "nomic-emb-ln",
            &cache.emb_ln_bg,
            [total_tokens, 1, 1],
        );

        for bgs in &cache.layer_bgs {
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "q-proj", &bgs.q_proj, wg_mm_hh);
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "k-proj", &bgs.k_proj, wg_mm_hh);
            self.kernels
                .rope
                .encode_bound(&mut encoder, "q-rope", &bgs.q_rope, wg_rope);
            self.kernels
                .rope
                .encode_bound(&mut encoder, "k-rope", &bgs.k_rope, wg_rope);
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "v-proj", &bgs.v_proj, wg_mm_hh);
            self.kernels.attention.encode_bound(
                &mut encoder,
                "attn",
                &bgs.attn,
                [seq_len, heads, batch_len],
            );
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "attn-o", &bgs.attn_o, wg_mm_hh);
            self.kernels
                .vec_add
                .encode_bound(&mut encoder, "attn-res", &bgs.attn_res, wg_h);
            self.kernels.layer_norm.encode_bound(
                &mut encoder,
                "attn-ln",
                &bgs.attn_ln,
                [total_tokens, 1, 1],
            );
            self.kernels.matmul_bias.encode_bound(
                &mut encoder,
                "ffn-gate",
                &bgs.ffn_gate,
                wg_mm_hi,
            );
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "ffn-up", &bgs.ffn_up, wg_mm_hi);
            self.kernels
                .swiglu
                .encode_bound(&mut encoder, "ffn-swiglu", &bgs.ffn_swiglu, wg_i);
            self.kernels.matmul_bias.encode_bound(
                &mut encoder,
                "ffn-down",
                &bgs.ffn_down,
                wg_mm_ih,
            );
            self.kernels
                .vec_add
                .encode_bound(&mut encoder, "ffn-res", &bgs.ffn_res, wg_h);
            self.kernels.layer_norm.encode_bound(
                &mut encoder,
                "ffn-ln",
                &bgs.ffn_ln,
                [total_tokens, 1, 1],
            );
        }

        self.kernels.pool_l2.encode_bound(
            &mut encoder,
            "nomic-pool",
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

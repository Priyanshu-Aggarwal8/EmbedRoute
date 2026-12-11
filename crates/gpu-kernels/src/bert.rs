use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use embedroute_core::{
    BertConfig, BertWeights, CoreError, PoolingStrategy, Tensor, pack_f16_matrix_row_major,
};

use crate::{
    GpuContext, GpuError, buffer, dispatch::CompiledKernel, kernels::attention::AttentionParams,
};

const TILE_SIZE: u32 = 64;
const WG_64: u32 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPrecision {
    F32,
    F16Packed,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct U32PairParams {
    pub a: u32,
    pub b: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct MatmulParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub n_pairs: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct LayerNormParams {
    pub rows: u32,
    pub cols: u32,
    pub eps: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct PoolParams {
    pub seq_len: u32,
    pub hidden_size: u32,
    pub pooling_mode: u32,
    pub _pad: u32,
}

pub(crate) fn upload_linear_weight(
    ctx: &GpuContext,
    label: &str,
    tensor: &Tensor,
    precision: WeightPrecision,
) -> Result<(wgpu::Buffer, usize), GpuError> {
    match precision {
        WeightPrecision::F32 => {
            let slice = tensor.as_slice();
            let bytes = std::mem::size_of_val(slice);
            Ok((buffer::storage_read_f32(ctx, label, slice), bytes))
        }
        WeightPrecision::F16Packed => {
            let (packed, _) = pack_f16_matrix_row_major(tensor)?;
            let bytes = std::mem::size_of_val(packed.as_slice());
            Ok((buffer::storage_read_u32(ctx, label, &packed), bytes))
        }
    }
}

struct KernelCache {
    embed_lookup: CompiledKernel,
    layer_norm: CompiledKernel,
    matmul_bias: CompiledKernel,
    attention: CompiledKernel,
    vec_add: CompiledKernel,
    gelu: CompiledKernel,
    pool_l2: CompiledKernel,
}

impl KernelCache {
    fn new(ctx: &GpuContext, precision: WeightPrecision) -> Self {
        let matmul_shader = match precision {
            WeightPrecision::F32 => wgpu::include_wgsl!("shaders/matmul_bias.wgsl"),
            WeightPrecision::F16Packed => wgpu::include_wgsl!("shaders/matmul_bias_f16.wgsl"),
        };
        Self {
            embed_lookup: CompiledKernel::new(
                ctx,
                "embed-lookup",
                wgpu::include_wgsl!("shaders/embed_lookup.wgsl"),
            ),
            layer_norm: CompiledKernel::new(
                ctx,
                "layer-norm",
                wgpu::include_wgsl!("shaders/layer_norm.wgsl"),
            ),
            matmul_bias: CompiledKernel::new(ctx, "matmul-bias", matmul_shader),
            attention: CompiledKernel::new(
                ctx,
                "attention",
                wgpu::include_wgsl!("shaders/attention.wgsl"),
            ),
            vec_add: CompiledKernel::new(
                ctx,
                "vec-add",
                wgpu::include_wgsl!("shaders/vec_add.wgsl"),
            ),
            gelu: CompiledKernel::new(ctx, "gelu", wgpu::include_wgsl!("shaders/gelu.wgsl")),
            pool_l2: CompiledKernel::new(
                ctx,
                "pool-l2",
                wgpu::include_wgsl!("shaders/pool_l2.wgsl"),
            ),
        }
    }
}

struct GpuLayerWeights {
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
    w_1: wgpu::Buffer,
    b_1: wgpu::Buffer,
    w_2: wgpu::Buffer,
    b_2: wgpu::Buffer,
    ffn_ln_gamma: wgpu::Buffer,
    ffn_ln_beta: wgpu::Buffer,
}

struct LayerBindGroups {
    q: wgpu::BindGroup,
    k: wgpu::BindGroup,
    v: wgpu::BindGroup,
    attn: wgpu::BindGroup,
    attn_o: wgpu::BindGroup,
    attn_res: wgpu::BindGroup,
    attn_ln: wgpu::BindGroup,
    ffn_w1: wgpu::BindGroup,
    ffn_gelu: wgpu::BindGroup,
    ffn_w2: wgpu::BindGroup,
    ffn_res: wgpu::BindGroup,
    ffn_ln: wgpu::BindGroup,
}

struct ScratchCache {
    capacity_seq: usize,
    ids_buf: wgpu::Buffer,
    mask_buf: wgpu::Buffer,
    pooled_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    emb_params: wgpu::Buffer,
    ln_params: wgpu::Buffer,
    mm_hh_params: wgpu::Buffer,
    mm_hi_params: wgpu::Buffer,
    mm_ih_params: wgpu::Buffer,
    attn_params: wgpu::Buffer,
    vec_h_params: wgpu::Buffer,
    gelu_params: wgpu::Buffer,
    pool_params: wgpu::Buffer,
    embed_bg: wgpu::BindGroup,
    emb_ln_bg: wgpu::BindGroup,
    layer_bgs: Vec<LayerBindGroups>,
    pool_bg: wgpu::BindGroup,
}

impl ScratchCache {
    fn new(ctx: &GpuContext, model: &GpuBertModel, capacity_seq: usize) -> Self {
        let hidden = model.config.hidden_size;
        let inter = model.config.intermediate_size;
        let u32_bytes = (capacity_seq * std::mem::size_of::<u32>()) as u64;
        let hidden_bytes = (capacity_seq * hidden * std::mem::size_of::<f32>()) as u64;
        let inter_bytes = (capacity_seq * inter * std::mem::size_of::<f32>()) as u64;
        let pooled_bytes = (hidden * std::mem::size_of::<f32>()) as u64;

        let ids_buf = buffer::storage_dst_buffer(ctx, "input-ids", u32_bytes);
        let mask_buf = buffer::storage_dst_buffer(ctx, "attn-mask", u32_bytes);
        let hidden_a = buffer::storage_rw_buffer(ctx, "hidden-a", hidden_bytes);
        let hidden_b = buffer::storage_rw_buffer(ctx, "hidden-b", hidden_bytes);
        let q_buf = buffer::storage_rw_buffer(ctx, "q-buf", hidden_bytes);
        let k_buf = buffer::storage_rw_buffer(ctx, "k-buf", hidden_bytes);
        let v_buf = buffer::storage_rw_buffer(ctx, "v-buf", hidden_bytes);
        let attn_buf = buffer::storage_rw_buffer(ctx, "attn-buf", hidden_bytes);
        let proj_buf = buffer::storage_rw_buffer(ctx, "proj-buf", hidden_bytes);
        let ffn_a = buffer::storage_rw_buffer(ctx, "ffn-a", inter_bytes);
        let ffn_b = buffer::storage_rw_buffer(ctx, "ffn-b", inter_bytes);
        let pooled_buf = buffer::storage_rw_buffer(ctx, "pooled-out", pooled_bytes);
        let staging_buf = buffer::staging_read_buffer(ctx, "pooled-staging", pooled_bytes);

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
        let emb_params = buffer::uniform_buffer(ctx, "emb-params", &zero_pair);
        let ln_params = buffer::uniform_buffer(
            ctx,
            "ln-params",
            &LayerNormParams {
                rows: 0,
                cols: 0,
                eps: model.config.layer_norm_eps,
                _pad: 0,
            },
        );
        let mm_hh_params = buffer::uniform_buffer(ctx, "mm-hh-params", &zero_mm);
        let mm_hi_params = buffer::uniform_buffer(ctx, "mm-hi-params", &zero_mm);
        let mm_ih_params = buffer::uniform_buffer(ctx, "mm-ih-params", &zero_mm);
        let attn_params = buffer::uniform_buffer(
            ctx,
            "attn-params",
            &AttentionParams {
                seq_len: 0,
                hidden_size: 0,
                num_heads: 0,
                head_dim: 0,
            },
        );
        let vec_h_params = buffer::uniform_buffer(ctx, "vec-h-params", &zero_pair);
        let gelu_params = buffer::uniform_buffer(ctx, "gelu-params", &zero_pair);
        let pool_params = buffer::uniform_buffer(
            ctx,
            "pool-params",
            &PoolParams {
                seq_len: 0,
                hidden_size: 0,
                pooling_mode: 0,
                _pad: 0,
            },
        );

        let embed_bg = model.kernels.embed_lookup.bind(
            ctx,
            "embed-lookup",
            &[
                &emb_params,
                &ids_buf,
                &model.word_embeddings,
                &model.position_embeddings,
                &model.token_type_embeddings,
                &hidden_b,
            ],
        );
        let emb_ln_bg = model.kernels.layer_norm.bind(
            ctx,
            "emb-ln",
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
            .map(|layer| LayerBindGroups {
                q: model.kernels.matmul_bias.bind(
                    ctx,
                    "q",
                    &[&mm_hh_params, &hidden_a, &layer.w_q, &layer.b_q, &q_buf],
                ),
                k: model.kernels.matmul_bias.bind(
                    ctx,
                    "k",
                    &[&mm_hh_params, &hidden_a, &layer.w_k, &layer.b_k, &k_buf],
                ),
                v: model.kernels.matmul_bias.bind(
                    ctx,
                    "v",
                    &[&mm_hh_params, &hidden_a, &layer.w_v, &layer.b_v, &v_buf],
                ),
                attn: model.kernels.attention.bind(
                    ctx,
                    "attn",
                    &[&attn_params, &q_buf, &k_buf, &v_buf, &mask_buf, &attn_buf],
                ),
                attn_o: model.kernels.matmul_bias.bind(
                    ctx,
                    "attn-o",
                    &[&mm_hh_params, &attn_buf, &layer.w_o, &layer.b_o, &proj_buf],
                ),
                attn_res: model.kernels.vec_add.bind(
                    ctx,
                    "attn-res",
                    &[&vec_h_params, &hidden_a, &proj_buf, &hidden_b],
                ),
                attn_ln: model.kernels.layer_norm.bind(
                    ctx,
                    "attn-ln",
                    &[
                        &ln_params,
                        &hidden_b,
                        &layer.attn_ln_gamma,
                        &layer.attn_ln_beta,
                        &hidden_a,
                    ],
                ),
                ffn_w1: model.kernels.matmul_bias.bind(
                    ctx,
                    "ffn-w1",
                    &[&mm_hi_params, &hidden_a, &layer.w_1, &layer.b_1, &ffn_a],
                ),
                ffn_gelu: model
                    .kernels
                    .gelu
                    .bind(ctx, "ffn-gelu", &[&gelu_params, &ffn_a, &ffn_b]),
                ffn_w2: model.kernels.matmul_bias.bind(
                    ctx,
                    "ffn-w2",
                    &[&mm_ih_params, &ffn_b, &layer.w_2, &layer.b_2, &proj_buf],
                ),
                ffn_res: model.kernels.vec_add.bind(
                    ctx,
                    "ffn-res",
                    &[&vec_h_params, &hidden_a, &proj_buf, &hidden_b],
                ),
                ffn_ln: model.kernels.layer_norm.bind(
                    ctx,
                    "ffn-ln",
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
            "pool-l2",
            &[&pool_params, &hidden_a, &mask_buf, &pooled_buf],
        );

        Self {
            capacity_seq,
            ids_buf,
            mask_buf,
            pooled_buf,
            staging_buf,
            emb_params,
            ln_params,
            mm_hh_params,
            mm_hi_params,
            mm_ih_params,
            attn_params,
            vec_h_params,
            gelu_params,
            pool_params,
            embed_bg,
            emb_ln_bg,
            layer_bgs,
            pool_bg,
        }
    }
}

pub struct GpuBertModel {
    config: BertConfig,
    weight_bytes: usize,
    kernels: KernelCache,
    word_embeddings: wgpu::Buffer,
    position_embeddings: wgpu::Buffer,
    token_type_embeddings: wgpu::Buffer,
    emb_ln_gamma: wgpu::Buffer,
    emb_ln_beta: wgpu::Buffer,
    layers: Vec<GpuLayerWeights>,
    scratch: Mutex<Option<ScratchCache>>,
}

impl GpuBertModel {
    pub fn from_weights(ctx: &GpuContext, weights: &BertWeights) -> Result<Self, GpuError> {
        Self::from_weights_with_precision(ctx, weights, WeightPrecision::F32)
    }

    pub fn from_weights_with_precision(
        ctx: &GpuContext,
        weights: &BertWeights,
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

        let kernels = KernelCache::new(ctx, precision);
        let mut total_bytes = 0_usize;

        let word_embeddings =
            buffer::storage_read_f32(ctx, "word-emb", weights.word_embeddings.as_slice());
        total_bytes += std::mem::size_of_val(weights.word_embeddings.as_slice());
        let position_embeddings =
            buffer::storage_read_f32(ctx, "pos-emb", weights.position_embeddings.as_slice());
        total_bytes += std::mem::size_of_val(weights.position_embeddings.as_slice());
        let token_type_embeddings =
            buffer::storage_read_f32(ctx, "type-emb", weights.token_type_embeddings.as_slice());
        total_bytes += std::mem::size_of_val(weights.token_type_embeddings.as_slice());
        let emb_ln_gamma =
            buffer::storage_read_f32(ctx, "emb-ln-gamma", weights.emb_ln_gamma.as_slice());
        let emb_ln_beta =
            buffer::storage_read_f32(ctx, "emb-ln-beta", weights.emb_ln_beta.as_slice());

        let mut layers = Vec::with_capacity(weights.layers.len());
        for (i, l) in weights.layers.iter().enumerate() {
            let (w_q, bq_bytes) =
                upload_linear_weight(ctx, &format!("l{i}-wq"), &l.w_q, precision)?;
            let (w_k, bk_bytes) =
                upload_linear_weight(ctx, &format!("l{i}-wk"), &l.w_k, precision)?;
            let (w_v, bv_bytes) =
                upload_linear_weight(ctx, &format!("l{i}-wv"), &l.w_v, precision)?;
            let (w_o, bo_bytes) =
                upload_linear_weight(ctx, &format!("l{i}-wo"), &l.w_o, precision)?;
            let (w_1, b1_bytes) =
                upload_linear_weight(ctx, &format!("l{i}-w1"), &l.w_1, precision)?;
            let (w_2, b2_bytes) =
                upload_linear_weight(ctx, &format!("l{i}-w2"), &l.w_2, precision)?;
            total_bytes += bq_bytes + bk_bytes + bv_bytes + bo_bytes + b1_bytes + b2_bytes;

            layers.push(GpuLayerWeights {
                w_q,
                b_q: buffer::storage_read_f32(ctx, &format!("l{i}-bq"), l.b_q.as_slice()),
                w_k,
                b_k: buffer::storage_read_f32(ctx, &format!("l{i}-bk"), l.b_k.as_slice()),
                w_v,
                b_v: buffer::storage_read_f32(ctx, &format!("l{i}-bv"), l.b_v.as_slice()),
                w_o,
                b_o: buffer::storage_read_f32(ctx, &format!("l{i}-bo"), l.b_o.as_slice()),
                attn_ln_gamma: buffer::storage_read_f32(
                    ctx,
                    &format!("l{i}-aln-g"),
                    l.attn_ln_gamma.as_slice(),
                ),
                attn_ln_beta: buffer::storage_read_f32(
                    ctx,
                    &format!("l{i}-aln-b"),
                    l.attn_ln_beta.as_slice(),
                ),
                w_1,
                b_1: buffer::storage_read_f32(ctx, &format!("l{i}-b1"), l.b_1.as_slice()),
                w_2,
                b_2: buffer::storage_read_f32(ctx, &format!("l{i}-b2"), l.b_2.as_slice()),
                ffn_ln_gamma: buffer::storage_read_f32(
                    ctx,
                    &format!("l{i}-fln-g"),
                    l.ffn_ln_gamma.as_slice(),
                ),
                ffn_ln_beta: buffer::storage_read_f32(
                    ctx,
                    &format!("l{i}-fln-b"),
                    l.ffn_ln_beta.as_slice(),
                ),
            });
        }

        Ok(Self {
            config: weights.config.clone(),
            weight_bytes: total_bytes,
            kernels,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            emb_ln_gamma,
            emb_ln_beta,
            layers,
            scratch: Mutex::new(None),
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub fn forward(
        &self,
        ctx: &GpuContext,
        input_ids: &[u32],
        attention_mask: &[u32],
    ) -> Result<Vec<f32>, GpuError> {
        let seq_usize = input_ids.len();
        if seq_usize == 0 || attention_mask.len() != seq_usize {
            return Err(CoreError::LengthMismatch {
                left: seq_usize,
                right: attention_mask.len(),
            }
            .into());
        }
        if seq_usize > self.config.max_position_embeddings {
            return Err(CoreError::InvalidConfig(format!(
                "seq_len {seq_usize} exceeds max_position_embeddings {}",
                self.config.max_position_embeddings
            ))
            .into());
        }
        for &tok in input_ids {
            if (tok as usize) >= self.config.vocab_size {
                return Err(CoreError::InvalidConfig(format!(
                    "token id {tok} exceeds vocab_size {}",
                    self.config.vocab_size
                ))
                .into());
            }
        }

        let seq_len = u32::try_from(seq_usize).map_err(|_| GpuError::LengthOverflow(seq_usize))?;
        let hidden = u32::try_from(self.config.hidden_size)
            .map_err(|_| GpuError::LengthOverflow(self.config.hidden_size))?;
        let inter = u32::try_from(self.config.intermediate_size)
            .map_err(|_| GpuError::LengthOverflow(self.config.intermediate_size))?;
        let heads = u32::try_from(self.config.num_attention_heads)
            .map_err(|_| GpuError::LengthOverflow(self.config.num_attention_heads))?;
        let head_dim = hidden / heads;
        let pooled_bytes = (self.config.hidden_size * std::mem::size_of::<f32>()) as u64;

        let mut guard = self.scratch.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let needs_alloc = guard
            .as_ref()
            .is_none_or(|cache| cache.capacity_seq < seq_usize);
        if needs_alloc {
            let cap = seq_usize
                .next_power_of_two()
                .min(self.config.max_position_embeddings);
            *guard = Some(ScratchCache::new(ctx, self, cap));
        }
        let cache = guard.as_ref().expect("scratch initialized");

        ctx.queue
            .write_buffer(&cache.ids_buf, 0, bytemuck::cast_slice(input_ids));
        ctx.queue
            .write_buffer(&cache.mask_buf, 0, bytemuck::cast_slice(attention_mask));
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
                rows: seq_len,
                cols: hidden,
                eps: self.config.layer_norm_eps,
                _pad: 0,
            }),
        );
        ctx.queue.write_buffer(
            &cache.mm_hh_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: seq_len,
                n: hidden,
                k: hidden,
                n_pairs: hidden.div_ceil(2),
            }),
        );
        ctx.queue.write_buffer(
            &cache.mm_hi_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: seq_len,
                n: inter,
                k: hidden,
                n_pairs: inter.div_ceil(2),
            }),
        );
        ctx.queue.write_buffer(
            &cache.mm_ih_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: seq_len,
                n: hidden,
                k: inter,
                n_pairs: hidden.div_ceil(2),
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
                a: seq_len * hidden,
                b: 0,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        ctx.queue.write_buffer(
            &cache.gelu_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: seq_len * inter,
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

        let wg_h = [(seq_len * hidden).div_ceil(WG_64), 1, 1];
        let wg_i = [(seq_len * inter).div_ceil(WG_64), 1, 1];
        let wg_mm_hh = [hidden.div_ceil(TILE_SIZE), seq_len.div_ceil(TILE_SIZE), 1];
        let wg_mm_hi = [inter.div_ceil(TILE_SIZE), seq_len.div_ceil(TILE_SIZE), 1];
        let wg_mm_ih = [hidden.div_ceil(TILE_SIZE), seq_len.div_ceil(TILE_SIZE), 1];

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bert-forward"),
            });

        self.kernels
            .embed_lookup
            .encode_bound(&mut encoder, "embed-lookup", &cache.embed_bg, wg_h);
        self.kernels.layer_norm.encode_bound(
            &mut encoder,
            "emb-ln",
            &cache.emb_ln_bg,
            [seq_len, 1, 1],
        );

        for bgs in &cache.layer_bgs {
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "q", &bgs.q, wg_mm_hh);
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "k", &bgs.k, wg_mm_hh);
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "v", &bgs.v, wg_mm_hh);
            self.kernels.attention.encode_bound(
                &mut encoder,
                "attn",
                &bgs.attn,
                [seq_len, heads, 1],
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
                [seq_len, 1, 1],
            );
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "ffn-w1", &bgs.ffn_w1, wg_mm_hi);
            self.kernels
                .gelu
                .encode_bound(&mut encoder, "ffn-gelu", &bgs.ffn_gelu, wg_i);
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "ffn-w2", &bgs.ffn_w2, wg_mm_ih);
            self.kernels
                .vec_add
                .encode_bound(&mut encoder, "ffn-res", &bgs.ffn_res, wg_h);
            self.kernels.layer_norm.encode_bound(
                &mut encoder,
                "ffn-ln",
                &bgs.ffn_ln,
                [seq_len, 1, 1],
            );
        }

        self.kernels
            .pool_l2
            .encode_bound(&mut encoder, "pool-l2", &cache.pool_bg, [1, 1, 1]);

        encoder.copy_buffer_to_buffer(&cache.pooled_buf, 0, &cache.staging_buf, 0, pooled_bytes);
        ctx.queue.submit(Some(encoder.finish()));

        buffer::map_readback_f32(ctx, &cache.staging_buf)
    }
}

use bytemuck::{Pod, Zeroable};
use embedroute_core::{BertConfig, BertWeights, CoreError, PoolingStrategy};

use crate::{
    GpuContext, GpuError, buffer, dispatch::CompiledKernel, kernels::attention::AttentionParams,
};

const TILE_SIZE: u32 = 16;
const WG_64: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct U32PairParams {
    a: u32,
    b: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MatmulParams {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LayerNormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PoolParams {
    seq_len: u32,
    hidden_size: u32,
    pooling_mode: u32,
    _pad: u32,
}

struct KernelCache {
    embed_lookup: CompiledKernel,
    layer_norm: CompiledKernel,
    matmul: CompiledKernel,
    bias_add: CompiledKernel,
    attention: CompiledKernel,
    vec_add: CompiledKernel,
    gelu: CompiledKernel,
    pool_l2: CompiledKernel,
}

impl KernelCache {
    fn new(ctx: &GpuContext) -> Self {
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
            matmul: CompiledKernel::new(ctx, "matmul", wgpu::include_wgsl!("shaders/matmul.wgsl")),
            bias_add: CompiledKernel::new(
                ctx,
                "bias-add",
                wgpu::include_wgsl!("shaders/bias_add.wgsl"),
            ),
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

pub struct GpuBertModel {
    config: BertConfig,
    kernels: KernelCache,
    word_embeddings: wgpu::Buffer,
    position_embeddings: wgpu::Buffer,
    token_type_embeddings: wgpu::Buffer,
    emb_ln_gamma: wgpu::Buffer,
    emb_ln_beta: wgpu::Buffer,
    layers: Vec<GpuLayerWeights>,
}

impl GpuBertModel {
    pub fn from_weights(ctx: &GpuContext, weights: &BertWeights) -> Result<Self, GpuError> {
        weights.config.validate()?;
        let head_dim = weights.config.hidden_size / weights.config.num_attention_heads;
        if head_dim > 256 {
            return Err(CoreError::InvalidConfig(format!(
                "head_dim {head_dim} exceeds WGSL shared scratch limit 256"
            ))
            .into());
        }

        let kernels = KernelCache::new(ctx);
        let word_embeddings =
            buffer::storage_read_f32(ctx, "word-emb", weights.word_embeddings.as_slice());
        let position_embeddings =
            buffer::storage_read_f32(ctx, "pos-emb", weights.position_embeddings.as_slice());
        let token_type_embeddings =
            buffer::storage_read_f32(ctx, "type-emb", weights.token_type_embeddings.as_slice());
        let emb_ln_gamma =
            buffer::storage_read_f32(ctx, "emb-ln-gamma", weights.emb_ln_gamma.as_slice());
        let emb_ln_beta =
            buffer::storage_read_f32(ctx, "emb-ln-beta", weights.emb_ln_beta.as_slice());

        let layers = weights
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| GpuLayerWeights {
                w_q: buffer::storage_read_f32(ctx, &format!("l{i}-wq"), l.w_q.as_slice()),
                b_q: buffer::storage_read_f32(ctx, &format!("l{i}-bq"), l.b_q.as_slice()),
                w_k: buffer::storage_read_f32(ctx, &format!("l{i}-wk"), l.w_k.as_slice()),
                b_k: buffer::storage_read_f32(ctx, &format!("l{i}-bk"), l.b_k.as_slice()),
                w_v: buffer::storage_read_f32(ctx, &format!("l{i}-wv"), l.w_v.as_slice()),
                b_v: buffer::storage_read_f32(ctx, &format!("l{i}-bv"), l.b_v.as_slice()),
                w_o: buffer::storage_read_f32(ctx, &format!("l{i}-wo"), l.w_o.as_slice()),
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
                w_1: buffer::storage_read_f32(ctx, &format!("l{i}-w1"), l.w_1.as_slice()),
                b_1: buffer::storage_read_f32(ctx, &format!("l{i}-b1"), l.b_1.as_slice()),
                w_2: buffer::storage_read_f32(ctx, &format!("l{i}-w2"), l.w_2.as_slice()),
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
            })
            .collect();

        Ok(Self {
            config: weights.config.clone(),
            kernels,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            emb_ln_gamma,
            emb_ln_beta,
            layers,
        })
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

        let hidden_elems = seq_usize * self.config.hidden_size;
        let hidden_bytes = (hidden_elems * std::mem::size_of::<f32>()) as u64;
        let inter_elems = seq_usize * self.config.intermediate_size;
        let inter_bytes = (inter_elems * std::mem::size_of::<f32>()) as u64;
        let pooled_bytes = (self.config.hidden_size * std::mem::size_of::<f32>()) as u64;

        let ids_buf = buffer::storage_read_u32(ctx, "input-ids", input_ids);
        let mask_buf = buffer::storage_read_u32(ctx, "attn-mask", attention_mask);

        let hidden_a = buffer::storage_rw_buffer(ctx, "hidden-a", hidden_bytes);
        let hidden_b = buffer::storage_rw_buffer(ctx, "hidden-b", hidden_bytes);
        let tmp_h = buffer::storage_rw_buffer(ctx, "tmp-h", hidden_bytes);
        let q_buf = buffer::storage_rw_buffer(ctx, "q-buf", hidden_bytes);
        let k_buf = buffer::storage_rw_buffer(ctx, "k-buf", hidden_bytes);
        let v_buf = buffer::storage_rw_buffer(ctx, "v-buf", hidden_bytes);
        let attn_buf = buffer::storage_rw_buffer(ctx, "attn-buf", hidden_bytes);
        let proj_buf = buffer::storage_rw_buffer(ctx, "proj-buf", hidden_bytes);
        let ffn_a = buffer::storage_rw_buffer(ctx, "ffn-a", inter_bytes);
        let ffn_b = buffer::storage_rw_buffer(ctx, "ffn-b", inter_bytes);
        let pooled_buf = buffer::storage_rw_buffer(ctx, "pooled-out", pooled_bytes);

        let emb_params = buffer::uniform_buffer(
            ctx,
            "emb-params",
            &U32PairParams {
                a: seq_len,
                b: hidden,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let ln_params = buffer::uniform_buffer(
            ctx,
            "ln-params",
            &LayerNormParams {
                rows: seq_len,
                cols: hidden,
                eps: self.config.layer_norm_eps,
                _pad: 0,
            },
        );
        let mm_hh_params = buffer::uniform_buffer(
            ctx,
            "mm-hh-params",
            &MatmulParams {
                m: seq_len,
                n: hidden,
                k: hidden,
                _pad: 0,
            },
        );
        let mm_hi_params = buffer::uniform_buffer(
            ctx,
            "mm-hi-params",
            &MatmulParams {
                m: seq_len,
                n: inter,
                k: hidden,
                _pad: 0,
            },
        );
        let mm_ih_params = buffer::uniform_buffer(
            ctx,
            "mm-ih-params",
            &MatmulParams {
                m: seq_len,
                n: hidden,
                k: inter,
                _pad: 0,
            },
        );
        let bias_h_params = buffer::uniform_buffer(
            ctx,
            "bias-h-params",
            &U32PairParams {
                a: seq_len,
                b: hidden,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let bias_i_params = buffer::uniform_buffer(
            ctx,
            "bias-i-params",
            &U32PairParams {
                a: seq_len,
                b: inter,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let attn_params = buffer::uniform_buffer(
            ctx,
            "attn-params",
            &AttentionParams {
                seq_len,
                hidden_size: hidden,
                num_heads: heads,
                head_dim,
            },
        );
        let vec_h_params = buffer::uniform_buffer(
            ctx,
            "vec-h-params",
            &U32PairParams {
                a: seq_len * hidden,
                b: 0,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let gelu_params = buffer::uniform_buffer(
            ctx,
            "gelu-params",
            &U32PairParams {
                a: seq_len * inter,
                b: 0,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let pool_params = buffer::uniform_buffer(
            ctx,
            "pool-params",
            &PoolParams {
                seq_len,
                hidden_size: hidden,
                pooling_mode: match self.config.pooling {
                    PoolingStrategy::Cls => 0,
                    PoolingStrategy::Mean => 1,
                },
                _pad: 0,
            },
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

        self.kernels.embed_lookup.encode(
            ctx,
            &mut encoder,
            "embed-lookup",
            &[
                &emb_params,
                &ids_buf,
                &self.word_embeddings,
                &self.position_embeddings,
                &self.token_type_embeddings,
                &hidden_b,
            ],
            wg_h,
        );
        self.kernels.layer_norm.encode(
            ctx,
            &mut encoder,
            "emb-ln",
            &[
                &ln_params,
                &hidden_b,
                &self.emb_ln_gamma,
                &self.emb_ln_beta,
                &hidden_a,
            ],
            [seq_len, 1, 1],
        );

        for layer in &self.layers {
            for (w_proj, b_proj, out_proj, tag) in [
                (&layer.w_q, &layer.b_q, &q_buf, "q"),
                (&layer.w_k, &layer.b_k, &k_buf, "k"),
                (&layer.w_v, &layer.b_v, &v_buf, "v"),
            ] {
                self.kernels.matmul.encode(
                    ctx,
                    &mut encoder,
                    tag,
                    &[&mm_hh_params, &hidden_a, w_proj, &tmp_h],
                    wg_mm_hh,
                );
                self.kernels.bias_add.encode(
                    ctx,
                    &mut encoder,
                    tag,
                    &[&bias_h_params, &tmp_h, b_proj, out_proj],
                    wg_h,
                );
            }

            self.kernels.attention.encode(
                ctx,
                &mut encoder,
                "attn",
                &[&attn_params, &q_buf, &k_buf, &v_buf, &mask_buf, &attn_buf],
                [seq_len, heads, 1],
            );

            self.kernels.matmul.encode(
                ctx,
                &mut encoder,
                "attn-o-mm",
                &[&mm_hh_params, &attn_buf, &layer.w_o, &tmp_h],
                wg_mm_hh,
            );
            self.kernels.bias_add.encode(
                ctx,
                &mut encoder,
                "attn-o-bias",
                &[&bias_h_params, &tmp_h, &layer.b_o, &proj_buf],
                wg_h,
            );
            self.kernels.vec_add.encode(
                ctx,
                &mut encoder,
                "attn-res",
                &[&vec_h_params, &hidden_a, &proj_buf, &hidden_b],
                wg_h,
            );
            self.kernels.layer_norm.encode(
                ctx,
                &mut encoder,
                "attn-ln",
                &[
                    &ln_params,
                    &hidden_b,
                    &layer.attn_ln_gamma,
                    &layer.attn_ln_beta,
                    &hidden_a,
                ],
                [seq_len, 1, 1],
            );

            self.kernels.matmul.encode(
                ctx,
                &mut encoder,
                "ffn-w1-mm",
                &[&mm_hi_params, &hidden_a, &layer.w_1, &ffn_a],
                wg_mm_hi,
            );
            self.kernels.bias_add.encode(
                ctx,
                &mut encoder,
                "ffn-w1-bias",
                &[&bias_i_params, &ffn_a, &layer.b_1, &ffn_b],
                wg_i,
            );
            self.kernels.gelu.encode(
                ctx,
                &mut encoder,
                "ffn-gelu",
                &[&gelu_params, &ffn_b, &ffn_a],
                wg_i,
            );
            self.kernels.matmul.encode(
                ctx,
                &mut encoder,
                "ffn-w2-mm",
                &[&mm_ih_params, &ffn_a, &layer.w_2, &tmp_h],
                wg_mm_ih,
            );
            self.kernels.bias_add.encode(
                ctx,
                &mut encoder,
                "ffn-w2-bias",
                &[&bias_h_params, &tmp_h, &layer.b_2, &proj_buf],
                wg_h,
            );
            self.kernels.vec_add.encode(
                ctx,
                &mut encoder,
                "ffn-res",
                &[&vec_h_params, &hidden_a, &proj_buf, &hidden_b],
                wg_h,
            );
            self.kernels.layer_norm.encode(
                ctx,
                &mut encoder,
                "ffn-ln",
                &[
                    &ln_params,
                    &hidden_b,
                    &layer.ffn_ln_gamma,
                    &layer.ffn_ln_beta,
                    &hidden_a,
                ],
                [seq_len, 1, 1],
            );
        }

        self.kernels.pool_l2.encode(
            ctx,
            &mut encoder,
            "pool-l2",
            &[&pool_params, &hidden_a, &mask_buf, &pooled_buf],
            [1, 1, 1],
        );

        ctx.queue.submit(Some(encoder.finish()));
        buffer::readback_f32(ctx, &pooled_buf, self.config.hidden_size)
    }
}

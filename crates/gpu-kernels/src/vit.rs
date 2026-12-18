use std::sync::Mutex;

use embedroute_core::{
    CoreError, PoolingStrategy, Tensor, VitConfig, VitWeights, extract_patches_im2col_cpu,
    l2_normalize_cpu,
};

use crate::bert::{
    LayerNormParams, MAX_WG_1D, MatmulParams, PoolParams, U32PairParams, WeightPrecision,
    select_matmul_shader, upload_linear_and_bias,
};
use crate::kernels::attention::AttentionParams;
use crate::{GpuContext, GpuError, GpuMemoryBreakdown, buffer, dispatch::CompiledKernel};

const TILE_SIZE: u32 = 64;
const WG_64: u32 = 64;

struct VitLayerGpu {
    ln1_w: wgpu::Buffer,
    ln1_b: wgpu::Buffer,
    w_q: wgpu::Buffer,
    b_q: wgpu::Buffer,
    w_k: wgpu::Buffer,
    b_k: wgpu::Buffer,
    w_v: wgpu::Buffer,
    b_v: wgpu::Buffer,
    w_o: wgpu::Buffer,
    b_o: wgpu::Buffer,
    ln2_w: wgpu::Buffer,
    ln2_b: wgpu::Buffer,
    w_fc1: wgpu::Buffer,
    b_fc1: wgpu::Buffer,
    w_fc2: wgpu::Buffer,
    b_fc2: wgpu::Buffer,
}

struct VitKernels {
    matmul_bias: CompiledKernel,
    layer_norm: CompiledKernel,
    attention: CompiledKernel,
    gelu: CompiledKernel,
    vec_add: CompiledKernel,
    pool_l2: CompiledKernel,
}

struct VitLayerBgs {
    ln1: wgpu::BindGroup,
    q: wgpu::BindGroup,
    k: wgpu::BindGroup,
    v: wgpu::BindGroup,
    attn: wgpu::BindGroup,
    attn_o: wgpu::BindGroup,
    res1: wgpu::BindGroup,
    ln2: wgpu::BindGroup,
    fc1: wgpu::BindGroup,
    fc1_gelu: wgpu::BindGroup,
    fc2: wgpu::BindGroup,
    res2: wgpu::BindGroup,
}

struct VitScratch {
    allocated_bytes: u64,
    patches_buf: wgpu::Buffer,
    patch_emb_buf: wgpu::Buffer,
    seq_buf: wgpu::Buffer,
    pooled_buf: wgpu::Buffer,
    final_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,

    patch_bg: wgpu::BindGroup,
    pos_add_bg: wgpu::BindGroup,
    pre_ln_bg: Option<wgpu::BindGroup>,
    layer_bgs: Vec<VitLayerBgs>,
    post_ln_bg: wgpu::BindGroup,
    pool_bg: wgpu::BindGroup,
    head_proj_bg: Option<wgpu::BindGroup>,
}

pub struct GpuVitModel {
    pub config: VitConfig,
    pub precision: WeightPrecision,
    weight_bytes: usize,
    out_dim: usize,
    has_cls: bool,
    cls_token_buf: Option<wgpu::Buffer>,
    kernels: VitKernels,
    scratch: Mutex<VitScratch>,
}

impl GpuVitModel {
    pub fn from_weights(ctx: &GpuContext, weights: &VitWeights) -> Result<Self, GpuError> {
        Self::from_weights_with_precision(ctx, weights, WeightPrecision::F32)
    }

    pub fn from_weights_with_precision(
        ctx: &GpuContext,
        weights: &VitWeights,
        precision: WeightPrecision,
    ) -> Result<Self, GpuError> {
        weights.config.validate()?;
        let cfg = weights.config.clone();
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let num_patches = cfg.num_patches();
        let seq = cfg.seq_len();
        let out_dim = weights.output_dim();

        let effective_precision =
            if precision == WeightPrecision::F16Auto && !ctx.supports_shader_f16 {
                WeightPrecision::F16Packed
            } else {
                precision
            };
        let cols_per_word = effective_precision.cols_per_word();

        let matmul_shader = select_matmul_shader(ctx, effective_precision);
        let kernels = VitKernels {
            matmul_bias: CompiledKernel::new(ctx, "vit-matmul-bias", matmul_shader),
            layer_norm: CompiledKernel::new(
                ctx,
                "vit-layer-norm",
                wgpu::include_wgsl!("shaders/layer_norm.wgsl"),
            ),
            attention: CompiledKernel::new(
                ctx,
                "vit-attention",
                wgpu::include_wgsl!("shaders/attention.wgsl"),
            ),
            gelu: CompiledKernel::new(ctx, "vit-gelu", wgpu::include_wgsl!("shaders/gelu.wgsl")),
            vec_add: CompiledKernel::new(
                ctx,
                "vit-vec-add",
                wgpu::include_wgsl!("shaders/vec_add.wgsl"),
            ),
            pool_l2: CompiledKernel::new(
                ctx,
                "vit-pool-l2",
                wgpu::include_wgsl!("shaders/pool_l2_varlen.wgsl"),
            ),
        };

        let mut total_bytes = 0_usize;
        let (w_patch, b_patch, patch_bytes) = upload_linear_and_bias(
            ctx,
            "vit-patch-w",
            "vit-patch-b",
            &weights.patch_proj_weight,
            &weights.patch_proj_bias,
            effective_precision,
        )?;
        total_bytes += patch_bytes + b_patch.size() as usize;
        let cls_token_buf = weights
            .cls_token
            .as_ref()
            .map(|cls| buffer::storage_rw_buffer_init(ctx, "vit-cls-tok", cls));
        if let Some(buf) = &cls_token_buf {
            total_bytes += buf.size() as usize;
        }
        let pos_buf =
            buffer::storage_read_f32(ctx, "vit-pos-emb", weights.pos_embedding.as_slice());
        total_bytes += pos_buf.size() as usize;

        let pre_ln = match (&weights.pre_ln_weight, &weights.pre_ln_bias) {
            (Some(w), Some(b)) => {
                let w_buf = buffer::storage_read_f32(ctx, "vit-pre-ln-w", w.as_slice());
                let b_buf = buffer::storage_read_f32(ctx, "vit-pre-ln-b", b.as_slice());
                total_bytes += (w_buf.size() + b_buf.size()) as usize;
                Some((w_buf, b_buf))
            }
            _ => None,
        };
        let post_ln_w =
            buffer::storage_read_f32(ctx, "vit-post-ln-w", weights.post_ln_weight.as_slice());
        let post_ln_b =
            buffer::storage_read_f32(ctx, "vit-post-ln-b", weights.post_ln_bias.as_slice());
        total_bytes += (post_ln_w.size() + post_ln_b.size()) as usize;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (i, l) in weights.layers.iter().enumerate() {
            let (w_q, b_q, q_bytes) = upload_linear_and_bias(
                ctx,
                &format!("vit-l{i}-wq"),
                &format!("vit-l{i}-bq"),
                &l.q_weight,
                &l.q_bias,
                effective_precision,
            )?;
            let (w_k, b_k, k_bytes) = upload_linear_and_bias(
                ctx,
                &format!("vit-l{i}-wk"),
                &format!("vit-l{i}-bk"),
                &l.k_weight,
                &l.k_bias,
                effective_precision,
            )?;
            let (w_v, b_v, v_bytes) = upload_linear_and_bias(
                ctx,
                &format!("vit-l{i}-wv"),
                &format!("vit-l{i}-bv"),
                &l.v_weight,
                &l.v_bias,
                effective_precision,
            )?;
            let (w_o, b_o, o_bytes) = upload_linear_and_bias(
                ctx,
                &format!("vit-l{i}-wo"),
                &format!("vit-l{i}-bo"),
                &l.o_weight,
                &l.o_bias,
                effective_precision,
            )?;
            let (w_fc1, b_fc1, fc1_bytes) = upload_linear_and_bias(
                ctx,
                &format!("vit-l{i}-fc1-w"),
                &format!("vit-l{i}-fc1-b"),
                &l.fc1_weight,
                &l.fc1_bias,
                effective_precision,
            )?;
            let (w_fc2, b_fc2, fc2_bytes) = upload_linear_and_bias(
                ctx,
                &format!("vit-l{i}-fc2-w"),
                &format!("vit-l{i}-fc2-b"),
                &l.fc2_weight,
                &l.fc2_bias,
                effective_precision,
            )?;
            let ln1_w =
                buffer::storage_read_f32(ctx, &format!("vit-l{i}-ln1-w"), l.ln1_weight.as_slice());
            let ln1_b =
                buffer::storage_read_f32(ctx, &format!("vit-l{i}-ln1-b"), l.ln1_bias.as_slice());
            let ln2_w =
                buffer::storage_read_f32(ctx, &format!("vit-l{i}-ln2-w"), l.ln2_weight.as_slice());
            let ln2_b =
                buffer::storage_read_f32(ctx, &format!("vit-l{i}-ln2-b"), l.ln2_bias.as_slice());
            total_bytes += q_bytes
                + k_bytes
                + v_bytes
                + o_bytes
                + fc1_bytes
                + fc2_bytes
                + (b_q.size()
                    + b_k.size()
                    + b_v.size()
                    + b_o.size()
                    + b_fc1.size()
                    + b_fc2.size()
                    + ln1_w.size()
                    + ln1_b.size()
                    + ln2_w.size()
                    + ln2_b.size()) as usize;
            layers.push(VitLayerGpu {
                ln1_w,
                ln1_b,
                w_q,
                b_q,
                w_k,
                b_k,
                w_v,
                b_v,
                w_o,
                b_o,
                ln2_w,
                ln2_b,
                w_fc1,
                b_fc1,
                w_fc2,
                b_fc2,
            });
        }

        let head_proj = if let Some(pw) = &weights.proj_weight {
            let bias = weights.proj_bias.clone().unwrap_or_else(|| {
                Tensor::zeros(embedroute_core::TensorShape::new(vec![out_dim]).unwrap())
            });
            let (wp, bp, head_bytes) = upload_linear_and_bias(
                ctx,
                "vit-head-w",
                "vit-head-b",
                pw,
                &bias,
                effective_precision,
            )?;
            total_bytes += head_bytes + bp.size() as usize;
            Some((wp, bp))
        } else {
            None
        };

        let patches_bytes = (num_patches * cfg.patch_dim() * 4) as u64;
        let patch_emb_bytes = (num_patches * h * 4) as u64;
        let seq_bytes = (seq * h * 4) as u64;
        let inter_bytes = (seq * inter * 4) as u64;
        let h_bytes = (h * 4) as u64;
        let out_bytes = (out_dim * 4) as u64;

        let patches_buf = buffer::storage_dst_buffer(ctx, "vit-patches", patches_bytes);
        let patch_emb_buf = buffer::storage_rw_buffer(ctx, "vit-patch-emb", patch_emb_bytes);
        let seq_buf = buffer::storage_rw_buffer_init(ctx, "vit-seq", &vec![0.0_f32; seq * h]);
        let hidden_a = buffer::storage_rw_buffer(ctx, "vit-hidden-a", seq_bytes);
        let hidden_b = buffer::storage_rw_buffer(ctx, "vit-hidden-b", seq_bytes);
        let ln_buf = buffer::storage_rw_buffer(ctx, "vit-ln", seq_bytes);
        let q_buf = buffer::storage_rw_buffer(ctx, "vit-q", seq_bytes);
        let k_buf = buffer::storage_rw_buffer(ctx, "vit-k", seq_bytes);
        let v_buf = buffer::storage_rw_buffer(ctx, "vit-v", seq_bytes);
        let attn_buf = buffer::storage_rw_buffer(ctx, "vit-attn", seq_bytes);
        let proj_buf = buffer::storage_rw_buffer(ctx, "vit-proj", seq_bytes);
        let ffn_a = buffer::storage_rw_buffer(ctx, "vit-ffn-a", inter_bytes);
        let ffn_b = buffer::storage_rw_buffer(ctx, "vit-ffn-b", inter_bytes);
        let pooled_buf = buffer::storage_rw_buffer(ctx, "vit-pooled", h_bytes);
        let final_buf = buffer::storage_rw_buffer(ctx, "vit-final", out_bytes);
        let staging_buf = buffer::staging_read_buffer(ctx, "vit-staging", out_bytes);

        let mask_buf = buffer::storage_read_u32(ctx, "vit-mask", &vec![1_u32; seq]);
        let cu_seqlens_buf = buffer::storage_read_u32(ctx, "vit-cu", &[0_u32, seq as u32]);

        let patch_mm_params = buffer::uniform_buffer(
            ctx,
            "vit-patch-mm-p",
            &MatmulParams {
                m: num_patches as u32,
                n: h as u32,
                k: cfg.patch_dim() as u32,
                n_pairs: (h as u32).div_ceil(cols_per_word),
            },
        );
        let seq_vec_len = buffer::uniform_buffer(
            ctx,
            "vit-seq-len",
            &U32PairParams {
                a: (seq * h) as u32,
                b: 0,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let ln_params = buffer::uniform_buffer(
            ctx,
            "vit-ln-p",
            &LayerNormParams {
                rows: seq as u32,
                cols: h as u32,
                eps: cfg.layer_norm_eps,
                _pad: 0,
            },
        );
        let mm_hh_params = buffer::uniform_buffer(
            ctx,
            "vit-mm-hh",
            &MatmulParams {
                m: seq as u32,
                n: h as u32,
                k: h as u32,
                n_pairs: (h as u32).div_ceil(cols_per_word),
            },
        );
        let mm_hi_params = buffer::uniform_buffer(
            ctx,
            "vit-mm-hi",
            &MatmulParams {
                m: seq as u32,
                n: inter as u32,
                k: h as u32,
                n_pairs: (inter as u32).div_ceil(cols_per_word),
            },
        );
        let mm_ih_params = buffer::uniform_buffer(
            ctx,
            "vit-mm-ih",
            &MatmulParams {
                m: seq as u32,
                n: h as u32,
                k: inter as u32,
                n_pairs: (h as u32).div_ceil(cols_per_word),
            },
        );
        let attn_params = buffer::uniform_buffer(
            ctx,
            "vit-attn-p",
            &AttentionParams {
                seq_len: seq as u32,
                hidden_size: h as u32,
                num_heads: cfg.num_attention_heads as u32,
                head_dim: (h / cfg.num_attention_heads) as u32,
                is_causal: 0,
                num_kv_heads: cfg.num_attention_heads as u32,
                kv_hidden: h as u32,
                _pad2: 0,
            },
        );
        let gelu_params = buffer::uniform_buffer(
            ctx,
            "vit-gelu-p",
            &U32PairParams {
                a: (seq * inter) as u32,
                b: 0,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let pool_params = buffer::uniform_buffer(
            ctx,
            "vit-pool-p",
            &PoolParams {
                seq_len: 1,
                hidden_size: h as u32,
                pooling_mode: match cfg.pooling {
                    PoolingStrategy::Cls => 0,
                    PoolingStrategy::Mean => 1,
                    PoolingStrategy::LastToken => 2,
                },
                skip_l2_norm: u32::from(head_proj.is_some()),
            },
        );
        let head_mm_params = buffer::uniform_buffer(
            ctx,
            "vit-head-mm",
            &MatmulParams {
                m: 1,
                n: out_dim as u32,
                k: h as u32,
                n_pairs: (out_dim as u32).div_ceil(cols_per_word),
            },
        );

        let patch_bg = kernels.matmul_bias.bind(
            ctx,
            "vit-patch-bg",
            &[
                &patch_mm_params,
                &patches_buf,
                &w_patch,
                &b_patch,
                &patch_emb_buf,
            ],
        );
        let pos_target = if pre_ln.is_some() {
            &hidden_b
        } else {
            &hidden_a
        };
        let pos_add_bg = kernels.vec_add.bind(
            ctx,
            "vit-pos-add",
            &[&seq_vec_len, &seq_buf, &pos_buf, pos_target],
        );
        let pre_ln_bg = pre_ln.as_ref().map(|(w, b)| {
            kernels
                .layer_norm
                .bind(ctx, "vit-pre-ln", &[&ln_params, &hidden_b, w, b, &hidden_a])
        });

        let layer_bgs = layers
            .iter()
            .map(|l| VitLayerBgs {
                ln1: kernels.layer_norm.bind(
                    ctx,
                    "vit-ln1",
                    &[&ln_params, &hidden_a, &l.ln1_w, &l.ln1_b, &ln_buf],
                ),
                q: kernels.matmul_bias.bind(
                    ctx,
                    "vit-q",
                    &[&mm_hh_params, &ln_buf, &l.w_q, &l.b_q, &q_buf],
                ),
                k: kernels.matmul_bias.bind(
                    ctx,
                    "vit-k",
                    &[&mm_hh_params, &ln_buf, &l.w_k, &l.b_k, &k_buf],
                ),
                v: kernels.matmul_bias.bind(
                    ctx,
                    "vit-v",
                    &[&mm_hh_params, &ln_buf, &l.w_v, &l.b_v, &v_buf],
                ),
                attn: kernels.attention.bind(
                    ctx,
                    "vit-attn",
                    &[&attn_params, &q_buf, &k_buf, &v_buf, &mask_buf, &attn_buf],
                ),
                attn_o: kernels.matmul_bias.bind(
                    ctx,
                    "vit-ao",
                    &[&mm_hh_params, &attn_buf, &l.w_o, &l.b_o, &proj_buf],
                ),
                res1: kernels.vec_add.bind(
                    ctx,
                    "vit-res1",
                    &[&seq_vec_len, &hidden_a, &proj_buf, &hidden_b],
                ),
                ln2: kernels.layer_norm.bind(
                    ctx,
                    "vit-ln2",
                    &[&ln_params, &hidden_b, &l.ln2_w, &l.ln2_b, &ln_buf],
                ),
                fc1: kernels.matmul_bias.bind(
                    ctx,
                    "vit-fc1",
                    &[&mm_hi_params, &ln_buf, &l.w_fc1, &l.b_fc1, &ffn_a],
                ),
                fc1_gelu: kernels
                    .gelu
                    .bind(ctx, "vit-gelu", &[&gelu_params, &ffn_a, &ffn_b]),
                fc2: kernels.matmul_bias.bind(
                    ctx,
                    "vit-fc2",
                    &[&mm_ih_params, &ffn_b, &l.w_fc2, &l.b_fc2, &proj_buf],
                ),
                res2: kernels.vec_add.bind(
                    ctx,
                    "vit-res2",
                    &[&seq_vec_len, &hidden_b, &proj_buf, &hidden_a],
                ),
            })
            .collect();

        let post_ln_bg = kernels.layer_norm.bind(
            ctx,
            "vit-post-ln",
            &[&ln_params, &hidden_a, &post_ln_w, &post_ln_b, &hidden_b],
        );
        let pool_bg = kernels.pool_l2.bind(
            ctx,
            "vit-pool",
            &[&pool_params, &hidden_b, &cu_seqlens_buf, &pooled_buf],
        );
        let head_proj_bg = head_proj.as_ref().map(|(wp, bp)| {
            kernels.matmul_bias.bind(
                ctx,
                "vit-head",
                &[&head_mm_params, &pooled_buf, wp, bp, &final_buf],
            )
        });

        let allocated_bytes = patches_buf.size()
            + patch_emb_buf.size()
            + seq_buf.size()
            + hidden_a.size()
            + hidden_b.size()
            + ln_buf.size()
            + q_buf.size()
            + k_buf.size()
            + v_buf.size()
            + attn_buf.size()
            + proj_buf.size()
            + ffn_a.size()
            + ffn_b.size()
            + pooled_buf.size()
            + final_buf.size()
            + staging_buf.size()
            + mask_buf.size()
            + cu_seqlens_buf.size()
            + patch_mm_params.size()
            + seq_vec_len.size()
            + ln_params.size()
            + mm_hh_params.size()
            + mm_hi_params.size()
            + mm_ih_params.size()
            + attn_params.size()
            + gelu_params.size()
            + pool_params.size()
            + head_mm_params.size();

        Ok(Self {
            config: cfg,
            precision: effective_precision,
            weight_bytes: total_bytes,
            out_dim,
            has_cls: weights.cls_token.is_some(),
            cls_token_buf,
            kernels,
            scratch: Mutex::new(VitScratch {
                allocated_bytes,
                patches_buf,
                patch_emb_buf,
                seq_buf,
                pooled_buf,
                final_buf,
                staging_buf,
                patch_bg,
                pos_add_bg,
                pre_ln_bg,
                layer_bgs,
                post_ln_bg,
                pool_bg,
                head_proj_bg,
            }),
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub fn scratch_bytes(&self) -> u64 {
        self.scratch
            .lock()
            .map(|s| s.allocated_bytes)
            .unwrap_or(0)
    }

    pub fn memory_breakdown(&self) -> GpuMemoryBreakdown {
        GpuMemoryBreakdown {
            weight_bytes: self.weight_bytes,
            scratch_bytes: self.scratch_bytes(),
            kv_cache_bytes: 0,
        }
    }

    pub fn output_dim(&self) -> usize {
        self.out_dim
    }

    pub fn forward_image(&self, ctx: &GpuContext, image_chw: &[f32]) -> Result<Vec<f32>, GpuError> {
        let patches = extract_patches_im2col_cpu(
            image_chw,
            self.config.num_channels,
            self.config.image_size,
            self.config.image_size,
            self.config.patch_size,
        )?;
        let s = self.scratch.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        ctx.queue
            .write_buffer(&s.patches_buf, 0, bytemuck::cast_slice(patches.as_slice()));

        let h = self.config.hidden_size as u32;
        let inter = self.config.intermediate_size as u32;
        let num_patches = self.config.num_patches() as u32;
        let seq = self.config.seq_len() as u32;
        let heads = self.config.num_attention_heads as u32;

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vit-forward-image"),
            });
        self.kernels.matmul_bias.encode_bound(
            &mut encoder,
            "vit-patch",
            &s.patch_bg,
            [h.div_ceil(TILE_SIZE), num_patches.div_ceil(TILE_SIZE), 1],
        );

        let patch_bytes = (num_patches * h * 4) as u64;
        if self.has_cls {
            let cls_buf = self
                .cls_token_buf
                .as_ref()
                .ok_or_else(|| CoreError::InvalidConfig("missing cls_token buffer".to_string()))?;
            let cls_bytes = (h * 4) as u64;
            encoder.copy_buffer_to_buffer(cls_buf, 0, &s.seq_buf, 0, cls_bytes);
            encoder.copy_buffer_to_buffer(&s.patch_emb_buf, 0, &s.seq_buf, cls_bytes, patch_bytes);
        } else {
            encoder.copy_buffer_to_buffer(&s.patch_emb_buf, 0, &s.seq_buf, 0, patch_bytes);
        }

        let wg_seq = [(seq * h).div_ceil(WG_64).min(MAX_WG_1D), 1, 1];
        self.kernels
            .vec_add
            .encode_bound(&mut encoder, "vit-pos", &s.pos_add_bg, wg_seq);
        if let Some(pre_ln) = &s.pre_ln_bg {
            self.kernels
                .layer_norm
                .encode_bound(&mut encoder, "vit-pre-ln", pre_ln, [seq, 1, 1]);
        }

        let wg_hh = [h.div_ceil(TILE_SIZE), seq.div_ceil(TILE_SIZE), 1];
        let wg_hi = [inter.div_ceil(TILE_SIZE), seq.div_ceil(TILE_SIZE), 1];
        let wg_ih = [h.div_ceil(TILE_SIZE), seq.div_ceil(TILE_SIZE), 1];
        let wg_gelu = [(seq * inter).div_ceil(WG_64).min(MAX_WG_1D), 1, 1];

        for bgs in &s.layer_bgs {
            self.kernels
                .layer_norm
                .encode_bound(&mut encoder, "vit-ln1", &bgs.ln1, [seq, 1, 1]);
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "vit-q", &bgs.q, wg_hh);
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "vit-k", &bgs.k, wg_hh);
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "vit-v", &bgs.v, wg_hh);
            self.kernels.attention.encode_bound(
                &mut encoder,
                "vit-attn",
                &bgs.attn,
                [seq, heads, 1],
            );
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "vit-ao", &bgs.attn_o, wg_hh);
            self.kernels
                .vec_add
                .encode_bound(&mut encoder, "vit-res1", &bgs.res1, wg_seq);
            self.kernels
                .layer_norm
                .encode_bound(&mut encoder, "vit-ln2", &bgs.ln2, [seq, 1, 1]);
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "vit-fc1", &bgs.fc1, wg_hi);
            self.kernels
                .gelu
                .encode_bound(&mut encoder, "vit-gelu", &bgs.fc1_gelu, wg_gelu);
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "vit-fc2", &bgs.fc2, wg_ih);
            self.kernels
                .vec_add
                .encode_bound(&mut encoder, "vit-res2", &bgs.res2, wg_seq);
        }

        self.kernels.layer_norm.encode_bound(
            &mut encoder,
            "vit-post-ln",
            &s.post_ln_bg,
            [seq, 1, 1],
        );
        self.kernels
            .pool_l2
            .encode_bound(&mut encoder, "vit-pool", &s.pool_bg, [1, 1, 1]);

        let out_bytes = (self.out_dim * 4) as u64;
        if let Some(head_bg) = &s.head_proj_bg {
            self.kernels.matmul_bias.encode_bound(
                &mut encoder,
                "vit-head",
                head_bg,
                [(self.out_dim as u32).div_ceil(TILE_SIZE), 1, 1],
            );
            encoder.copy_buffer_to_buffer(&s.final_buf, 0, &s.staging_buf, 0, out_bytes);
        } else {
            encoder.copy_buffer_to_buffer(&s.pooled_buf, 0, &s.staging_buf, 0, out_bytes);
        }
        ctx.queue.submit(Some(encoder.finish()));

        let raw = buffer::map_readback_f32_range(ctx, &s.staging_buf, out_bytes)?;
        if s.head_proj_bg.is_some() {
            Ok(l2_normalize_cpu(&raw))
        } else {
            Ok(raw)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use embedroute_core::{TensorShape, VitLayerWeights};

    fn zeros(dims: &[usize]) -> Tensor {
        Tensor::zeros(TensorShape::new(dims.to_vec()).unwrap())
    }

    #[test]
    fn weight_bytes_quantized_smaller_than_f32() {
        let ctx = GpuContext::new().expect("wgpu adapter should initialize");
        let h = 32;
        let inter = 64;
        let out_dim = 16;
        let config = VitConfig {
            image_size: 8,
            patch_size: 4,
            num_channels: 3,
            hidden_size: h,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            intermediate_size: inter,
            layer_norm_eps: 1e-6,
            pooling: PoolingStrategy::Cls,
            use_cls_token: true,
        };
        let patch_dim = config.patch_dim();
        let seq = config.seq_len();
        let weights = VitWeights {
            config,
            patch_proj_weight: zeros(&[patch_dim, h]),
            patch_proj_bias: zeros(&[h]),
            cls_token: Some(vec![0.0_f32; h]),
            pos_embedding: zeros(&[seq, h]),
            pre_ln_weight: Some(zeros(&[h])),
            pre_ln_bias: Some(zeros(&[h])),
            layers: vec![VitLayerWeights {
                ln1_weight: zeros(&[h]),
                ln1_bias: zeros(&[h]),
                q_weight: zeros(&[h, h]),
                q_bias: zeros(&[h]),
                k_weight: zeros(&[h, h]),
                k_bias: zeros(&[h]),
                v_weight: zeros(&[h, h]),
                v_bias: zeros(&[h]),
                o_weight: zeros(&[h, h]),
                o_bias: zeros(&[h]),
                ln2_weight: zeros(&[h]),
                ln2_bias: zeros(&[h]),
                fc1_weight: zeros(&[h, inter]),
                fc1_bias: zeros(&[inter]),
                fc2_weight: zeros(&[inter, h]),
                fc2_bias: zeros(&[h]),
            }],
            post_ln_weight: zeros(&[h]),
            post_ln_bias: zeros(&[h]),
            proj_weight: Some(zeros(&[h, out_dim])),
            proj_bias: Some(zeros(&[out_dim])),
        };

        let f32_model =
            GpuVitModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F32).unwrap();
        let i8_model =
            GpuVitModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::I8Packed)
                .unwrap();
        let i4_model =
            GpuVitModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::I4Packed)
                .unwrap();

        assert_eq!(f32_model.weight_bytes(), weights.weight_bytes());
        assert!(i8_model.weight_bytes() > 0);
        assert!(i8_model.weight_bytes() < f32_model.weight_bytes());
        assert!(i4_model.weight_bytes() > 0);
        assert!(i4_model.weight_bytes() < i8_model.weight_bytes());
    }

    #[test]
    fn scratch_bytes_matches_allocated_buffers_and_breakdown() {
        let ctx = GpuContext::new().expect("wgpu adapter should initialize");
        let h = 32;
        let inter = 64;
        let out_dim = 16;
        let config = VitConfig {
            image_size: 8,
            patch_size: 4,
            num_channels: 3,
            hidden_size: h,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            intermediate_size: inter,
            layer_norm_eps: 1e-6,
            pooling: PoolingStrategy::Cls,
            use_cls_token: true,
        };
        let patch_dim = config.patch_dim();
        let num_patches = config.num_patches();
        let seq = config.seq_len();
        let weights = VitWeights {
            config,
            patch_proj_weight: zeros(&[patch_dim, h]),
            patch_proj_bias: zeros(&[h]),
            cls_token: Some(vec![0.0_f32; h]),
            pos_embedding: zeros(&[seq, h]),
            pre_ln_weight: Some(zeros(&[h])),
            pre_ln_bias: Some(zeros(&[h])),
            layers: vec![VitLayerWeights {
                ln1_weight: zeros(&[h]),
                ln1_bias: zeros(&[h]),
                q_weight: zeros(&[h, h]),
                q_bias: zeros(&[h]),
                k_weight: zeros(&[h, h]),
                k_bias: zeros(&[h]),
                v_weight: zeros(&[h, h]),
                v_bias: zeros(&[h]),
                o_weight: zeros(&[h, h]),
                o_bias: zeros(&[h]),
                ln2_weight: zeros(&[h]),
                ln2_bias: zeros(&[h]),
                fc1_weight: zeros(&[h, inter]),
                fc1_bias: zeros(&[inter]),
                fc2_weight: zeros(&[inter, h]),
                fc2_bias: zeros(&[h]),
            }],
            post_ln_weight: zeros(&[h]),
            post_ln_bias: zeros(&[h]),
            proj_weight: Some(zeros(&[h, out_dim])),
            proj_bias: Some(zeros(&[out_dim])),
        };

        let model = GpuVitModel::from_weights(&ctx, &weights).unwrap();
        let expected = (num_patches * patch_dim * 4
            + num_patches * h * 4
            + 9 * seq * h * 4
            + 2 * seq * inter * 4
            + h * 4
            + 2 * out_dim * 4
            + seq * 4
            + 2 * 4
            + 9 * 16
            + 32) as u64;
        assert_eq!(model.scratch_bytes(), expected);

        let bd = model.memory_breakdown();
        assert_eq!(bd.weight_bytes, model.weight_bytes());
        assert_eq!(bd.scratch_bytes, expected);
        assert_eq!(bd.kv_cache_bytes, 0);
        assert_eq!(
            bd.peak_vram_estimate_bytes(),
            bd.weight_bytes as u64 + bd.scratch_bytes + bd.kv_cache_bytes
        );
    }
}

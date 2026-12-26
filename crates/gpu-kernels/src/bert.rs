use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use embedroute_core::{
    BertConfig, BertWeights, CoreError, I4_GROUP_SIZE, PoolingStrategy, Tensor, TensorShape,
    pack_f16_matrix_row_major, pack_i4_matrix_row_major, pack_i8_matrix_row_major,
    pack_q4_k_matrix_row_major,
};

use crate::{
    GpuContext, GpuError, GpuMemoryBreakdown, buffer, dispatch::CompiledKernel,
    kernels::attention::AttentionParams,
};

const TILE_SIZE: u32 = 64;
const WG_64: u32 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPrecision {
    F32,
    F16Packed,
    F16Auto,
    I8Packed,
    I4Packed,
    Q4K,
}

impl WeightPrecision {
    pub fn cols_per_word(self) -> u32 {
        match self {
            WeightPrecision::F32 => 1,
            WeightPrecision::F16Packed | WeightPrecision::F16Auto => 2,
            WeightPrecision::I8Packed => 4,
            WeightPrecision::I4Packed | WeightPrecision::Q4K => 8,
        }
    }

    pub fn matmul_n_pairs(self, n: u32, k: u32) -> u32 {
        match self {
            WeightPrecision::Q4K => k.div_ceil(256),
            _ => n.div_ceil(self.cols_per_word()),
        }
    }

    pub fn matmul_workgroups(self, n: u32, m: u32) -> [u32; 3] {
        match self {
            WeightPrecision::Q4K => [n.div_ceil(64), m.div_ceil(4), 1],
            _ => [n.div_ceil(TILE_SIZE), m.div_ceil(TILE_SIZE), 1],
        }
    }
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
    pub skip_l2_norm: u32,
}

const MAX_CHUNK_TOKENS: usize = 2048;
pub(crate) const MAX_WG_1D: u32 = 65_535;

pub(crate) struct VarlenBatch {
    pub ids: Vec<u32>,
    pub token_pos: Vec<u32>,
    pub token_seq_idx: Vec<u32>,
    pub cu_seqlens: Vec<u32>,
    pub batch_size: usize,
    pub total_tokens: usize,
}

pub(crate) fn pack_varlen_batch(
    batch: &[(&[u32], &[u32])],
    max_seq_limit: usize,
    vocab_size: usize,
) -> Result<VarlenBatch, GpuError> {
    if batch.is_empty() {
        return Err(
            CoreError::InvalidConfig("batch must contain at least one item".to_string()).into(),
        );
    }
    let batch_size = batch.len();
    let mut ids_out = Vec::new();
    let mut token_pos = Vec::new();
    let mut token_seq_idx = Vec::new();
    let mut cu_seqlens = Vec::with_capacity(batch_size + 1);
    cu_seqlens.push(0);

    for (b, &(ids, mask)) in batch.iter().enumerate() {
        if ids.is_empty() || mask.len() != ids.len() {
            return Err(CoreError::LengthMismatch {
                left: ids.len(),
                right: mask.len(),
            }
            .into());
        }
        if ids.len() > max_seq_limit {
            return Err(CoreError::InvalidConfig(format!(
                "seq_len {} exceeds max sequence length {max_seq_limit}",
                ids.len()
            ))
            .into());
        }
        let seq_u32 = u32::try_from(b).map_err(|_| GpuError::LengthOverflow(b))?;
        let mut active = 0_usize;
        for (t, (&tok, &m)) in ids.iter().zip(mask.iter()).enumerate() {
            if (tok as usize) >= vocab_size {
                return Err(CoreError::InvalidConfig(format!(
                    "token id {tok} exceeds vocab_size {vocab_size}"
                ))
                .into());
            }
            if m != 0 {
                ids_out.push(tok);
                token_pos.push(u32::try_from(t).map_err(|_| GpuError::LengthOverflow(t))?);
                token_seq_idx.push(seq_u32);
                active += 1;
            }
        }
        if active == 0 {
            ids_out.push(ids[0]);
            token_pos.push(0);
            token_seq_idx.push(seq_u32);
        }
        let end =
            u32::try_from(ids_out.len()).map_err(|_| GpuError::LengthOverflow(ids_out.len()))?;
        cu_seqlens.push(end);
    }

    let total_tokens = ids_out.len();
    Ok(VarlenBatch {
        ids: ids_out,
        token_pos,
        token_seq_idx,
        cu_seqlens,
        batch_size,
        total_tokens,
    })
}

pub(crate) fn run_chunked_batch<F>(
    batch: &[(&[u32], &[u32])],
    mut run_chunk: F,
) -> Result<Vec<Vec<f32>>, GpuError>
where
    F: FnMut(&[(&[u32], &[u32])]) -> Result<Vec<Vec<f32>>, GpuError>,
{
    if batch.is_empty() {
        return Err(
            CoreError::InvalidConfig("batch must contain at least one item".to_string()).into(),
        );
    }
    let mut out = Vec::with_capacity(batch.len());
    let mut start = 0_usize;
    while start < batch.len() {
        let mut acc_tokens = 0_usize;
        let mut end = start;
        while end < batch.len() {
            let item_tokens = batch[end].1.iter().filter(|&&m| m != 0).count().max(1);
            if end > start && acc_tokens + item_tokens > MAX_CHUNK_TOKENS {
                break;
            }
            acc_tokens += item_tokens;
            end += 1;
        }
        out.extend(run_chunk(&batch[start..end])?);
        start = end;
    }
    Ok(out)
}

pub(crate) fn upload_linear_and_bias(
    ctx: &GpuContext,
    w_label: &str,
    b_label: &str,
    weight: &Tensor,
    bias: &Tensor,
    precision: WeightPrecision,
) -> Result<(wgpu::Buffer, wgpu::Buffer, usize), GpuError> {
    match precision {
        WeightPrecision::F32 => {
            let slice = weight.as_slice();
            let bytes = std::mem::size_of_val(slice);
            Ok((
                buffer::storage_read_f32(ctx, w_label, slice),
                buffer::storage_read_f32(ctx, b_label, bias.as_slice()),
                bytes,
            ))
        }
        WeightPrecision::F16Packed | WeightPrecision::F16Auto => {
            let (packed, _) = pack_f16_matrix_row_major(weight)?;
            let bytes = std::mem::size_of_val(packed.as_slice());
            Ok((
                buffer::storage_read_u32(ctx, w_label, &packed),
                buffer::storage_read_f32(ctx, b_label, bias.as_slice()),
                bytes,
            ))
        }
        WeightPrecision::I8Packed => {
            let (packed, scales, _) = pack_i8_matrix_row_major(weight)?;
            let bias_slice = bias.as_slice();
            let mut scale_bias = Vec::with_capacity(bias_slice.len() * 2);
            for (&s, &b) in scales.iter().zip(bias_slice.iter()) {
                scale_bias.push(s);
                scale_bias.push(b);
            }
            let bytes = std::mem::size_of_val(packed.as_slice());
            Ok((
                buffer::storage_read_u32(ctx, w_label, &packed),
                buffer::storage_read_f32(ctx, b_label, &scale_bias),
                bytes,
            ))
        }
        WeightPrecision::I4Packed => {
            let (packed, scales, _) = pack_i4_matrix_row_major(weight, I4_GROUP_SIZE)?;
            let bias_slice = bias.as_slice();
            let mut bias_and_scales = Vec::with_capacity(bias_slice.len() + scales.len());
            bias_and_scales.extend_from_slice(bias_slice);
            bias_and_scales.extend_from_slice(&scales);
            let bytes = std::mem::size_of_val(packed.as_slice());
            Ok((
                buffer::storage_read_u32(ctx, w_label, &packed),
                buffer::storage_read_f32(ctx, b_label, &bias_and_scales),
                bytes,
            ))
        }
        WeightPrecision::Q4K => {
            let packed = pack_q4_k_matrix_row_major(weight)?;
            let bytes = std::mem::size_of_val(packed.as_slice());
            Ok((
                buffer::storage_read_u32(ctx, w_label, &packed),
                buffer::storage_read_f32(ctx, b_label, bias.as_slice()),
                bytes,
            ))
        }
    }
}

pub(crate) fn select_matmul_shader(
    ctx: &GpuContext,
    precision: WeightPrecision,
) -> wgpu::ShaderModuleDescriptor<'static> {
    match precision {
        WeightPrecision::F32 => wgpu::include_wgsl!("shaders/matmul_bias.wgsl"),
        WeightPrecision::F16Packed => wgpu::include_wgsl!("shaders/matmul_bias_f16.wgsl"),
        WeightPrecision::F16Auto if ctx.supports_shader_f16 => {
            wgpu::include_wgsl!("shaders/matmul_bias_hw_f16.wgsl")
        }
        WeightPrecision::F16Auto => wgpu::include_wgsl!("shaders/matmul_bias_f16.wgsl"),
        WeightPrecision::I8Packed => wgpu::include_wgsl!("shaders/matmul_bias_i8.wgsl"),
        WeightPrecision::I4Packed => wgpu::include_wgsl!("shaders/matmul_bias_i4.wgsl"),
        WeightPrecision::Q4K => wgpu::include_wgsl!("shaders/matmul_bias_q4_k.wgsl"),
    }
}

pub(crate) fn select_varlen_attention_shader(
    ctx: &GpuContext,
    precision: WeightPrecision,
) -> wgpu::ShaderModuleDescriptor<'static> {
    match precision {
        WeightPrecision::F16Auto if ctx.supports_shader_f16 => {
            wgpu::include_wgsl!("shaders/attention_hw_f16_varlen.wgsl")
        }
        _ => wgpu::include_wgsl!("shaders/attention_varlen.wgsl"),
    }
}

pub(crate) fn select_varlen_attention_shader_for(
    ctx: &GpuContext,
    precision: WeightPrecision,
    head_dim: usize,
) -> (wgpu::ShaderModuleDescriptor<'static>, bool) {
    if precision == WeightPrecision::F16Auto && ctx.supports_shader_f16 {
        match head_dim {
            128 => return (wgpu::include_wgsl!("shaders/attention_fa2_d128.wgsl"), true),
            64 => return (wgpu::include_wgsl!("shaders/attention_fa2_d64.wgsl"), true),
            32 => return (wgpu::include_wgsl!("shaders/attention_fa2_d32.wgsl"), true),
            _ => {}
        }
    }
    (select_varlen_attention_shader(ctx, precision), false)
}

pub(crate) fn varlen_attention_workgroups(
    use_fa2_d64: bool,
    total_tokens: u32,
    num_heads: u32,
) -> [u32; 3] {
    let x = if use_fa2_d64 {
        total_tokens.div_ceil(16)
    } else {
        total_tokens
    };
    [x, num_heads, 1]
}

pub(crate) fn concat_qkv_weights(
    w_q: &Tensor,
    w_k: &Tensor,
    w_v: &Tensor,
    b_q: &Tensor,
    b_k: &Tensor,
    b_v: &Tensor,
) -> Result<(Tensor, Tensor), CoreError> {
    let (k, q_h) = w_q.dims_2d()?;
    let (k_k, kv_h) = w_k.dims_2d()?;
    if k_k != k || w_v.dims_2d()? != (k, kv_h) || kv_h == 0 || !q_h.is_multiple_of(kv_h) {
        return Err(CoreError::InvalidConfig(
            "Q, K, V weight matrices have incompatible GQA dimensions".to_string(),
        ));
    }
    let total_h = q_h + kv_h * 2;
    let q_s = w_q.as_slice();
    let k_s = w_k.as_slice();
    let v_s = w_v.as_slice();
    let mut w_data = Vec::with_capacity(k * total_h);
    for r in 0..k {
        w_data.extend_from_slice(&q_s[r * q_h..(r + 1) * q_h]);
        let kv_row = r * kv_h..(r + 1) * kv_h;
        w_data.extend_from_slice(&k_s[kv_row.clone()]);
        w_data.extend_from_slice(&v_s[kv_row]);
    }
    let mut b_data = Vec::with_capacity(total_h);
    b_data.extend_from_slice(b_q.as_slice());
    b_data.extend_from_slice(b_k.as_slice());
    b_data.extend_from_slice(b_v.as_slice());
    Ok((
        Tensor::new(w_data, TensorShape::new(vec![k, total_h])?)?,
        Tensor::new(b_data, TensorShape::new(vec![total_h])?)?,
    ))
}

struct KernelCache {
    embed_lookup: CompiledKernel,
    layer_norm: CompiledKernel,
    res_layer_norm: CompiledKernel,
    matmul_bias: CompiledKernel,
    attention: CompiledKernel,
    use_fa2_d64: bool,
    gelu: CompiledKernel,
    pool_l2: CompiledKernel,
}

impl KernelCache {
    fn new(ctx: &GpuContext, precision: WeightPrecision, head_dim: usize) -> Self {
        let matmul_shader = select_matmul_shader(ctx, precision);
        let (attn_shader, use_fa2_d64) =
            select_varlen_attention_shader_for(ctx, precision, head_dim);
        Self {
            embed_lookup: CompiledKernel::new(
                ctx,
                "embed-lookup-varlen",
                wgpu::include_wgsl!("shaders/embed_lookup_varlen.wgsl"),
            ),
            layer_norm: CompiledKernel::new(
                ctx,
                "layer-norm",
                wgpu::include_wgsl!("shaders/layer_norm.wgsl"),
            ),
            res_layer_norm: CompiledKernel::new(
                ctx,
                "res-layer-norm",
                wgpu::include_wgsl!("shaders/residual_layer_norm.wgsl"),
            ),
            matmul_bias: CompiledKernel::new(ctx, "matmul-bias", matmul_shader),
            attention: CompiledKernel::new(ctx, "attention-varlen", attn_shader),
            use_fa2_d64,
            gelu: CompiledKernel::new(ctx, "gelu", wgpu::include_wgsl!("shaders/gelu.wgsl")),
            pool_l2: CompiledKernel::new(
                ctx,
                "pool-l2-varlen",
                wgpu::include_wgsl!("shaders/pool_l2_varlen.wgsl"),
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
    attn_res_ln: wgpu::BindGroup,
    ffn_w1: wgpu::BindGroup,
    ffn_gelu: wgpu::BindGroup,
    ffn_w2: wgpu::BindGroup,
    ffn_res_ln: wgpu::BindGroup,
}

struct ScratchCache {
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
    mm_hh_params: wgpu::Buffer,
    mm_hi_params: wgpu::Buffer,
    mm_ih_params: wgpu::Buffer,
    attn_params: wgpu::Buffer,
    gelu_params: wgpu::Buffer,
    pool_params: wgpu::Buffer,
    embed_bg: wgpu::BindGroup,
    emb_ln_bg: wgpu::BindGroup,
    layer_bgs: Vec<LayerBindGroups>,
    pool_bg: wgpu::BindGroup,
}

impl ScratchCache {
    fn new(
        ctx: &GpuContext,
        model: &GpuBertModel,
        capacity_tokens: usize,
        capacity_batch: usize,
    ) -> Self {
        let hidden = model.config.hidden_size;
        let inter = model.config.intermediate_size;
        let u32_bytes = (capacity_tokens.max(1) * std::mem::size_of::<u32>()) as u64;
        let cu_bytes = ((capacity_batch + 1) * std::mem::size_of::<u32>()) as u64;
        let hidden_bytes = (capacity_tokens.max(1) * hidden * std::mem::size_of::<f32>()) as u64;
        let inter_bytes = (capacity_tokens.max(1) * inter * std::mem::size_of::<f32>()) as u64;
        let pooled_bytes = (capacity_batch * hidden * std::mem::size_of::<f32>()) as u64;

        let ids_buf = buffer::storage_dst_buffer(ctx, "input-ids", u32_bytes);
        let pos_buf = buffer::storage_dst_buffer(ctx, "token-pos", u32_bytes);
        let seq_idx_buf = buffer::storage_dst_buffer(ctx, "token-seq", u32_bytes);
        let cu_seqlens_buf = buffer::storage_dst_buffer(ctx, "cu-seqlens", cu_bytes);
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
                is_causal: 0,
                num_kv_heads: 0,
                kv_hidden: 0,
                _pad2: 0,
            },
        );
        let gelu_params = buffer::uniform_buffer(ctx, "gelu-params", &zero_pair);
        let pool_params = buffer::uniform_buffer(
            ctx,
            "pool-params",
            &PoolParams {
                seq_len: 0,
                hidden_size: 0,
                pooling_mode: 0,
                skip_l2_norm: 0,
            },
        );

        let embed_bg = model.kernels.embed_lookup.bind(
            ctx,
            "embed-lookup",
            &[
                &emb_params,
                &ids_buf,
                &pos_buf,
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
                    &[
                        &attn_params,
                        &q_buf,
                        &k_buf,
                        &v_buf,
                        &cu_seqlens_buf,
                        &seq_idx_buf,
                        &attn_buf,
                    ],
                ),
                attn_o: model.kernels.matmul_bias.bind(
                    ctx,
                    "attn-o",
                    &[&mm_hh_params, &attn_buf, &layer.w_o, &layer.b_o, &proj_buf],
                ),
                attn_res_ln: model.kernels.res_layer_norm.bind(
                    ctx,
                    "attn-res-ln",
                    &[
                        &ln_params,
                        &hidden_a,
                        &proj_buf,
                        &layer.attn_ln_gamma,
                        &layer.attn_ln_beta,
                        &hidden_b,
                    ],
                ),
                ffn_w1: model.kernels.matmul_bias.bind(
                    ctx,
                    "ffn-w1",
                    &[&mm_hi_params, &hidden_b, &layer.w_1, &layer.b_1, &ffn_a],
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
                ffn_res_ln: model.kernels.res_layer_norm.bind(
                    ctx,
                    "ffn-res-ln",
                    &[
                        &ln_params,
                        &hidden_b,
                        &proj_buf,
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
            &[&pool_params, &hidden_a, &cu_seqlens_buf, &pooled_buf],
        );

        let allocated_bytes = ids_buf.size()
            + pos_buf.size()
            + seq_idx_buf.size()
            + cu_seqlens_buf.size()
            + hidden_a.size()
            + hidden_b.size()
            + q_buf.size()
            + k_buf.size()
            + v_buf.size()
            + attn_buf.size()
            + proj_buf.size()
            + ffn_a.size()
            + ffn_b.size()
            + pooled_buf.size()
            + staging_buf.size()
            + emb_params.size()
            + ln_params.size()
            + mm_hh_params.size()
            + mm_hi_params.size()
            + mm_ih_params.size()
            + attn_params.size()
            + gelu_params.size()
            + pool_params.size();

        Self {
            capacity_tokens,
            capacity_batch,
            allocated_bytes,
            ids_buf,
            pos_buf,
            seq_idx_buf,
            cu_seqlens_buf,
            token_hidden_buf: hidden_a,
            pooled_buf,
            staging_buf,
            emb_params,
            ln_params,
            mm_hh_params,
            mm_hi_params,
            mm_ih_params,
            attn_params,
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
    precision: WeightPrecision,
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

        let head_dim = weights.config.hidden_size / weights.config.num_attention_heads;
        let kernels = KernelCache::new(ctx, precision, head_dim);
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
            let (w_q, b_q, bq_bytes) = upload_linear_and_bias(
                ctx,
                &format!("l{i}-wq"),
                &format!("l{i}-bq"),
                &l.w_q,
                &l.b_q,
                precision,
            )?;
            let (w_k, b_k, bk_bytes) = upload_linear_and_bias(
                ctx,
                &format!("l{i}-wk"),
                &format!("l{i}-bk"),
                &l.w_k,
                &l.b_k,
                precision,
            )?;
            let (w_v, b_v, bv_bytes) = upload_linear_and_bias(
                ctx,
                &format!("l{i}-wv"),
                &format!("l{i}-bv"),
                &l.w_v,
                &l.b_v,
                precision,
            )?;
            let (w_o, b_o, bo_bytes) = upload_linear_and_bias(
                ctx,
                &format!("l{i}-wo"),
                &format!("l{i}-bo"),
                &l.w_o,
                &l.b_o,
                precision,
            )?;
            let (w_1, b_1, b1_bytes) = upload_linear_and_bias(
                ctx,
                &format!("l{i}-w1"),
                &format!("l{i}-b1"),
                &l.w_1,
                &l.b_1,
                precision,
            )?;
            let (w_2, b_2, b2_bytes) = upload_linear_and_bias(
                ctx,
                &format!("l{i}-w2"),
                &format!("l{i}-b2"),
                &l.w_2,
                &l.b_2,
                precision,
            )?;
            total_bytes += bq_bytes + bk_bytes + bv_bytes + bo_bytes + b1_bytes + b2_bytes;

            layers.push(GpuLayerWeights {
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
                    &format!("l{i}-aln-g"),
                    l.attn_ln_gamma.as_slice(),
                ),
                attn_ln_beta: buffer::storage_read_f32(
                    ctx,
                    &format!("l{i}-aln-b"),
                    l.attn_ln_beta.as_slice(),
                ),
                w_1,
                b_1,
                w_2,
                b_2,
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
            precision,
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
        let varlen = pack_varlen_batch(
            batch,
            self.config
                .max_position_embeddings
                .saturating_sub(self.config.position_offset),
            self.config.vocab_size,
        )?;
        let total_tokens_usize = varlen.total_tokens;

        let batch_len = u32::try_from(varlen.batch_size)
            .map_err(|_| GpuError::LengthOverflow(varlen.batch_size))?;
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
            *guard = Some(ScratchCache::new(ctx, self, cap_tokens, cap_batch));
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
        let pos_offset = u32::try_from(self.config.position_offset)
            .map_err(|_| GpuError::LengthOverflow(self.config.position_offset))?;
        ctx.queue.write_buffer(
            &cache.emb_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: total_tokens,
                b: hidden,
                _pad0: pos_offset,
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
            &cache.attn_params,
            0,
            bytemuck::bytes_of(&AttentionParams {
                seq_len: total_tokens,
                hidden_size: hidden,
                num_heads: heads,
                head_dim,
                is_causal: 0,
                num_kv_heads: heads,
                kv_hidden: hidden,
                _pad2: 0,
            }),
        );
        ctx.queue.write_buffer(
            &cache.gelu_params,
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
        let wg_mm_hh = self.precision.matmul_workgroups(hidden, total_tokens);
        let wg_mm_hi = self.precision.matmul_workgroups(inter, total_tokens);
        let wg_mm_ih = self.precision.matmul_workgroups(hidden, total_tokens);

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bert-forward-batch"),
            });

        self.kernels.embed_lookup.encode_bound(
            &mut encoder,
            "embed-lookup",
            &cache.embed_bg,
            wg_emb,
        );
        self.kernels.layer_norm.encode_bound(
            &mut encoder,
            "emb-ln",
            &cache.emb_ln_bg,
            [total_tokens, 1, 1],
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
                varlen_attention_workgroups(self.kernels.use_fa2_d64, total_tokens, heads),
            );
            self.kernels
                .matmul_bias
                .encode_bound(&mut encoder, "attn-o", &bgs.attn_o, wg_mm_hh);
            self.kernels.res_layer_norm.encode_bound(
                &mut encoder,
                "attn-res-ln",
                &bgs.attn_res_ln,
                [total_tokens, 1, 1],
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
            self.kernels.res_layer_norm.encode_bound(
                &mut encoder,
                "ffn-res-ln",
                &bgs.ffn_res_ln,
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
            "pool-l2",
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
    use embedroute_core::BertLayerWeights;

    fn zeros(dims: &[usize]) -> Tensor {
        Tensor::zeros(TensorShape::new(dims.to_vec()).unwrap())
    }

    #[test]
    fn scratch_bytes_grows_with_capacity_and_matches_breakdown() {
        let ctx = GpuContext::new().expect("wgpu adapter should initialize");
        let h = 32;
        let inter = 64;
        let config = BertConfig {
            vocab_size: 64,
            hidden_size: h,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            intermediate_size: inter,
            max_position_embeddings: 32,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            pooling: PoolingStrategy::Mean,
            position_offset: 0,
        };
        let weights = BertWeights {
            config,
            word_embeddings: zeros(&[64, h]),
            position_embeddings: zeros(&[32, h]),
            token_type_embeddings: zeros(&[2, h]),
            emb_ln_gamma: zeros(&[h]),
            emb_ln_beta: zeros(&[h]),
            layers: vec![BertLayerWeights {
                w_q: zeros(&[h, h]),
                b_q: zeros(&[h]),
                w_k: zeros(&[h, h]),
                b_k: zeros(&[h]),
                w_v: zeros(&[h, h]),
                b_v: zeros(&[h]),
                w_o: zeros(&[h, h]),
                b_o: zeros(&[h]),
                attn_ln_gamma: zeros(&[h]),
                attn_ln_beta: zeros(&[h]),
                w_1: zeros(&[h, inter]),
                b_1: zeros(&[inter]),
                w_2: zeros(&[inter, h]),
                b_2: zeros(&[h]),
                ffn_ln_gamma: zeros(&[h]),
                ffn_ln_beta: zeros(&[h]),
            }],
        };

        let model = GpuBertModel::from_weights(&ctx, &weights).unwrap();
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
            let i_b = (cap_tokens * inter * std::mem::size_of::<f32>()) as u64;
            let p_b = (cap_batch * h * std::mem::size_of::<f32>()) as u64;
            let uniforms = (7 * 16 + 32) as u64;
            3 * u32_b + cu_b + 7 * h_b + 2 * i_b + 2 * p_b + uniforms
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

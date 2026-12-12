use bytemuck::{Pod, Zeroable};
use embedroute_core::{CoreError, Tensor};

use crate::{GpuContext, GpuError, buffer, dispatch};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct AttentionParams {
    pub seq_len: u32,
    pub hidden_size: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub is_causal: u32,
    pub num_kv_heads: u32,
    pub kv_hidden: u32,
    pub _pad2: u32,
}

pub fn attention_gpu(
    ctx: &GpuContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attention_mask: &[u32],
    num_heads: usize,
) -> Result<Tensor, GpuError> {
    attention_with_causal_gpu(ctx, q, k, v, attention_mask, num_heads, false)
}

pub fn attention_with_causal_gpu(
    ctx: &GpuContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attention_mask: &[u32],
    num_heads: usize,
    is_causal: bool,
) -> Result<Tensor, GpuError> {
    attention_gqa_with_causal_gpu(
        ctx,
        q,
        k,
        v,
        attention_mask,
        num_heads,
        num_heads,
        is_causal,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_gqa_with_causal_gpu(
    ctx: &GpuContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attention_mask: &[u32],
    num_heads: usize,
    num_kv_heads: usize,
    is_causal: bool,
) -> Result<Tensor, GpuError> {
    let (seq_len_usize, hidden_usize) = q.dims_2d()?;
    if num_heads == 0 || !hidden_usize.is_multiple_of(num_heads) {
        return Err(CoreError::InvalidConfig(format!(
            "hidden_size {hidden_usize} is not divisible by num_heads {num_heads}"
        ))
        .into());
    }
    let head_dim_usize = hidden_usize / num_heads;
    if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(CoreError::InvalidConfig(format!(
            "num_heads {num_heads} is not divisible by num_kv_heads {num_kv_heads}"
        ))
        .into());
    }
    let kv_hidden_usize = num_kv_heads * head_dim_usize;
    if k.dims_2d()? != (seq_len_usize, kv_hidden_usize)
        || v.dims_2d()? != (seq_len_usize, kv_hidden_usize)
    {
        return Err(CoreError::InvalidConfig(
            "k, v must share [seq_len, num_kv_heads * head_dim] shape".to_string(),
        )
        .into());
    }
    if attention_mask.len() != seq_len_usize {
        return Err(CoreError::LengthMismatch {
            left: attention_mask.len(),
            right: seq_len_usize,
        }
        .into());
    }
    if head_dim_usize > 256 {
        return Err(CoreError::InvalidConfig(format!(
            "head_dim {head_dim_usize} exceeds WGSL shared scratch limit 256"
        ))
        .into());
    }

    let seq_len =
        u32::try_from(seq_len_usize).map_err(|_| GpuError::LengthOverflow(seq_len_usize))?;
    let hidden_size =
        u32::try_from(hidden_usize).map_err(|_| GpuError::LengthOverflow(hidden_usize))?;
    let heads = u32::try_from(num_heads).map_err(|_| GpuError::LengthOverflow(num_heads))?;
    let kv_heads =
        u32::try_from(num_kv_heads).map_err(|_| GpuError::LengthOverflow(num_kv_heads))?;
    let kv_hidden =
        u32::try_from(kv_hidden_usize).map_err(|_| GpuError::LengthOverflow(kv_hidden_usize))?;
    let head_dim =
        u32::try_from(head_dim_usize).map_err(|_| GpuError::LengthOverflow(head_dim_usize))?;

    let slice = q.as_slice();
    let byte_len = std::mem::size_of_val(slice) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "attn-params",
        &AttentionParams {
            seq_len,
            hidden_size,
            num_heads: heads,
            head_dim,
            is_causal: u32::from(is_causal),
            num_kv_heads: kv_heads,
            kv_hidden,
            _pad2: 0,
        },
    );
    let q_buf = buffer::storage_read_f32(ctx, "attn-q", slice);
    let k_buf = buffer::storage_read_f32(ctx, "attn-k", k.as_slice());
    let v_buf = buffer::storage_read_f32(ctx, "attn-v", v.as_slice());
    let mask_buf = buffer::storage_read_u32(ctx, "attn-mask", attention_mask);
    let out_buf = buffer::storage_rw_buffer(ctx, "attn-out", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "attention",
        wgpu::include_wgsl!("../shaders/attention.wgsl"),
        &[&params_buf, &q_buf, &k_buf, &v_buf, &mask_buf, &out_buf],
        [seq_len, heads, 1],
    );

    let data = buffer::readback_f32(ctx, &out_buf, slice.len())?;
    Ok(Tensor::new(data, q.shape().clone())?)
}

use bytemuck::{Pod, Zeroable};
use embedroute_core::{CoreError, KV_PAGE_SIZE, Tensor};

use crate::{GpuContext, GpuError, buffer, dispatch};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PagedAttentionParams {
    pub num_heads: u32,
    pub head_dim: u32,
    pub max_blocks_per_seq: u32,
    pub page_size: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn attention_paged_gpu(
    ctx: &GpuContext,
    q: &Tensor,
    k_cache: &[f32],
    v_cache: &[f32],
    block_tables: &[u32],
    context_lens: &[u32],
    num_heads: usize,
    head_dim: usize,
    max_blocks_per_seq: usize,
) -> Result<Tensor, GpuError> {
    let (batch_size_usize, hidden_usize) = q.dims_2d()?;
    if num_heads == 0 || head_dim == 0 || hidden_usize != num_heads * head_dim {
        return Err(CoreError::InvalidConfig(
            "invalid num_heads/head_dim for attention_paged_gpu".to_string(),
        )
        .into());
    }
    if head_dim > 256 {
        return Err(CoreError::InvalidConfig(format!(
            "head_dim {head_dim} exceeds WGSL shared limit 256"
        ))
        .into());
    }
    if context_lens.len() != batch_size_usize
        || block_tables.len() != batch_size_usize * max_blocks_per_seq
    {
        return Err(CoreError::InvalidConfig(
            "context_lens or block_tables shape mismatch".to_string(),
        )
        .into());
    }

    let batch_size =
        u32::try_from(batch_size_usize).map_err(|_| GpuError::LengthOverflow(batch_size_usize))?;
    let heads = u32::try_from(num_heads).map_err(|_| GpuError::LengthOverflow(num_heads))?;
    let hdim = u32::try_from(head_dim).map_err(|_| GpuError::LengthOverflow(head_dim))?;
    let max_blk = u32::try_from(max_blocks_per_seq)
        .map_err(|_| GpuError::LengthOverflow(max_blocks_per_seq))?;
    let page_sz =
        u32::try_from(KV_PAGE_SIZE).map_err(|_| GpuError::LengthOverflow(KV_PAGE_SIZE))?;

    let q_slice = q.as_slice();
    let out_bytes = std::mem::size_of_val(q_slice) as u64;
    let params_buf = buffer::uniform_buffer(
        ctx,
        "paged-attn-params",
        &PagedAttentionParams {
            num_heads: heads,
            head_dim: hdim,
            max_blocks_per_seq: max_blk,
            page_size: page_sz,
        },
    );
    let q_buf = buffer::storage_read_f32(ctx, "paged-attn-q", q_slice);
    let k_buf = buffer::storage_read_f32(ctx, "paged-attn-k", k_cache);
    let v_buf = buffer::storage_read_f32(ctx, "paged-attn-v", v_cache);
    let bt_buf = buffer::storage_read_u32(ctx, "paged-attn-bt", block_tables);
    let cl_buf = buffer::storage_read_u32(ctx, "paged-attn-cl", context_lens);
    let out_buf = buffer::storage_rw_buffer(ctx, "paged-attn-out", out_bytes);

    dispatch::dispatch_compute(
        ctx,
        "attention-paged",
        wgpu::include_wgsl!("../shaders/attention_paged.wgsl"),
        &[
            &params_buf,
            &q_buf,
            &k_buf,
            &v_buf,
            &bt_buf,
            &cl_buf,
            &out_buf,
        ],
        [batch_size, heads, 1],
    );

    let data = buffer::readback_f32(ctx, &out_buf, q_slice.len())?;
    Ok(Tensor::new(data, q.shape().clone())?)
}

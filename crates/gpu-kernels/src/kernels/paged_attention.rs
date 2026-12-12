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
    pub num_kv_heads: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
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
    attention_paged_gqa_gpu(
        ctx,
        q,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        num_heads,
        num_heads,
        head_dim,
        max_blocks_per_seq,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_paged_gqa_gpu(
    ctx: &GpuContext,
    q: &Tensor,
    k_cache: &[f32],
    v_cache: &[f32],
    block_tables: &[u32],
    context_lens: &[u32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_blocks_per_seq: usize,
) -> Result<Tensor, GpuError> {
    let (batch_size_usize, hidden_usize) = q.dims_2d()?;
    if num_heads == 0
        || num_kv_heads == 0
        || !num_heads.is_multiple_of(num_kv_heads)
        || head_dim == 0
        || hidden_usize != num_heads * head_dim
    {
        return Err(CoreError::InvalidConfig(
            "invalid num_heads/num_kv_heads/head_dim for attention_paged_gqa_gpu".to_string(),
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
    let kv_heads =
        u32::try_from(num_kv_heads).map_err(|_| GpuError::LengthOverflow(num_kv_heads))?;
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
            num_kv_heads: kv_heads,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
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

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ReshapeAndCacheParams {
    pub num_tokens: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_gpu(
    ctx: &GpuContext,
    k_src: &[f32],
    v_src: &[f32],
    slot_mapping: &[u32],
    num_kv_heads: usize,
    head_dim: usize,
    k_cache: &mut [f32],
    v_cache: &mut [f32],
) -> Result<(), GpuError> {
    let num_tokens_usize = slot_mapping.len();
    let kv_hidden = num_kv_heads * head_dim;
    let page_stride = num_kv_heads * KV_PAGE_SIZE * head_dim;
    if kv_hidden == 0
        || k_src.len() != num_tokens_usize * kv_hidden
        || v_src.len() != num_tokens_usize * kv_hidden
        || k_cache.len() != v_cache.len()
        || !k_cache.len().is_multiple_of(page_stride)
    {
        return Err(CoreError::InvalidConfig(
            "invalid reshape_and_cache_gpu tensor dimensions".to_string(),
        )
        .into());
    }
    if num_tokens_usize == 0 {
        return Ok(());
    }

    let num_tokens =
        u32::try_from(num_tokens_usize).map_err(|_| GpuError::LengthOverflow(num_tokens_usize))?;
    let kv_heads =
        u32::try_from(num_kv_heads).map_err(|_| GpuError::LengthOverflow(num_kv_heads))?;
    let hdim = u32::try_from(head_dim).map_err(|_| GpuError::LengthOverflow(head_dim))?;
    let page_sz =
        u32::try_from(KV_PAGE_SIZE).map_err(|_| GpuError::LengthOverflow(KV_PAGE_SIZE))?;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "reshape-cache-params",
        &ReshapeAndCacheParams {
            num_tokens,
            num_kv_heads: kv_heads,
            head_dim: hdim,
            page_size: page_sz,
        },
    );
    let k_src_buf = buffer::storage_read_f32(ctx, "reshape-k-src", k_src);
    let v_src_buf = buffer::storage_read_f32(ctx, "reshape-v-src", v_src);
    let slot_buf = buffer::storage_read_u32(ctx, "reshape-slots", slot_mapping);
    let k_cache_buf = buffer::storage_rw_buffer_init(ctx, "reshape-k-cache", k_cache);
    let v_cache_buf = buffer::storage_rw_buffer_init(ctx, "reshape-v-cache", v_cache);

    let total = num_tokens * kv_heads * hdim;
    dispatch::dispatch_compute(
        ctx,
        "reshape-and-cache",
        wgpu::include_wgsl!("../shaders/reshape_and_cache.wgsl"),
        &[
            &params_buf,
            &k_src_buf,
            &v_src_buf,
            &slot_buf,
            &k_cache_buf,
            &v_cache_buf,
        ],
        [total.div_ceil(64), 1, 1],
    );

    let out_k = buffer::readback_f32(ctx, &k_cache_buf, k_cache.len())?;
    let out_v = buffer::readback_f32(ctx, &v_cache_buf, v_cache.len())?;
    k_cache.copy_from_slice(&out_k);
    v_cache.copy_from_slice(&out_v);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_f16_gpu(
    ctx: &GpuContext,
    k_src: &[f32],
    v_src: &[f32],
    slot_mapping: &[u32],
    num_kv_heads: usize,
    head_dim: usize,
    k_cache: &mut [u32],
    v_cache: &mut [u32],
) -> Result<(), GpuError> {
    let num_tokens_usize = slot_mapping.len();
    let kv_hidden = num_kv_heads * head_dim;
    let half_dim = head_dim / 2;
    let page_stride = num_kv_heads * KV_PAGE_SIZE * half_dim;
    if kv_hidden == 0
        || !head_dim.is_multiple_of(2)
        || k_src.len() != num_tokens_usize * kv_hidden
        || v_src.len() != num_tokens_usize * kv_hidden
        || k_cache.len() != v_cache.len()
        || !k_cache.len().is_multiple_of(page_stride)
    {
        return Err(CoreError::InvalidConfig(
            "invalid reshape_and_cache_f16_gpu tensor dimensions".to_string(),
        )
        .into());
    }
    if num_tokens_usize == 0 {
        return Ok(());
    }

    let num_tokens =
        u32::try_from(num_tokens_usize).map_err(|_| GpuError::LengthOverflow(num_tokens_usize))?;
    let kv_heads =
        u32::try_from(num_kv_heads).map_err(|_| GpuError::LengthOverflow(num_kv_heads))?;
    let hdim = u32::try_from(head_dim).map_err(|_| GpuError::LengthOverflow(head_dim))?;
    let page_sz =
        u32::try_from(KV_PAGE_SIZE).map_err(|_| GpuError::LengthOverflow(KV_PAGE_SIZE))?;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "reshape-f16-params",
        &ReshapeAndCacheParams {
            num_tokens,
            num_kv_heads: kv_heads,
            head_dim: hdim,
            page_size: page_sz,
        },
    );
    let k_src_buf = buffer::storage_read_f32(ctx, "reshape-f16-k-src", k_src);
    let v_src_buf = buffer::storage_read_f32(ctx, "reshape-f16-v-src", v_src);
    let slot_buf = buffer::storage_read_u32(ctx, "reshape-f16-slots", slot_mapping);
    let k_cache_buf = buffer::storage_rw_buffer_init_u32(ctx, "reshape-f16-k-cache", k_cache);
    let v_cache_buf = buffer::storage_rw_buffer_init_u32(ctx, "reshape-f16-v-cache", v_cache);

    let total = num_tokens * kv_heads * (hdim / 2);
    dispatch::dispatch_compute(
        ctx,
        "reshape-and-cache-f16",
        wgpu::include_wgsl!("../shaders/reshape_and_cache_f16.wgsl"),
        &[
            &params_buf,
            &k_src_buf,
            &v_src_buf,
            &slot_buf,
            &k_cache_buf,
            &v_cache_buf,
        ],
        [total.div_ceil(64), 1, 1],
    );

    let out_k = buffer::readback_u32(ctx, &k_cache_buf, k_cache.len())?;
    let out_v = buffer::readback_u32(ctx, &v_cache_buf, v_cache.len())?;
    k_cache.copy_from_slice(&out_k);
    v_cache.copy_from_slice(&out_v);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn attention_paged_f16_gpu(
    ctx: &GpuContext,
    q: &Tensor,
    k_cache: &[u32],
    v_cache: &[u32],
    block_tables: &[u32],
    context_lens: &[u32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_blocks_per_seq: usize,
) -> Result<Tensor, GpuError> {
    let (batch_size_usize, hidden_usize) = q.dims_2d()?;
    if num_heads == 0
        || num_kv_heads == 0
        || !num_heads.is_multiple_of(num_kv_heads)
        || head_dim == 0
        || !head_dim.is_multiple_of(2)
        || head_dim > 256
        || hidden_usize != num_heads * head_dim
        || context_lens.len() != batch_size_usize
        || block_tables.len() != batch_size_usize * max_blocks_per_seq
    {
        return Err(CoreError::InvalidConfig(
            "invalid attention_paged_f16_gpu arguments".to_string(),
        )
        .into());
    }

    let batch_size =
        u32::try_from(batch_size_usize).map_err(|_| GpuError::LengthOverflow(batch_size_usize))?;
    let heads = u32::try_from(num_heads).map_err(|_| GpuError::LengthOverflow(num_heads))?;
    let kv_heads =
        u32::try_from(num_kv_heads).map_err(|_| GpuError::LengthOverflow(num_kv_heads))?;
    let hdim = u32::try_from(head_dim).map_err(|_| GpuError::LengthOverflow(head_dim))?;
    let max_blk = u32::try_from(max_blocks_per_seq)
        .map_err(|_| GpuError::LengthOverflow(max_blocks_per_seq))?;
    let page_sz =
        u32::try_from(KV_PAGE_SIZE).map_err(|_| GpuError::LengthOverflow(KV_PAGE_SIZE))?;

    let q_slice = q.as_slice();
    let out_bytes = std::mem::size_of_val(q_slice) as u64;
    let params_buf = buffer::uniform_buffer(
        ctx,
        "paged-attn-f16-params",
        &PagedAttentionParams {
            num_heads: heads,
            head_dim: hdim,
            max_blocks_per_seq: max_blk,
            page_size: page_sz,
            num_kv_heads: kv_heads,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        },
    );
    let q_buf = buffer::storage_read_f32(ctx, "paged-attn-f16-q", q_slice);
    let k_buf = buffer::storage_read_u32(ctx, "paged-attn-f16-k", k_cache);
    let v_buf = buffer::storage_read_u32(ctx, "paged-attn-f16-v", v_cache);
    let bt_buf = buffer::storage_read_u32(ctx, "paged-attn-f16-bt", block_tables);
    let cl_buf = buffer::storage_read_u32(ctx, "paged-attn-f16-cl", context_lens);
    let out_buf = buffer::storage_rw_buffer(ctx, "paged-attn-f16-out", out_bytes);

    dispatch::dispatch_compute(
        ctx,
        "attention-paged-f16",
        wgpu::include_wgsl!("../shaders/attention_paged_f16.wgsl"),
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

#[allow(clippy::too_many_arguments)]
pub fn attention_paged_splitk_gpu(
    ctx: &GpuContext,
    q: &Tensor,
    k_cache: &[f32],
    v_cache: &[f32],
    block_tables: &[u32],
    context_lens: &[u32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_blocks_per_seq: usize,
    num_splits: usize,
) -> Result<Tensor, GpuError> {
    let (batch_size_usize, hidden_usize) = q.dims_2d()?;
    if num_heads == 0
        || num_kv_heads == 0
        || !num_heads.is_multiple_of(num_kv_heads)
        || head_dim == 0
        || head_dim > 256
        || num_splits == 0
        || hidden_usize != num_heads * head_dim
        || context_lens.len() != batch_size_usize
        || block_tables.len() != batch_size_usize * max_blocks_per_seq
    {
        return Err(CoreError::InvalidConfig(
            "invalid attention_paged_splitk_gpu arguments".to_string(),
        )
        .into());
    }

    let batch_size =
        u32::try_from(batch_size_usize).map_err(|_| GpuError::LengthOverflow(batch_size_usize))?;
    let heads = u32::try_from(num_heads).map_err(|_| GpuError::LengthOverflow(num_heads))?;
    let kv_heads =
        u32::try_from(num_kv_heads).map_err(|_| GpuError::LengthOverflow(num_kv_heads))?;
    let hdim = u32::try_from(head_dim).map_err(|_| GpuError::LengthOverflow(head_dim))?;
    let max_blk = u32::try_from(max_blocks_per_seq)
        .map_err(|_| GpuError::LengthOverflow(max_blocks_per_seq))?;
    let page_sz =
        u32::try_from(KV_PAGE_SIZE).map_err(|_| GpuError::LengthOverflow(KV_PAGE_SIZE))?;
    let splits = u32::try_from(num_splits).map_err(|_| GpuError::LengthOverflow(num_splits))?;

    let q_slice = q.as_slice();
    let out_bytes = std::mem::size_of_val(q_slice) as u64;
    let total_slots = batch_size_usize * num_heads * num_splits;
    let partial_buf =
        buffer::storage_rw_buffer(ctx, "splitk-partial", (total_slots * head_dim * 4) as u64);
    let split_m_buf = buffer::storage_rw_buffer(ctx, "splitk-m", (total_slots * 4) as u64);
    let split_l_buf = buffer::storage_rw_buffer(ctx, "splitk-l", (total_slots * 4) as u64);

    let params_buf = buffer::uniform_buffer(
        ctx,
        "splitk-params",
        &PagedAttentionParams {
            num_heads: heads,
            head_dim: hdim,
            max_blocks_per_seq: max_blk,
            page_size: page_sz,
            num_kv_heads: kv_heads,
            _pad0: splits,
            _pad1: 0,
            _pad2: 0,
        },
    );
    let q_buf = buffer::storage_read_f32(ctx, "splitk-q", q_slice);
    let k_buf = buffer::storage_read_f32(ctx, "splitk-k", k_cache);
    let v_buf = buffer::storage_read_f32(ctx, "splitk-v", v_cache);
    let bt_buf = buffer::storage_read_u32(ctx, "splitk-bt", block_tables);
    let cl_buf = buffer::storage_read_u32(ctx, "splitk-cl", context_lens);
    let out_buf = buffer::storage_rw_buffer(ctx, "splitk-out", out_bytes);

    let stage1 = dispatch::CompiledKernel::new(
        ctx,
        "attn-paged-splitk",
        wgpu::include_wgsl!("../shaders/attention_paged_splitk.wgsl"),
    );
    let stage2 = dispatch::CompiledKernel::new(
        ctx,
        "attn-paged-splitk-reduce",
        wgpu::include_wgsl!("../shaders/attention_paged_splitk_reduce.wgsl"),
    );

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("flash-decode-splitk"),
        });
    stage1.encode(
        ctx,
        &mut encoder,
        "splitk-stage1",
        &[
            &params_buf,
            &q_buf,
            &k_buf,
            &v_buf,
            &bt_buf,
            &cl_buf,
            &partial_buf,
            &split_m_buf,
            &split_l_buf,
        ],
        [batch_size, heads, splits],
    );
    stage2.encode(
        ctx,
        &mut encoder,
        "splitk-stage2",
        &[
            &params_buf,
            &partial_buf,
            &split_m_buf,
            &split_l_buf,
            &out_buf,
        ],
        [batch_size, heads, 1],
    );
    ctx.queue.submit(Some(encoder.finish()));

    let data = buffer::readback_f32(ctx, &out_buf, q_slice.len())?;
    Ok(Tensor::new(data, q.shape().clone())?)
}

use bytemuck::{Pod, Zeroable};
use embedroute_core::{CoreError, Tensor};

use crate::{GpuContext, GpuError, buffer, dispatch};

const WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RopeParams {
    seq_len: u32,
    hidden_size: u32,
    head_dim: u32,
    base_theta: f32,
}

pub fn rope_gpu(
    ctx: &GpuContext,
    x: &Tensor,
    head_dim: usize,
    base_theta: f32,
) -> Result<Tensor, GpuError> {
    let (seq_usize, hidden_usize) = x.dims_2d()?;
    if head_dim == 0 || !head_dim.is_multiple_of(2) || !hidden_usize.is_multiple_of(head_dim) {
        return Err(CoreError::InvalidConfig(format!(
            "hidden {hidden_usize} and even head_dim {head_dim} incompatible for RoPE"
        ))
        .into());
    }

    let seq_len = u32::try_from(seq_usize).map_err(|_| GpuError::LengthOverflow(seq_usize))?;
    let hidden_size =
        u32::try_from(hidden_usize).map_err(|_| GpuError::LengthOverflow(hidden_usize))?;
    let hd = u32::try_from(head_dim).map_err(|_| GpuError::LengthOverflow(head_dim))?;

    let slice = x.as_slice();
    let byte_len = std::mem::size_of_val(slice) as u64;
    let total_pairs = seq_len * (hidden_size / 2);

    let params_buf = buffer::uniform_buffer(
        ctx,
        "rope-params",
        &RopeParams {
            seq_len,
            hidden_size,
            head_dim: hd,
            base_theta,
        },
    );
    let x_buf = buffer::storage_read_f32(ctx, "rope-x", slice);
    let out_buf = buffer::storage_rw_buffer(ctx, "rope-out", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "rope",
        wgpu::include_wgsl!("../shaders/rope.wgsl"),
        &[&params_buf, &x_buf, &out_buf],
        [total_pairs.div_ceil(WORKGROUP_SIZE), 1, 1],
    );

    let data = buffer::readback_f32(ctx, &out_buf, slice.len())?;
    Ok(Tensor::new(data, x.shape().clone())?)
}

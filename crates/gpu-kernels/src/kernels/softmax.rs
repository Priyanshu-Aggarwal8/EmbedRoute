use bytemuck::{Pod, Zeroable};
use embedroute_core::Tensor;

use crate::{GpuContext, GpuError, buffer, dispatch};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SoftmaxParams {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
}

pub fn softmax_gpu(ctx: &GpuContext, x: &Tensor) -> Result<Tensor, GpuError> {
    let (rows_usize, cols_usize) = x.dims_2d()?;
    let rows = u32::try_from(rows_usize).map_err(|_| GpuError::LengthOverflow(rows_usize))?;
    let cols = u32::try_from(cols_usize).map_err(|_| GpuError::LengthOverflow(cols_usize))?;
    let slice = x.as_slice();
    let byte_len = std::mem::size_of_val(slice) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "softmax-params",
        &SoftmaxParams {
            rows,
            cols,
            _pad0: 0,
            _pad1: 0,
        },
    );
    let x_buf = buffer::storage_read_f32(ctx, "softmax-x", slice);
    let out_buf = buffer::storage_rw_buffer(ctx, "softmax-out", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "softmax",
        wgpu::include_wgsl!("../shaders/softmax.wgsl"),
        &[&params_buf, &x_buf, &out_buf],
        [rows, 1, 1],
    );

    let data = buffer::readback_f32(ctx, &out_buf, slice.len())?;
    Ok(Tensor::new(data, x.shape().clone())?)
}

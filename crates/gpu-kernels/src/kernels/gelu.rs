use bytemuck::{Pod, Zeroable};
use embedroute_core::Tensor;

use crate::{GpuContext, GpuError, buffer, dispatch};

const WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GeluParams {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

pub fn gelu_gpu(ctx: &GpuContext, x: &Tensor) -> Result<Tensor, GpuError> {
    let slice = x.as_slice();
    let len = u32::try_from(slice.len()).map_err(|_| GpuError::LengthOverflow(slice.len()))?;
    let byte_len = std::mem::size_of_val(slice) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "gelu-params",
        &GeluParams {
            len,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        },
    );
    let x_buf = buffer::storage_read_f32(ctx, "gelu-x", slice);
    let out_buf = buffer::storage_rw_buffer(ctx, "gelu-out", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "gelu",
        wgpu::include_wgsl!("../shaders/gelu.wgsl"),
        &[&params_buf, &x_buf, &out_buf],
        [len.div_ceil(WORKGROUP_SIZE), 1, 1],
    );

    let data = buffer::readback_f32(ctx, &out_buf, slice.len())?;
    Ok(Tensor::new(data, x.shape().clone())?)
}

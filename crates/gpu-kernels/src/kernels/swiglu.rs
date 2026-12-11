use bytemuck::{Pod, Zeroable};
use embedroute_core::{CoreError, Tensor};

use crate::{GpuContext, GpuError, buffer, dispatch};

const WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SwigluParams {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

pub fn swiglu_gpu(ctx: &GpuContext, gate: &Tensor, up: &Tensor) -> Result<Tensor, GpuError> {
    if gate.shape() != up.shape() {
        return Err(CoreError::LengthMismatch {
            left: gate.as_slice().len(),
            right: up.as_slice().len(),
        }
        .into());
    }

    let g_slice = gate.as_slice();
    let len = u32::try_from(g_slice.len()).map_err(|_| GpuError::LengthOverflow(g_slice.len()))?;
    let byte_len = std::mem::size_of_val(g_slice) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "swiglu-params",
        &SwigluParams {
            len,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        },
    );
    let gate_buf = buffer::storage_read_f32(ctx, "swiglu-gate", g_slice);
    let up_buf = buffer::storage_read_f32(ctx, "swiglu-up", up.as_slice());
    let out_buf = buffer::storage_rw_buffer(ctx, "swiglu-out", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "swiglu",
        wgpu::include_wgsl!("../shaders/swiglu.wgsl"),
        &[&params_buf, &gate_buf, &up_buf, &out_buf],
        [len.div_ceil(WORKGROUP_SIZE), 1, 1],
    );

    let data = buffer::readback_f32(ctx, &out_buf, g_slice.len())?;
    Ok(Tensor::new(data, gate.shape().clone())?)
}

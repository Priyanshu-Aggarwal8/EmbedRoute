use bytemuck::{Pod, Zeroable};
use embedroute_core::CoreError;

use crate::{GpuContext, GpuError, buffer, dispatch};

const WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct VecAddParams {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

pub fn vec_add_gpu(ctx: &GpuContext, a: &[f32], b: &[f32]) -> Result<Vec<f32>, GpuError> {
    if a.len() != b.len() {
        return Err(CoreError::LengthMismatch {
            left: a.len(),
            right: b.len(),
        }
        .into());
    }
    if a.is_empty() {
        return Ok(Vec::new());
    }

    let len = u32::try_from(a.len()).map_err(|_| GpuError::LengthOverflow(a.len()))?;
    let byte_len = std::mem::size_of_val(a) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "vec-add-params",
        &VecAddParams {
            len,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        },
    );
    let a_buf = buffer::storage_read_f32(ctx, "vec-add-a", a);
    let b_buf = buffer::storage_read_f32(ctx, "vec-add-b", b);
    let out_buf = buffer::storage_rw_buffer(ctx, "vec-add-out", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "vec-add",
        wgpu::include_wgsl!("../shaders/vec_add.wgsl"),
        &[&params_buf, &a_buf, &b_buf, &out_buf],
        [len.div_ceil(WORKGROUP_SIZE), 1, 1],
    );

    buffer::readback_f32(ctx, &out_buf, a.len())
}

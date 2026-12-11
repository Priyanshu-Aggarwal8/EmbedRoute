use bytemuck::{Pod, Zeroable};
use embedroute_core::{CoreError, Tensor, TensorShape};

use crate::{GpuContext, GpuError, buffer, dispatch};

const TILE_SIZE: u32 = 16;
const REG_TILE_SIZE: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MatmulParams {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

pub fn matmul_gpu(ctx: &GpuContext, a: &Tensor, b: &Tensor) -> Result<Tensor, GpuError> {
    let (m_usize, k_left) = a.dims_2d()?;
    let (k_right, n_usize) = b.dims_2d()?;
    if k_left != k_right {
        return Err(CoreError::MatmulDimMismatch {
            left_k: k_left,
            right_k: k_right,
        }
        .into());
    }

    let m = u32::try_from(m_usize).map_err(|_| GpuError::LengthOverflow(m_usize))?;
    let n = u32::try_from(n_usize).map_err(|_| GpuError::LengthOverflow(n_usize))?;
    let k = u32::try_from(k_left).map_err(|_| GpuError::LengthOverflow(k_left))?;

    let out_len = m_usize
        .checked_mul(n_usize)
        .ok_or(GpuError::LengthOverflow(usize::MAX))?;
    let out_bytes = (out_len * std::mem::size_of::<f32>()) as u64;

    let params_buf =
        buffer::uniform_buffer(ctx, "matmul-params", &MatmulParams { m, n, k, _pad: 0 });
    let a_buf = buffer::storage_read_f32(ctx, "matmul-a", a.as_slice());
    let b_buf = buffer::storage_read_f32(ctx, "matmul-b", b.as_slice());
    let c_buf = buffer::storage_rw_buffer(ctx, "matmul-c", out_bytes);

    dispatch::dispatch_compute(
        ctx,
        "matmul",
        wgpu::include_wgsl!("../shaders/matmul.wgsl"),
        &[&params_buf, &a_buf, &b_buf, &c_buf],
        [n.div_ceil(TILE_SIZE), m.div_ceil(TILE_SIZE), 1],
    );

    let data = buffer::readback_f32(ctx, &c_buf, out_len)?;
    Ok(Tensor::new(
        data,
        TensorShape::new(vec![m_usize, n_usize])?,
    )?)
}

pub fn matmul_bias_gpu(
    ctx: &GpuContext,
    a: &Tensor,
    b: &Tensor,
    bias: &Tensor,
) -> Result<Tensor, GpuError> {
    let (m_usize, k_left) = a.dims_2d()?;
    let (k_right, n_usize) = b.dims_2d()?;
    if k_left != k_right {
        return Err(CoreError::MatmulDimMismatch {
            left_k: k_left,
            right_k: k_right,
        }
        .into());
    }
    let bias_len = bias.dims_1d()?;
    if bias_len != n_usize {
        return Err(CoreError::ParamLengthMismatch {
            expected: n_usize,
            actual: bias_len,
        }
        .into());
    }

    let m = u32::try_from(m_usize).map_err(|_| GpuError::LengthOverflow(m_usize))?;
    let n = u32::try_from(n_usize).map_err(|_| GpuError::LengthOverflow(n_usize))?;
    let k = u32::try_from(k_left).map_err(|_| GpuError::LengthOverflow(k_left))?;

    let out_len = m_usize
        .checked_mul(n_usize)
        .ok_or(GpuError::LengthOverflow(usize::MAX))?;
    let out_bytes = (out_len * std::mem::size_of::<f32>()) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "matmul-bias-params",
        &MatmulParams { m, n, k, _pad: 0 },
    );
    let a_buf = buffer::storage_read_f32(ctx, "matmul-bias-a", a.as_slice());
    let b_buf = buffer::storage_read_f32(ctx, "matmul-bias-b", b.as_slice());
    let bias_buf = buffer::storage_read_f32(ctx, "matmul-bias-v", bias.as_slice());
    let c_buf = buffer::storage_rw_buffer(ctx, "matmul-bias-c", out_bytes);

    dispatch::dispatch_compute(
        ctx,
        "matmul-bias",
        wgpu::include_wgsl!("../shaders/matmul_bias.wgsl"),
        &[&params_buf, &a_buf, &b_buf, &bias_buf, &c_buf],
        [n.div_ceil(REG_TILE_SIZE), m.div_ceil(REG_TILE_SIZE), 1],
    );

    let data = buffer::readback_f32(ctx, &c_buf, out_len)?;
    Ok(Tensor::new(
        data,
        TensorShape::new(vec![m_usize, n_usize])?,
    )?)
}

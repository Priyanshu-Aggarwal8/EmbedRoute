use bytemuck::{Pod, Zeroable};
use embedroute_core::{CoreError, I4_GROUP_SIZE, Tensor, TensorShape};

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

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MatmulF16Params {
    m: u32,
    n: u32,
    k: u32,
    n_pairs: u32,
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

pub fn matmul_bias_f16_gpu(
    ctx: &GpuContext,
    a: &Tensor,
    b_packed: &[u32],
    k_usize: usize,
    n_usize: usize,
    bias: &Tensor,
) -> Result<Tensor, GpuError> {
    matmul_bias_packed_impl(
        ctx,
        a,
        b_packed,
        k_usize,
        n_usize,
        2,
        bias.as_slice(),
        bias.dims_1d()?,
        wgpu::include_wgsl!("../shaders/matmul_bias_f16.wgsl"),
    )
}

pub fn matmul_bias_hw_f16_gpu(
    ctx: &GpuContext,
    a: &Tensor,
    b_packed: &[u32],
    k_usize: usize,
    n_usize: usize,
    bias: &Tensor,
) -> Result<Tensor, GpuError> {
    let shader = if ctx.supports_shader_f16 {
        wgpu::include_wgsl!("../shaders/matmul_bias_hw_f16.wgsl")
    } else {
        wgpu::include_wgsl!("../shaders/matmul_bias_f16.wgsl")
    };
    matmul_bias_packed_impl(
        ctx,
        a,
        b_packed,
        k_usize,
        n_usize,
        2,
        bias.as_slice(),
        bias.dims_1d()?,
        shader,
    )
}

pub fn matmul_bias_i8_gpu(
    ctx: &GpuContext,
    a: &Tensor,
    b_packed: &[u32],
    scales: &[f32],
    k_usize: usize,
    n_usize: usize,
    bias: &Tensor,
) -> Result<Tensor, GpuError> {
    if scales.len() != n_usize {
        return Err(CoreError::ParamLengthMismatch {
            expected: n_usize,
            actual: scales.len(),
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
    let mut scale_bias = Vec::with_capacity(n_usize * 2);
    for (&s, &b) in scales.iter().zip(bias.as_slice().iter()) {
        scale_bias.push(s);
        scale_bias.push(b);
    }
    matmul_bias_packed_impl(
        ctx,
        a,
        b_packed,
        k_usize,
        n_usize,
        4,
        &scale_bias,
        n_usize,
        wgpu::include_wgsl!("../shaders/matmul_bias_i8.wgsl"),
    )
}

pub fn matmul_bias_q4_k_gpu(
    ctx: &GpuContext,
    a: &Tensor,
    w_q4k_bytes: &[u8],
    n_usize: usize,
    bias: &Tensor,
) -> Result<Tensor, GpuError> {
    let (m_usize, k_usize) = a.dims_2d()?;
    if k_usize == 0 || !k_usize.is_multiple_of(256) {
        return Err(CoreError::InvalidConfig(format!(
            "matmul_bias_q4_k_gpu requires k multiple of 256, got {k_usize}"
        ))
        .into());
    }
    let blocks_per_row = k_usize / 256;
    let expected_bytes = n_usize * blocks_per_row * 144;
    if w_q4k_bytes.len() != expected_bytes {
        return Err(CoreError::ParamLengthMismatch {
            expected: expected_bytes,
            actual: w_q4k_bytes.len(),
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
    let words: Vec<u32> = w_q4k_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect();
    let m = u32::try_from(m_usize).map_err(|_| GpuError::LengthOverflow(m_usize))?;
    let n = u32::try_from(n_usize).map_err(|_| GpuError::LengthOverflow(n_usize))?;
    let k = u32::try_from(k_usize).map_err(|_| GpuError::LengthOverflow(k_usize))?;
    let bpr =
        u32::try_from(blocks_per_row).map_err(|_| GpuError::LengthOverflow(blocks_per_row))?;
    let out_len = m_usize
        .checked_mul(n_usize)
        .ok_or(GpuError::LengthOverflow(usize::MAX))?;
    let out_bytes = (out_len * std::mem::size_of::<f32>()) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "matmul-q4k-params",
        &MatmulF16Params {
            m,
            n,
            k,
            n_pairs: bpr,
        },
    );
    let a_buf = buffer::storage_read_f32(ctx, "matmul-q4k-a", a.as_slice());
    let w_buf = buffer::storage_read_u32(ctx, "matmul-q4k-w", &words);
    let bias_buf = buffer::storage_read_f32(ctx, "matmul-q4k-bias", bias.as_slice());
    let c_buf = buffer::storage_rw_buffer(ctx, "matmul-q4k-c", out_bytes);

    dispatch::dispatch_compute(
        ctx,
        "matmul-bias-q4k",
        wgpu::include_wgsl!("../shaders/matmul_bias_q4_k.wgsl"),
        &[&params_buf, &a_buf, &w_buf, &bias_buf, &c_buf],
        [n.div_ceil(64), m.div_ceil(4), 1],
    );
    let data = buffer::readback_f32(ctx, &c_buf, out_len)?;
    Ok(Tensor::new(
        data,
        TensorShape::new(vec![m_usize, n_usize])?,
    )?)
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_bias_i4_gpu(
    ctx: &GpuContext,
    a: &Tensor,
    b_packed: &[u32],
    scales: &[f32],
    group_size: usize,
    k_usize: usize,
    n_usize: usize,
    bias: &Tensor,
) -> Result<Tensor, GpuError> {
    if group_size != I4_GROUP_SIZE {
        return Err(CoreError::InvalidConfig(format!(
            "matmul_bias_i4_gpu requires group_size {I4_GROUP_SIZE}, got {group_size}"
        ))
        .into());
    }
    let expected_scales = k_usize.div_ceil(group_size) * n_usize;
    if scales.len() != expected_scales {
        return Err(CoreError::ParamLengthMismatch {
            expected: expected_scales,
            actual: scales.len(),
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
    let mut bias_and_scales = Vec::with_capacity(n_usize + scales.len());
    bias_and_scales.extend_from_slice(bias.as_slice());
    bias_and_scales.extend_from_slice(scales);
    matmul_bias_packed_impl(
        ctx,
        a,
        b_packed,
        k_usize,
        n_usize,
        8,
        &bias_and_scales,
        n_usize,
        wgpu::include_wgsl!("../shaders/matmul_bias_i4.wgsl"),
    )
}

#[allow(clippy::too_many_arguments)]
fn matmul_bias_packed_impl(
    ctx: &GpuContext,
    a: &Tensor,
    b_packed: &[u32],
    k_usize: usize,
    n_usize: usize,
    cols_per_word: usize,
    bias_data: &[f32],
    bias_len: usize,
    shader: wgpu::ShaderModuleDescriptor<'_>,
) -> Result<Tensor, GpuError> {
    let (m_usize, k_left) = a.dims_2d()?;
    if k_left != k_usize {
        return Err(CoreError::MatmulDimMismatch {
            left_k: k_left,
            right_k: k_usize,
        }
        .into());
    }
    let n_words_usize = n_usize.div_ceil(cols_per_word);
    let expected = k_usize * n_words_usize;
    if b_packed.len() != expected {
        return Err(CoreError::ParamLengthMismatch {
            expected,
            actual: b_packed.len(),
        }
        .into());
    }
    if bias_len != n_usize {
        return Err(CoreError::ParamLengthMismatch {
            expected: n_usize,
            actual: bias_len,
        }
        .into());
    }

    let m = u32::try_from(m_usize).map_err(|_| GpuError::LengthOverflow(m_usize))?;
    let n = u32::try_from(n_usize).map_err(|_| GpuError::LengthOverflow(n_usize))?;
    let k = u32::try_from(k_usize).map_err(|_| GpuError::LengthOverflow(k_usize))?;
    let n_pairs =
        u32::try_from(n_words_usize).map_err(|_| GpuError::LengthOverflow(n_words_usize))?;

    let out_len = m_usize
        .checked_mul(n_usize)
        .ok_or(GpuError::LengthOverflow(usize::MAX))?;
    let out_bytes = (out_len * std::mem::size_of::<f32>()) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "matmul-packed-params",
        &MatmulF16Params { m, n, k, n_pairs },
    );
    let a_buf = buffer::storage_read_f32(ctx, "matmul-packed-a", a.as_slice());
    let b_buf = buffer::storage_read_u32(ctx, "matmul-packed-b", b_packed);
    let bias_buf = buffer::storage_read_f32(ctx, "matmul-packed-bias", bias_data);
    let c_buf = buffer::storage_rw_buffer(ctx, "matmul-packed-c", out_bytes);

    dispatch::dispatch_compute(
        ctx,
        "matmul-bias-f16",
        shader,
        &[&params_buf, &a_buf, &b_buf, &bias_buf, &c_buf],
        [n.div_ceil(REG_TILE_SIZE), m.div_ceil(REG_TILE_SIZE), 1],
    );

    let data = buffer::readback_f32(ctx, &c_buf, out_len)?;
    Ok(Tensor::new(
        data,
        TensorShape::new(vec![m_usize, n_usize])?,
    )?)
}

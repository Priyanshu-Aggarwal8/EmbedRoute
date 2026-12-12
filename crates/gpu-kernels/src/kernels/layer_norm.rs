use bytemuck::{Pod, Zeroable};
use embedroute_core::{CoreError, Tensor};

use crate::{GpuContext, GpuError, buffer, dispatch};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LayerNormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
}

pub fn layer_norm_gpu(
    ctx: &GpuContext,
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f32,
) -> Result<Tensor, GpuError> {
    let (rows_usize, cols_usize) = x.dims_2d()?;
    let gamma_len = gamma.dims_1d()?;
    let beta_len = beta.dims_1d()?;
    if gamma_len != cols_usize {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols_usize,
            actual: gamma_len,
        }
        .into());
    }
    if beta_len != cols_usize {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols_usize,
            actual: beta_len,
        }
        .into());
    }

    let rows = u32::try_from(rows_usize).map_err(|_| GpuError::LengthOverflow(rows_usize))?;
    let cols = u32::try_from(cols_usize).map_err(|_| GpuError::LengthOverflow(cols_usize))?;
    let slice = x.as_slice();
    let byte_len = std::mem::size_of_val(slice) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "layer-norm-params",
        &LayerNormParams {
            rows,
            cols,
            eps,
            _pad: 0,
        },
    );
    let x_buf = buffer::storage_read_f32(ctx, "layer-norm-x", slice);
    let gamma_buf = buffer::storage_read_f32(ctx, "layer-norm-gamma", gamma.as_slice());
    let beta_buf = buffer::storage_read_f32(ctx, "layer-norm-beta", beta.as_slice());
    let out_buf = buffer::storage_rw_buffer(ctx, "layer-norm-out", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "layer-norm",
        wgpu::include_wgsl!("../shaders/layer_norm.wgsl"),
        &[&params_buf, &x_buf, &gamma_buf, &beta_buf, &out_buf],
        [rows, 1, 1],
    );

    let data = buffer::readback_f32(ctx, &out_buf, slice.len())?;
    Ok(Tensor::new(data, x.shape().clone())?)
}

pub fn residual_layer_norm_gpu(
    ctx: &GpuContext,
    a: &Tensor,
    b: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f32,
) -> Result<Tensor, GpuError> {
    let (rows_usize, cols_usize) = a.dims_2d()?;
    if b.dims_2d()? != (rows_usize, cols_usize) {
        return Err(CoreError::InvalidConfig(
            "residual_layer_norm inputs must share [rows, cols] shape".to_string(),
        )
        .into());
    }
    let gamma_len = gamma.dims_1d()?;
    let beta_len = beta.dims_1d()?;
    if gamma_len != cols_usize {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols_usize,
            actual: gamma_len,
        }
        .into());
    }
    if beta_len != cols_usize {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols_usize,
            actual: beta_len,
        }
        .into());
    }

    let rows = u32::try_from(rows_usize).map_err(|_| GpuError::LengthOverflow(rows_usize))?;
    let cols = u32::try_from(cols_usize).map_err(|_| GpuError::LengthOverflow(cols_usize))?;
    let slice = a.as_slice();
    let byte_len = std::mem::size_of_val(slice) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "res-ln-params",
        &LayerNormParams {
            rows,
            cols,
            eps,
            _pad: 0,
        },
    );
    let a_buf = buffer::storage_read_f32(ctx, "res-ln-a", slice);
    let b_buf = buffer::storage_read_f32(ctx, "res-ln-b", b.as_slice());
    let gamma_buf = buffer::storage_read_f32(ctx, "res-ln-gamma", gamma.as_slice());
    let beta_buf = buffer::storage_read_f32(ctx, "res-ln-beta", beta.as_slice());
    let out_buf = buffer::storage_rw_buffer(ctx, "res-ln-out", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "residual-layer-norm",
        wgpu::include_wgsl!("../shaders/residual_layer_norm.wgsl"),
        &[&params_buf, &a_buf, &b_buf, &gamma_buf, &beta_buf, &out_buf],
        [rows, 1, 1],
    );

    let data = buffer::readback_f32(ctx, &out_buf, slice.len())?;
    Ok(Tensor::new(data, a.shape().clone())?)
}

pub fn rms_norm_gpu(
    ctx: &GpuContext,
    x: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<Tensor, GpuError> {
    let (rows_usize, cols_usize) = x.dims_2d()?;
    let w_len = weight.dims_1d()?;
    if w_len != cols_usize {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols_usize,
            actual: w_len,
        }
        .into());
    }

    let rows = u32::try_from(rows_usize).map_err(|_| GpuError::LengthOverflow(rows_usize))?;
    let cols = u32::try_from(cols_usize).map_err(|_| GpuError::LengthOverflow(cols_usize))?;
    let slice = x.as_slice();
    let byte_len = std::mem::size_of_val(slice) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "rms-norm-params",
        &LayerNormParams {
            rows,
            cols,
            eps,
            _pad: 0,
        },
    );
    let x_buf = buffer::storage_read_f32(ctx, "rms-norm-x", slice);
    let w_buf = buffer::storage_read_f32(ctx, "rms-norm-w", weight.as_slice());
    let out_buf = buffer::storage_rw_buffer(ctx, "rms-norm-out", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "rms-norm",
        wgpu::include_wgsl!("../shaders/rms_norm.wgsl"),
        &[&params_buf, &x_buf, &w_buf, &out_buf],
        [rows, 1, 1],
    );

    let data = buffer::readback_f32(ctx, &out_buf, slice.len())?;
    Ok(Tensor::new(data, x.shape().clone())?)
}

pub fn residual_rms_norm_gpu(
    ctx: &GpuContext,
    a: &Tensor,
    b: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<Tensor, GpuError> {
    let (rows_usize, cols_usize) = a.dims_2d()?;
    if b.dims_2d()? != (rows_usize, cols_usize) {
        return Err(CoreError::InvalidConfig(
            "residual_rms_norm inputs must share [rows, cols] shape".to_string(),
        )
        .into());
    }
    let w_len = weight.dims_1d()?;
    if w_len != cols_usize {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols_usize,
            actual: w_len,
        }
        .into());
    }

    let rows = u32::try_from(rows_usize).map_err(|_| GpuError::LengthOverflow(rows_usize))?;
    let cols = u32::try_from(cols_usize).map_err(|_| GpuError::LengthOverflow(cols_usize))?;
    let slice = a.as_slice();
    let byte_len = std::mem::size_of_val(slice) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "res-rms-params",
        &LayerNormParams {
            rows,
            cols,
            eps,
            _pad: 0,
        },
    );
    let a_buf = buffer::storage_read_f32(ctx, "res-rms-a", slice);
    let b_buf = buffer::storage_read_f32(ctx, "res-rms-b", b.as_slice());
    let w_buf = buffer::storage_read_f32(ctx, "res-rms-w", weight.as_slice());
    let out_buf = buffer::storage_rw_buffer(ctx, "res-rms-out", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "residual-rms-norm",
        wgpu::include_wgsl!("../shaders/residual_rms_norm.wgsl"),
        &[&params_buf, &a_buf, &b_buf, &w_buf, &out_buf],
        [rows, 1, 1],
    );

    let data = buffer::readback_f32(ctx, &out_buf, slice.len())?;
    Ok(Tensor::new(data, a.shape().clone())?)
}

pub fn residual_rms_norm_fused_gpu(
    ctx: &GpuContext,
    a: &Tensor,
    b: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor), GpuError> {
    let (rows_usize, cols_usize) = a.dims_2d()?;
    if b.dims_2d()? != (rows_usize, cols_usize) {
        return Err(CoreError::InvalidConfig(
            "residual_rms_norm_fused inputs must share [rows, cols] shape".to_string(),
        )
        .into());
    }
    let w_len = weight.dims_1d()?;
    if w_len != cols_usize {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols_usize,
            actual: w_len,
        }
        .into());
    }

    let rows = u32::try_from(rows_usize).map_err(|_| GpuError::LengthOverflow(rows_usize))?;
    let cols = u32::try_from(cols_usize).map_err(|_| GpuError::LengthOverflow(cols_usize))?;
    let slice = a.as_slice();
    let byte_len = std::mem::size_of_val(slice) as u64;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "res-rms-fused-params",
        &LayerNormParams {
            rows,
            cols,
            eps,
            _pad: 0,
        },
    );
    let a_buf = buffer::storage_read_f32(ctx, "res-rms-fused-a", slice);
    let b_buf = buffer::storage_read_f32(ctx, "res-rms-fused-b", b.as_slice());
    let w_buf = buffer::storage_read_f32(ctx, "res-rms-fused-w", weight.as_slice());
    let sum_buf = buffer::storage_rw_buffer(ctx, "res-rms-fused-sum", byte_len);
    let norm_buf = buffer::storage_rw_buffer(ctx, "res-rms-fused-norm", byte_len);

    dispatch::dispatch_compute(
        ctx,
        "residual-rms-norm-fused",
        wgpu::include_wgsl!("../shaders/residual_rms_norm_fused.wgsl"),
        &[&params_buf, &a_buf, &b_buf, &w_buf, &sum_buf, &norm_buf],
        [rows, 1, 1],
    );

    let sum_data = buffer::readback_f32(ctx, &sum_buf, slice.len())?;
    let norm_data = buffer::readback_f32(ctx, &norm_buf, slice.len())?;
    Ok((
        Tensor::new(sum_data, a.shape().clone())?,
        Tensor::new(norm_data, a.shape().clone())?,
    ))
}

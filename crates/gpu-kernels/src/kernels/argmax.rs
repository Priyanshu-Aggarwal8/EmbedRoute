use bytemuck::{Pod, Zeroable};
use embedroute_core::CoreError;

use crate::{GpuContext, GpuError, buffer, dispatch};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ArgmaxParams {
    pub rows: u32,
    pub cols: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

pub fn argmax_vocab_gpu(
    ctx: &GpuContext,
    logits: &[f32],
    rows_usize: usize,
    cols_usize: usize,
) -> Result<Vec<u32>, GpuError> {
    if rows_usize == 0 || cols_usize == 0 || logits.len() != rows_usize * cols_usize {
        return Err(CoreError::InvalidConfig(
            "argmax_vocab_gpu expects non-empty [rows, cols] logits".to_string(),
        )
        .into());
    }
    let rows = u32::try_from(rows_usize).map_err(|_| GpuError::LengthOverflow(rows_usize))?;
    let cols = u32::try_from(cols_usize).map_err(|_| GpuError::LengthOverflow(cols_usize))?;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "argmax-params",
        &ArgmaxParams {
            rows,
            cols,
            _pad0: 0,
            _pad1: 0,
        },
    );
    let logits_buf = buffer::storage_read_f32(ctx, "argmax-logits", logits);
    let out_buf = buffer::storage_rw_buffer(ctx, "argmax-out", (rows_usize * 4) as u64);

    dispatch::dispatch_compute(
        ctx,
        "argmax-vocab",
        wgpu::include_wgsl!("../shaders/argmax_vocab.wgsl"),
        &[&params_buf, &logits_buf, &out_buf],
        [rows, 1, 1],
    );

    buffer::readback_u32(ctx, &out_buf, rows_usize)
}

use bytemuck::{Pod, Zeroable};
use embedroute_core::CoreError;

use crate::{GpuContext, GpuError, buffer, dispatch};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct MaxSimParams {
    pub q_len: u32,
    pub num_docs: u32,
    pub max_doc_len: u32,
    pub dim: u32,
}

pub fn maxsim_gpu(
    ctx: &GpuContext,
    q: &[f32],
    q_len_usize: usize,
    docs: &[f32],
    doc_lens_usize: &[usize],
    max_doc_len_usize: usize,
    dim_usize: usize,
) -> Result<Vec<f32>, GpuError> {
    let num_docs_usize = doc_lens_usize.len();
    if q_len_usize == 0
        || max_doc_len_usize == 0
        || dim_usize == 0
        || q.len() != q_len_usize * dim_usize
        || docs.len() != num_docs_usize * max_doc_len_usize * dim_usize
    {
        return Err(CoreError::InvalidConfig("invalid maxsim_gpu inputs".to_string()).into());
    }
    if num_docs_usize == 0 {
        return Ok(Vec::new());
    }
    let doc_lens: Vec<u32> = doc_lens_usize
        .iter()
        .map(|&l| u32::try_from(l).map_err(|_| GpuError::LengthOverflow(l)))
        .collect::<Result<Vec<_>, _>>()?;

    let q_len = u32::try_from(q_len_usize).map_err(|_| GpuError::LengthOverflow(q_len_usize))?;
    let num_docs =
        u32::try_from(num_docs_usize).map_err(|_| GpuError::LengthOverflow(num_docs_usize))?;
    let max_doc_len = u32::try_from(max_doc_len_usize)
        .map_err(|_| GpuError::LengthOverflow(max_doc_len_usize))?;
    let dim = u32::try_from(dim_usize).map_err(|_| GpuError::LengthOverflow(dim_usize))?;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "maxsim-params",
        &MaxSimParams {
            q_len,
            num_docs,
            max_doc_len,
            dim,
        },
    );
    let q_buf = buffer::storage_read_f32(ctx, "maxsim-q", q);
    let docs_buf = buffer::storage_read_f32(ctx, "maxsim-docs", docs);
    let lens_buf = buffer::storage_read_u32(ctx, "maxsim-lens", &doc_lens);
    let out_buf = buffer::storage_rw_buffer(ctx, "maxsim-out", (num_docs_usize * 4) as u64);

    dispatch::dispatch_compute(
        ctx,
        "maxsim",
        wgpu::include_wgsl!("../shaders/maxsim.wgsl"),
        &[&params_buf, &q_buf, &docs_buf, &lens_buf, &out_buf],
        [num_docs, 1, 1],
    );

    buffer::readback_f32(ctx, &out_buf, num_docs_usize)
}

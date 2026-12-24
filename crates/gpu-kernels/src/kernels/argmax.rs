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

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct RowSampleConfig {
    pub seed: u32,
    pub step: u32,
    pub inv_temp: f32,
    pub enabled: u32,
}

pub fn sample_gumbel_gpu(
    ctx: &GpuContext,
    logits: &[f32],
    rows_usize: usize,
    cols_usize: usize,
    configs: &[RowSampleConfig],
) -> Result<Vec<u32>, GpuError> {
    if rows_usize == 0
        || cols_usize == 0
        || logits.len() != rows_usize * cols_usize
        || configs.len() != rows_usize
    {
        return Err(CoreError::InvalidConfig(
            "sample_gumbel_gpu expects non-empty [rows, cols] logits and matching configs"
                .to_string(),
        )
        .into());
    }
    let rows = u32::try_from(rows_usize).map_err(|_| GpuError::LengthOverflow(rows_usize))?;
    let cols = u32::try_from(cols_usize).map_err(|_| GpuError::LengthOverflow(cols_usize))?;

    let params_buf = buffer::uniform_buffer(
        ctx,
        "sample-gumbel-params",
        &ArgmaxParams {
            rows,
            cols,
            _pad0: 0,
            _pad1: 0,
        },
    );
    let logits_buf = buffer::storage_read_f32(ctx, "sample-gumbel-logits", logits);
    let cfg_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sample-gumbel-configs"),
        size: std::mem::size_of_val(configs) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue
        .write_buffer(&cfg_buf, 0, bytemuck::cast_slice(configs));
    let out_buf = buffer::storage_rw_buffer(ctx, "sample-gumbel-out", (rows_usize * 4) as u64);

    dispatch::dispatch_compute(
        ctx,
        "sample-gumbel",
        wgpu::include_wgsl!("../shaders/sample_gumbel.wgsl"),
        &[&params_buf, &logits_buf, &cfg_buf, &out_buf],
        [rows, 1, 1],
    );

    buffer::readback_u32(ctx, &out_buf, rows_usize)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct SampleMaskedParams {
    pub rows: u32,
    pub cols: u32,
    pub bitset_words: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct RowMaskedConfig {
    pub seed: u32,
    pub step: u32,
    pub inv_temp: f32,
    pub rep_penalty: f32,
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

pub struct SampleMaskedRequest<'a> {
    pub logits: &'a [f32],
    pub rows: usize,
    pub cols: usize,
    pub allow_bits: Option<&'a [u32]>,
    pub seen_bits: Option<&'a [u32]>,
    pub inv_temp: Option<f32>,
    pub rep_penalty: f32,
    pub seed: u32,
    pub step: u32,
}

pub fn sample_masked_gpu(
    ctx: &GpuContext,
    req: &SampleMaskedRequest<'_>,
) -> Result<Vec<u32>, GpuError> {
    let rows_usize = req.rows;
    let cols_usize = req.cols;
    let bitset_words = cols_usize.div_ceil(32);
    let expected_bits = rows_usize * bitset_words;
    if rows_usize == 0
        || cols_usize == 0
        || req.logits.len() != rows_usize * cols_usize
        || req.allow_bits.is_some_and(|b| b.len() != expected_bits)
        || req.seen_bits.is_some_and(|b| b.len() != expected_bits)
    {
        return Err(CoreError::InvalidConfig(
            "sample_masked_gpu expects matching [rows, cols] logits and bitset lengths".to_string(),
        )
        .into());
    }
    let rows = u32::try_from(rows_usize).map_err(|_| GpuError::LengthOverflow(rows_usize))?;
    let cols = u32::try_from(cols_usize).map_err(|_| GpuError::LengthOverflow(cols_usize))?;
    let words = u32::try_from(bitset_words).map_err(|_| GpuError::LengthOverflow(bitset_words))?;
    let mut flags = 8_u32;
    if req.allow_bits.is_some() {
        flags |= 1;
    }
    if req.seen_bits.is_some() && req.rep_penalty > 1.0 {
        flags |= 2;
    }
    let eff_inv_temp = match req.inv_temp {
        Some(t) => {
            flags |= 4;
            t
        }
        None => 1.0,
    };

    let empty_bits = vec![0_u32; expected_bits];
    let params_buf = buffer::uniform_buffer(
        ctx,
        "sample-masked-params",
        &SampleMaskedParams {
            rows,
            cols,
            bitset_words: words,
            _pad0: 0,
        },
    );
    let row_cfgs = vec![
        RowMaskedConfig {
            seed: req.seed,
            step: req.step,
            inv_temp: eff_inv_temp,
            rep_penalty: req.rep_penalty,
            flags,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        rows_usize
    ];
    let logits_buf = buffer::storage_read_f32(ctx, "sample-masked-logits", req.logits);
    let allow_buf = buffer::storage_read_u32(
        ctx,
        "sample-masked-allow",
        req.allow_bits.unwrap_or(&empty_bits),
    );
    let seen_buf = buffer::storage_read_u32(
        ctx,
        "sample-masked-seen",
        req.seen_bits.unwrap_or(&empty_bits),
    );
    let cfg_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sample-masked-cfg"),
        size: std::mem::size_of_val(row_cfgs.as_slice()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue
        .write_buffer(&cfg_buf, 0, bytemuck::cast_slice(&row_cfgs));
    let out_buf = buffer::storage_rw_buffer(ctx, "sample-masked-out", (rows_usize * 4) as u64);

    dispatch::dispatch_compute(
        ctx,
        "sample-masked",
        wgpu::include_wgsl!("../shaders/sample_masked.wgsl"),
        &[
            &params_buf,
            &logits_buf,
            &allow_buf,
            &seen_buf,
            &cfg_buf,
            &out_buf,
        ],
        [rows, 1, 1],
    );

    buffer::readback_u32(ctx, &out_buf, rows_usize)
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

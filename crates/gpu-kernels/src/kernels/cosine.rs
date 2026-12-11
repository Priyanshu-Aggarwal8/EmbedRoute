use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use embedroute_core::CoreError;

use crate::{GpuContext, GpuError, buffer, dispatch::CompiledKernel};

const WG_64: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CosineParams {
    num_queries: u32,
    num_utterances: u32,
    dim: u32,
    _pad: u32,
}

struct CosineScratch {
    capacity_queries: usize,
    queries_buf: wgpu::Buffer,
    scores_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

impl CosineScratch {
    fn new(
        ctx: &GpuContext,
        kernel: &CompiledKernel,
        utterances_buf: &wgpu::Buffer,
        num_utterances: usize,
        dim: usize,
        capacity_queries: usize,
    ) -> Self {
        let q_bytes = (capacity_queries * dim * std::mem::size_of::<f32>()) as u64;
        let s_bytes = (capacity_queries * num_utterances * std::mem::size_of::<f32>()) as u64;
        let queries_buf = buffer::storage_dst_buffer(ctx, "cosine-queries", q_bytes);
        let scores_buf = buffer::storage_rw_buffer(ctx, "cosine-scores", s_bytes);
        let staging_buf = buffer::staging_read_buffer(ctx, "cosine-staging", s_bytes);
        let params_buf = buffer::uniform_buffer(
            ctx,
            "cosine-params",
            &CosineParams {
                num_queries: 0,
                num_utterances: 0,
                dim: 0,
                _pad: 0,
            },
        );
        let bg = kernel.bind(
            ctx,
            "cosine-bg",
            &[&params_buf, &queries_buf, utterances_buf, &scores_buf],
        );
        Self {
            capacity_queries,
            queries_buf,
            scores_buf,
            staging_buf,
            params_buf,
            bg,
        }
    }
}

pub struct GpuCosineScorer {
    ctx: Arc<GpuContext>,
    kernel: CompiledKernel,
    utterances_buf: wgpu::Buffer,
    num_utterances: usize,
    dim: usize,
    scratch: Mutex<Option<CosineScratch>>,
}

impl GpuCosineScorer {
    pub fn new(
        ctx: Arc<GpuContext>,
        utterances: &[f32],
        num_utterances: usize,
        dim: usize,
    ) -> Result<Self, GpuError> {
        if num_utterances == 0 || dim == 0 {
            return Err(CoreError::EmptyShape.into());
        }
        if utterances.len() != num_utterances * dim {
            return Err(CoreError::LengthMismatch {
                left: utterances.len(),
                right: num_utterances * dim,
            }
            .into());
        }
        let kernel = CompiledKernel::new(
            &ctx,
            "cosine-scores",
            wgpu::include_wgsl!("../shaders/cosine_scores.wgsl"),
        );
        let utterances_buf = buffer::storage_read_f32(&ctx, "cosine-utterances", utterances);
        Ok(Self {
            ctx,
            kernel,
            utterances_buf,
            num_utterances,
            dim,
            scratch: Mutex::new(None),
        })
    }

    pub fn score_queries(&self, queries: &[f32], num_queries: usize) -> Result<Vec<f32>, GpuError> {
        if num_queries == 0 {
            return Ok(Vec::new());
        }
        if queries.len() != num_queries * self.dim {
            return Err(CoreError::LengthMismatch {
                left: queries.len(),
                right: num_queries * self.dim,
            }
            .into());
        }

        let q_u32 =
            u32::try_from(num_queries).map_err(|_| GpuError::LengthOverflow(num_queries))?;
        let u_u32 = u32::try_from(self.num_utterances)
            .map_err(|_| GpuError::LengthOverflow(self.num_utterances))?;
        let d_u32 = u32::try_from(self.dim).map_err(|_| GpuError::LengthOverflow(self.dim))?;
        let copy_bytes = (num_queries * self.num_utterances * std::mem::size_of::<f32>()) as u64;

        let mut guard = self.scratch.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let needs_alloc = guard
            .as_ref()
            .is_none_or(|c| c.capacity_queries < num_queries);
        if needs_alloc {
            let cap = guard
                .as_ref()
                .map_or(0, |c| c.capacity_queries)
                .max(num_queries.next_power_of_two());
            *guard = Some(CosineScratch::new(
                &self.ctx,
                &self.kernel,
                &self.utterances_buf,
                self.num_utterances,
                self.dim,
                cap,
            ));
        }
        let cache = guard.as_ref().expect("cosine scratch initialized");

        self.ctx
            .queue
            .write_buffer(&cache.queries_buf, 0, bytemuck::cast_slice(queries));
        self.ctx.queue.write_buffer(
            &cache.params_buf,
            0,
            bytemuck::bytes_of(&CosineParams {
                num_queries: q_u32,
                num_utterances: u_u32,
                dim: d_u32,
                _pad: 0,
            }),
        );

        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cosine-scores"),
            });
        self.kernel.encode_bound(
            &mut encoder,
            "cosine-scores",
            &cache.bg,
            [u_u32.div_ceil(WG_64), q_u32, 1],
        );
        encoder.copy_buffer_to_buffer(&cache.scores_buf, 0, &cache.staging_buf, 0, copy_bytes);
        self.ctx.queue.submit(Some(encoder.finish()));

        buffer::map_readback_f32_range(&self.ctx, &cache.staging_buf, copy_bytes)
    }
}

pub fn cosine_scores_gpu(
    ctx: Arc<GpuContext>,
    queries: &[f32],
    num_queries: usize,
    utterances: &[f32],
    num_utterances: usize,
    dim: usize,
) -> Result<Vec<f32>, GpuError> {
    let scorer = GpuCosineScorer::new(ctx, utterances, num_utterances, dim)?;
    scorer.score_queries(queries, num_queries)
}

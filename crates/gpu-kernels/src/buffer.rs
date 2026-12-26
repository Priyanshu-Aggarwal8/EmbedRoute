use std::sync::{OnceLock, mpsc};
use std::time::Duration;

use bytemuck::Pod;
use wgpu::util::DeviceExt;

use crate::{GpuContext, GpuError};

pub fn storage_read_f32(ctx: &GpuContext, label: &str, data: &[f32]) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
}

pub fn storage_read_u32(ctx: &GpuContext, label: &str, data: &[u32]) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
}

pub fn storage_dst_buffer(ctx: &GpuContext, label: &str, byte_len: u64) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn storage_rw_buffer(ctx: &GpuContext, label: &str, byte_len: u64) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

pub fn storage_rw_buffer_init(ctx: &GpuContext, label: &str, data: &[f32]) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
}

pub fn storage_rw_buffer_init_u32(ctx: &GpuContext, label: &str, data: &[u32]) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
}

pub fn uniform_buffer<T: Pod>(ctx: &GpuContext, label: &str, value: &T) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::bytes_of(value),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
}

pub fn staging_read_buffer(ctx: &GpuContext, label: &str, byte_len: u64) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

const DEFAULT_READBACK_TIMEOUT_MS: u64 = 30_000;

fn readback_timeout() -> Option<Duration> {
    static TIMEOUT: OnceLock<Option<Duration>> = OnceLock::new();
    *TIMEOUT.get_or_init(
        || match std::env::var("EMBEDROUTE_GPU_READBACK_TIMEOUT_MS") {
            Ok(raw) => match raw.trim().parse::<u64>() {
                Ok(0) => None,
                Ok(ms) => Some(Duration::from_millis(ms)),
                Err(_) => Some(Duration::from_millis(DEFAULT_READBACK_TIMEOUT_MS)),
            },
            Err(_) => Some(Duration::from_millis(DEFAULT_READBACK_TIMEOUT_MS)),
        },
    )
}

pub fn map_readback_pod_range<T: Pod>(
    ctx: &GpuContext,
    staging: &wgpu::Buffer,
    byte_len: u64,
) -> Result<Vec<T>, GpuError> {
    if !ctx.is_healthy() {
        return Err(GpuError::DeviceLost);
    }
    let slice = staging.slice(..byte_len);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });

    let timeout = readback_timeout();
    let poll_res = ctx.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout,
    });
    match poll_res {
        Ok(_) => {}
        Err(wgpu::PollError::Timeout) => {
            ctx.mark_unhealthy();
            return Err(GpuError::ReadbackTimeout(timeout.unwrap_or_else(|| {
                Duration::from_millis(DEFAULT_READBACK_TIMEOUT_MS)
            })));
        }
        Err(err) => {
            ctx.mark_unhealthy();
            return Err(GpuError::Poll(err));
        }
    }

    let map_res = match timeout {
        Some(dur) => match rx.recv_timeout(dur) {
            Ok(res) => res,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                ctx.mark_unhealthy();
                return Err(GpuError::ReadbackTimeout(dur));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                ctx.mark_unhealthy();
                return Err(GpuError::MappingChannelClosed);
            }
        },
        None => rx.recv().map_err(|_| {
            ctx.mark_unhealthy();
            GpuError::MappingChannelClosed
        })?,
    };
    map_res?;

    let mapped = slice.get_mapped_range()?;
    let result = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    staging.unmap();
    Ok(result)
}

pub fn map_readback_f32_range(
    ctx: &GpuContext,
    staging: &wgpu::Buffer,
    byte_len: u64,
) -> Result<Vec<f32>, GpuError> {
    map_readback_pod_range(ctx, staging, byte_len)
}

pub fn map_readback_u32_range(
    ctx: &GpuContext,
    staging: &wgpu::Buffer,
    byte_len: u64,
) -> Result<Vec<u32>, GpuError> {
    map_readback_pod_range(ctx, staging, byte_len)
}

pub fn map_readback_f32(ctx: &GpuContext, staging: &wgpu::Buffer) -> Result<Vec<f32>, GpuError> {
    map_readback_f32_range(ctx, staging, staging.size())
}

pub fn readback_pod<T: Pod>(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    len: usize,
) -> Result<Vec<T>, GpuError> {
    let byte_len = (len * std::mem::size_of::<T>()) as u64;
    let staging = staging_read_buffer(ctx, "staging-readback", byte_len);

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback-copy"),
        });
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
    ctx.queue.submit(Some(encoder.finish()));

    map_readback_pod_range(ctx, &staging, byte_len)
}

pub fn readback_f32(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    len: usize,
) -> Result<Vec<f32>, GpuError> {
    readback_pod(ctx, src, len)
}

pub fn readback_u32(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    len: usize,
) -> Result<Vec<u32>, GpuError> {
    readback_pod(ctx, src, len)
}

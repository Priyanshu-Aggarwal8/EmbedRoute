use embedroute_core::CoreError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no compatible wgpu adapter found")]
    NoAdapter(#[from] wgpu::RequestAdapterError),
    #[error("failed to request wgpu device: {0}")]
    DeviceRequest(#[from] wgpu::RequestDeviceError),
    #[error("device poll failed: {0}")]
    Poll(#[from] wgpu::PollError),
    #[error("buffer map failed: {0}")]
    BufferMap(#[from] wgpu::BufferAsyncError),
    #[error("buffer range mapping failed: {0}")]
    MapRange(#[from] wgpu::MapRangeError),
    #[error("buffer mapping callback dropped before completing")]
    MappingChannelClosed,
    #[error("gpu device lost or unhealthy")]
    DeviceLost,
    #[error("gpu allocation or validation failed: {0}")]
    Allocation(String),
    #[error("gpu readback timed out after {0:?}")]
    ReadbackTimeout(std::time::Duration),
    #[error("buffer length {0} exceeds u32 GPU dispatch bounds")]
    LengthOverflow(usize),
    #[error("scratch lock poisoned")]
    ScratchPoisoned,
    #[error("core tensor error: {0}")]
    Core(#[from] CoreError),
}

use embedroute_core::CoreError;

use crate::GpuError;

#[derive(Debug, Clone)]
pub struct AdapterInfoSummary {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub supports_shader_f16: bool,
    pub selector: String,
}

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    pub supports_shader_f16: bool,
}

impl GpuContext {
    pub fn enumerate_adapters_sync() -> Vec<AdapterInfoSummary> {
        pollster::block_on(async {
            let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
            let instance = wgpu::Instance::new(desc);
            let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
            adapters
                .into_iter()
                .enumerate()
                .map(|(index, adapter)| {
                    let info = adapter.get_info();
                    let supports_shader_f16 =
                        adapter.features().contains(wgpu::Features::SHADER_F16);
                    let selector = format!("{} {:?}", info.name, info.backend).to_ascii_lowercase();
                    AdapterInfoSummary {
                        index,
                        name: info.name,
                        backend: format!("{:?}", info.backend),
                        device_type: format!("{:?}", info.device_type),
                        vendor: info.vendor,
                        device: info.device,
                        driver: info.driver_info,
                        supports_shader_f16,
                        selector,
                    }
                })
                .collect()
        })
    }

    pub fn new() -> Result<Self, GpuError> {
        let selector = std::env::var("EMBEDROUTE_ADAPTER").ok();
        Self::from_adapter_selector(selector.as_deref())
    }

    pub fn from_adapter_selector(selector: Option<&str>) -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async_with_selector(selector))
    }

    pub async fn new_async() -> Result<Self, GpuError> {
        let selector = std::env::var("EMBEDROUTE_ADAPTER").ok();
        Self::new_async_with_selector(selector.as_deref()).await
    }

    pub async fn new_async_with_selector(selector: Option<&str>) -> Result<Self, GpuError> {
        let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        let instance = wgpu::Instance::new(desc);

        let trimmed = selector.map(str::trim).filter(|s| !s.is_empty());
        let adapter = if let Some(sel) = trimmed {
            let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
            let names: Vec<String> = adapters
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let info = a.get_info();
                    format!("[{i}] {} ({:?})", info.name, info.backend)
                })
                .collect();

            if let Ok(idx) = sel.parse::<usize>() {
                adapters.into_iter().nth(idx).ok_or_else(|| {
                    CoreError::InvalidConfig(format!(
                        "EMBEDROUTE_ADAPTER index {idx} not found; available: {}",
                        names.join(", ")
                    ))
                })?
            } else {
                let needle = sel.to_ascii_lowercase();
                adapters
                    .into_iter()
                    .find(|a| {
                        let info = a.get_info();
                        let label =
                            format!("{} {:?}", info.name, info.backend).to_ascii_lowercase();
                        label.contains(&needle)
                    })
                    .ok_or_else(|| {
                        CoreError::InvalidConfig(format!(
                            "EMBEDROUTE_ADAPTER '{sel}' matched no GPU; available: {}",
                            names.join(", ")
                        ))
                    })?
            }
        } else {
            match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
            {
                Ok(adapter) => adapter,
                Err(_) => {
                    instance
                        .request_adapter(&wgpu::RequestAdapterOptions {
                            power_preference: wgpu::PowerPreference::LowPower,
                            compatible_surface: None,
                            force_fallback_adapter: true,
                            apply_limit_buckets: false,
                        })
                        .await?
                }
            }
        };

        let adapter_info = adapter.get_info();
        let supports_shader_f16 = adapter.features().contains(wgpu::Features::SHADER_F16);
        let required_features = if supports_shader_f16 {
            wgpu::Features::SHADER_F16
        } else {
            wgpu::Features::empty()
        };
        let adapter_limits = adapter.limits();
        let mut required_limits = wgpu::Limits::default();
        if adapter_limits.max_buffer_size > required_limits.max_buffer_size {
            required_limits.max_buffer_size = adapter_limits.max_buffer_size;
        }
        if adapter_limits.max_storage_buffer_binding_size
            > required_limits.max_storage_buffer_binding_size
        {
            required_limits.max_storage_buffer_binding_size =
                adapter_limits.max_storage_buffer_binding_size;
        }

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("embedroute-device"),
                required_features,
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await?;

        tracing::info!(
            adapter = %adapter_info.name,
            backend = ?adapter_info.backend,
            device_type = ?adapter_info.device_type,
            supports_shader_f16,
            "initialized wgpu compute context"
        );

        Ok(Self {
            device,
            queue,
            adapter_info,
            supports_shader_f16,
        })
    }
}

use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use embedroute_core::CoreError;

use crate::GpuError;

const PIPELINE_CACHE_MAGIC: [u8; 8] = *b"WGPUPLCH";
const PIPELINE_CACHE_HEADER_VERSION: u32 = 1;
const PIPELINE_CACHE_HEADER_LEN: usize = 64;
const PIPELINE_CACHE_HASH_SPACE: u64 = 0xFEDCBA9_876543210;
const MAX_PIPELINE_CACHE_BYTES: u64 = 64 * 1024 * 1024;
static PIPELINE_CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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
    pub pipeline_cache: Option<wgpu::PipelineCache>,
    pub pipeline_cache_path: Option<PathBuf>,
    pub pipeline_cache_status: &'static str,
    healthy: Arc<AtomicBool>,
    gpu_errors_total: Arc<AtomicU64>,
}

#[derive(Debug, PartialEq, Eq)]
enum PipelineCacheLoad {
    Disabled,
    Unsupported,
    Ready {
        path: PathBuf,
        data: Option<Vec<u8>>,
        status: &'static str,
    },
}

fn vulkan_adapter_key(adapter_info: &wgpu::AdapterInfo) -> Option<[u8; 15]> {
    match adapter_info.backend {
        wgpu::Backend::Vulkan => {
            let v = adapter_info.vendor.to_be_bytes();
            let d = adapter_info.device.to_be_bytes();
            Some([
                255, 255, 255, v[0], v[1], v[2], v[3], d[0], d[1], d[2], d[3], 255, 255, 255, 255,
            ])
        }
        _ => None,
    }
}

fn pipeline_cache_path(cache_dir: &Path, adapter_info: &wgpu::AdapterInfo) -> Option<PathBuf> {
    let key = wgpu::util::pipeline_cache_key(adapter_info)?;
    Some(cache_dir.join(key))
}

fn validate_pipeline_cache_bytes(
    bytes: &[u8],
    adapter_info: &wgpu::AdapterInfo,
) -> Result<(), &'static str> {
    let expected_key = vulkan_adapter_key(adapter_info).ok_or("unsupported backend")?;
    if bytes.len() < PIPELINE_CACHE_HEADER_LEN {
        return Err("truncated header");
    }
    if bytes[0..8] != PIPELINE_CACHE_MAGIC {
        return Err("bad magic");
    }
    let header_version = u32::from_be_bytes(bytes[8..12].try_into().unwrap());
    if header_version != PIPELINE_CACHE_HEADER_VERSION {
        return Err("header version mismatch");
    }
    let cache_abi = u32::from_be_bytes(bytes[12..16].try_into().unwrap());
    if cache_abi != std::mem::size_of::<*const ()>() as u32 {
        return Err("abi mismatch");
    }
    if bytes[16] != adapter_info.backend as u8 {
        return Err("backend mismatch");
    }
    if bytes[17..32] != expected_key {
        return Err("adapter key mismatch");
    }
    let data_size = u64::from_be_bytes(bytes[48..56].try_into().unwrap());
    let expected_size = (bytes.len() - PIPELINE_CACHE_HEADER_LEN) as u64;
    if data_size != expected_size {
        return Err("data length mismatch");
    }
    let hash_space = u64::from_be_bytes(bytes[56..64].try_into().unwrap());
    if hash_space != PIPELINE_CACHE_HASH_SPACE {
        return Err("hash space mismatch");
    }
    Ok(())
}

fn default_pipeline_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir).join("embedroute").join("pipelines"));
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return Some(
            PathBuf::from(local_app_data)
                .join("EmbedRoute")
                .join("pipelines"),
        );
    }
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|home| {
            PathBuf::from(home)
                .join(".cache")
                .join("embedroute")
                .join("pipelines")
        })
}

fn resolve_pipeline_cache_dir() -> Option<PathBuf> {
    match std::env::var_os("EMBEDROUTE_PIPELINE_CACHE_DIR") {
        Some(raw) => {
            let text = raw.to_string_lossy();
            let trimmed = text.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("none")
                || trimmed.eq_ignore_ascii_case("disabled")
                || trimmed == "0"
            {
                None
            } else {
                Some(PathBuf::from(raw))
            }
        }
        None => default_pipeline_cache_dir(),
    }
}

fn load_pipeline_cache_file(
    cache_dir: Option<&Path>,
    adapter_info: &wgpu::AdapterInfo,
    supports_pipeline_cache: bool,
) -> PipelineCacheLoad {
    let Some(dir) = cache_dir else {
        return PipelineCacheLoad::Disabled;
    };
    if !supports_pipeline_cache {
        return PipelineCacheLoad::Unsupported;
    }
    let Some(path) = pipeline_cache_path(dir, adapter_info) else {
        return PipelineCacheLoad::Unsupported;
    };
    match std::fs::metadata(&path).map(|m| m.len()) {
        Ok(len) if len > MAX_PIPELINE_CACHE_BYTES => {
            tracing::warn!(
                path = %path.display(),
                size = len,
                max_bytes = MAX_PIPELINE_CACHE_BYTES,
                "pipeline cache file exceeds size limit; falling back to empty cache"
            );
            return PipelineCacheLoad::Ready {
                path,
                data: None,
                status: "corrupt_fallback",
            };
        }
        Ok(_) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return PipelineCacheLoad::Ready {
                path,
                data: None,
                status: "miss",
            };
        }
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed to stat pipeline cache file; falling back to empty cache"
            );
            return PipelineCacheLoad::Ready {
                path,
                data: None,
                status: "corrupt_fallback",
            };
        }
    }
    match std::fs::read(&path) {
        Ok(bytes) => match validate_pipeline_cache_bytes(&bytes, adapter_info) {
            Ok(()) => PipelineCacheLoad::Ready {
                path,
                data: Some(bytes),
                status: "hit",
            },
            Err(reason) => {
                tracing::warn!(
                    path = %path.display(),
                    reason,
                    "invalid pipeline cache file; falling back to empty cache"
                );
                PipelineCacheLoad::Ready {
                    path,
                    data: None,
                    status: "corrupt_fallback",
                }
            }
        },
        Err(err) if err.kind() == ErrorKind::NotFound => PipelineCacheLoad::Ready {
            path,
            data: None,
            status: "miss",
        },
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed to read pipeline cache file; falling back to empty cache"
            );
            PipelineCacheLoad::Ready {
                path,
                data: None,
                status: "corrupt_fallback",
            }
        }
    }
}

fn write_bytes_atomically(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pipeline_cache");
    let seq = PIPELINE_CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp_path = path.with_file_name(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));

    let write_res = (|| -> Result<(), std::io::Error> {
        let mut file = std::fs::File::create(&temp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    write_res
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
        let adapter_features = adapter.features();
        let supports_shader_f16 = adapter_features.contains(wgpu::Features::SHADER_F16);
        let supports_pipeline_cache = adapter_features.contains(wgpu::Features::PIPELINE_CACHE);
        let mut required_features = wgpu::Features::empty();
        if supports_shader_f16 {
            required_features |= wgpu::Features::SHADER_F16;
        }
        if supports_pipeline_cache {
            required_features |= wgpu::Features::PIPELINE_CACHE;
        }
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

        let healthy = Arc::new(AtomicBool::new(true));
        let gpu_errors_total = Arc::new(AtomicU64::new(0));
        {
            let err_counter = gpu_errors_total.clone();
            let err_adapter = adapter_info.name.clone();
            let err_backend = adapter_info.backend;
            device.on_uncaptured_error(Arc::new(move |err| {
                let count = err_counter.fetch_add(1, Ordering::Relaxed) + 1;
                tracing::error!(
                    adapter = %err_adapter,
                    backend = ?err_backend,
                    gpu_errors_total = count,
                    error = %err,
                    "wgpu uncaptured GPU error"
                );
            }));
        }
        {
            let healthy_flag = healthy.clone();
            let err_counter = gpu_errors_total.clone();
            let lost_adapter = adapter_info.name.clone();
            let lost_backend = adapter_info.backend;
            device.set_device_lost_callback(move |reason, message| {
                if !matches!(reason, wgpu::DeviceLostReason::Destroyed) {
                    healthy_flag.store(false, Ordering::Release);
                    let count = err_counter.fetch_add(1, Ordering::Relaxed) + 1;
                    tracing::error!(
                        adapter = %lost_adapter,
                        backend = ?lost_backend,
                        reason = ?reason,
                        gpu_errors_total = count,
                        message = %message,
                        "wgpu device lost; marking GPU context unhealthy"
                    );
                }
            });
        }

        // EMBEDROUTE_PIPELINE_CACHE_DIR defaults to a per-user cache directory when unset.
        // Set it to empty, "off", "none", "disabled", or "0" to disable caching explicitly.
        let cache_dir = resolve_pipeline_cache_dir();
        let (pipeline_cache, pipeline_cache_path, pipeline_cache_status) =
            match load_pipeline_cache_file(
                cache_dir.as_deref(),
                &adapter_info,
                supports_pipeline_cache,
            ) {
                PipelineCacheLoad::Disabled => (None, None, "disabled"),
                PipelineCacheLoad::Unsupported => (None, None, "unsupported"),
                PipelineCacheLoad::Ready { path, data, status } => {
                    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    // SAFETY: `data` (when `Some`) comes from the adapter-keyed cache file and
                    // passed `validate_pipeline_cache_bytes` (magic, version, ABI, backend,
                    // vendor/device key, length, hash_space), and `fallback: true` discards
                    // outdated or incompatible driver payloads without aborting startup.
                    let cache = unsafe {
                        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                            label: Some("embedroute-pipeline-cache"),
                            data: data.as_deref(),
                            fallback: true,
                        })
                    };
                    if let Some(err) = scope.pop().await {
                        tracing::warn!(
                            path = %path.display(),
                            error = %err,
                            "pipeline cache creation failed validation; continuing without cache"
                        );
                        (None, None, "corrupt_fallback")
                    } else {
                        (Some(cache), Some(path), status)
                    }
                }
            };

        tracing::info!(
            adapter = %adapter_info.name,
            backend = ?adapter_info.backend,
            device_type = ?adapter_info.device_type,
            supports_shader_f16,
            supports_pipeline_cache,
            pipeline_cache_status,
            "initialized wgpu compute context"
        );

        Ok(Self {
            device,
            queue,
            adapter_info,
            supports_shader_f16,
            pipeline_cache,
            pipeline_cache_path,
            pipeline_cache_status,
            healthy,
            gpu_errors_total,
        })
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    pub fn gpu_errors_total(&self) -> u64 {
        self.gpu_errors_total.load(Ordering::Relaxed)
    }

    pub fn mark_unhealthy(&self) {
        self.healthy.store(false, Ordering::Release);
        self.gpu_errors_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn flush_pipeline_cache(&self) -> Result<(), GpuError> {
        let (Some(cache), Some(path)) = (&self.pipeline_cache, &self.pipeline_cache_path) else {
            return Ok(());
        };
        let Some(bytes) = cache.get_data() else {
            return Ok(());
        };
        write_bytes_atomically(path, &bytes).map_err(CoreError::Io)?;
        tracing::info!(
            path = %path.display(),
            bytes = bytes.len(),
            status = self.pipeline_cache_status,
            "persisted wgpu pipeline cache"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter_info(backend: wgpu::Backend, vendor: u32, device: u32) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: "test-adapter".to_string(),
            vendor,
            device,
            device_type: wgpu::DeviceType::DiscreteGpu,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend,
            subgroup_min_size: 32,
            subgroup_max_size: 32,
            transient_saves_memory: Some(false),
            limit_bucket: None,
        }
    }

    fn make_valid_header_blob(info: &wgpu::AdapterInfo, payload: &[u8]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(PIPELINE_CACHE_HEADER_LEN + payload.len());
        buf.extend_from_slice(&PIPELINE_CACHE_MAGIC);
        buf.extend_from_slice(&PIPELINE_CACHE_HEADER_VERSION.to_be_bytes());
        buf.extend_from_slice(&(std::mem::size_of::<*const ()>() as u32).to_be_bytes());
        buf.push(info.backend as u8);
        buf.extend_from_slice(&vulkan_adapter_key(info).expect("vulkan adapter key"));
        buf.extend_from_slice(&[0xAB; 16]);
        buf.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        buf.extend_from_slice(&PIPELINE_CACHE_HASH_SPACE.to_be_bytes());
        buf.extend_from_slice(payload);
        assert_eq!(buf.len(), PIPELINE_CACHE_HEADER_LEN + payload.len());
        buf
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let seq = PIPELINE_CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "embedroute_pipeline_cache_{label}_{}_{seq}",
            std::process::id()
        ))
    }

    #[test]
    fn pipeline_cache_key_matches_backend_support() {
        let dir = Path::new("cache_dir");
        let vulkan = adapter_info(wgpu::Backend::Vulkan, 4318, 9999);
        assert_eq!(
            pipeline_cache_path(dir, &vulkan),
            Some(dir.join("wgpu_pipeline_cache_vulkan_4318_9999"))
        );

        let dx12 = adapter_info(wgpu::Backend::Dx12, 4318, 9999);
        assert_eq!(pipeline_cache_path(dir, &dx12), None);

        let metal = adapter_info(wgpu::Backend::Metal, 4203, 1);
        assert_eq!(pipeline_cache_path(dir, &metal), None);
    }

    #[test]
    fn atomic_write_creates_and_replaces_without_leftover_temp() {
        let root = unique_temp_dir("atomic");
        let target = root.join("nested").join("wgpu_pipeline_cache_vulkan_1_2");

        write_bytes_atomically(&target, b"first-cache-bytes").expect("initial atomic write");
        assert_eq!(std::fs::read(&target).unwrap(), b"first-cache-bytes");

        write_bytes_atomically(&target, b"second-cache-bytes").expect("replace atomic write");
        assert_eq!(std::fs::read(&target).unwrap(), b"second-cache-bytes");

        let entries: Vec<_> = std::fs::read_dir(target.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0], target.file_name().unwrap());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_pipeline_cache_handles_fallbacks_and_valid_header() {
        let root = unique_temp_dir("load");
        std::fs::create_dir_all(&root).unwrap();
        let vulkan = adapter_info(wgpu::Backend::Vulkan, 0x10DE, 0x270F);
        let dx12 = adapter_info(wgpu::Backend::Dx12, 0x10DE, 0x270F);
        let expected_path = pipeline_cache_path(&root, &vulkan).unwrap();

        assert_eq!(
            load_pipeline_cache_file(None, &vulkan, true),
            PipelineCacheLoad::Disabled
        );
        assert_eq!(
            load_pipeline_cache_file(Some(&root), &vulkan, false),
            PipelineCacheLoad::Unsupported
        );
        assert_eq!(
            load_pipeline_cache_file(Some(&root), &dx12, true),
            PipelineCacheLoad::Unsupported
        );
        assert_eq!(
            load_pipeline_cache_file(Some(&root), &vulkan, true),
            PipelineCacheLoad::Ready {
                path: expected_path.clone(),
                data: None,
                status: "miss",
            }
        );

        std::fs::write(&expected_path, b"corrupt-bytes").unwrap();
        assert_eq!(
            load_pipeline_cache_file(Some(&root), &vulkan, true),
            PipelineCacheLoad::Ready {
                path: expected_path.clone(),
                data: None,
                status: "corrupt_fallback",
            }
        );

        let wrong_device = adapter_info(wgpu::Backend::Vulkan, 0x1002, 0x73DF);
        let mismatched = make_valid_header_blob(&wrong_device, b"payload");
        std::fs::write(&expected_path, &mismatched).unwrap();
        assert_eq!(
            load_pipeline_cache_file(Some(&root), &vulkan, true),
            PipelineCacheLoad::Ready {
                path: expected_path.clone(),
                data: None,
                status: "corrupt_fallback",
            }
        );

        let valid = make_valid_header_blob(&vulkan, b"payload");
        let mut truncated = valid.clone();
        truncated.pop();
        std::fs::write(&expected_path, &truncated).unwrap();
        assert_eq!(
            load_pipeline_cache_file(Some(&root), &vulkan, true),
            PipelineCacheLoad::Ready {
                path: expected_path.clone(),
                data: None,
                status: "corrupt_fallback",
            }
        );

        let mut bad_hash = valid.clone();
        bad_hash[63] ^= 0xFF;
        std::fs::write(&expected_path, &bad_hash).unwrap();
        assert_eq!(
            load_pipeline_cache_file(Some(&root), &vulkan, true),
            PipelineCacheLoad::Ready {
                path: expected_path.clone(),
                data: None,
                status: "corrupt_fallback",
            }
        );

        std::fs::write(&expected_path, &valid).unwrap();
        assert_eq!(
            load_pipeline_cache_file(Some(&root), &vulkan, true),
            PipelineCacheLoad::Ready {
                path: expected_path,
                data: Some(valid),
                status: "hit",
            }
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}

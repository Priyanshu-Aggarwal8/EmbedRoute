use std::process::Command;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use embedroute_gpu::GpuContext;
use serde::Serialize;

use crate::LoadedModelInfo;

#[derive(Debug, Clone, Serialize)]
pub struct GpuAdapterEntry {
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

#[derive(Debug, Clone, Serialize)]
pub struct NvidiaGpuSample {
    pub index: u32,
    pub name: String,
    pub utilization_gpu_pct: Option<f64>,
    pub utilization_mem_pct: Option<f64>,
    pub memory_used_mb: Option<f64>,
    pub memory_total_mb: Option<f64>,
    pub memory_free_mb: Option<f64>,
    pub temperature_c: Option<f64>,
    pub power_draw_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub driver_version: Option<String>,
    pub pci_bus_id: Option<String>,
    pub clock_graphics_mhz: Option<f64>,
    pub clock_memory_mhz: Option<f64>,
    pub pstate: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NvidiaProcessSample {
    pub pid: u32,
    pub process_name: String,
    pub used_memory_mb: Option<f64>,
    pub is_self: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct NvidiaTelemetry {
    pub gpus: Vec<NvidiaGpuSample>,
    pub processes: Vec<NvidiaProcessSample>,
    pub self_memory_mb: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuStatusResponse {
    pub timestamp_ms: u128,
    pub pid: u32,
    pub active_adapter: String,
    pub active_backend: String,
    pub active_precision: String,
    pub telemetry_source: &'static str,
    pub adapters: Vec<GpuAdapterEntry>,
    pub loaded_models: Vec<LoadedModelInfo>,
    pub total_weight_bytes: usize,
    pub process_rss_bytes: Option<u64>,
    pub process_commit_bytes: Option<u64>,
    pub nvidia: Option<NvidiaTelemetry>,
}

fn cached_adapters() -> Vec<GpuAdapterEntry> {
    static ADAPTERS: OnceLock<Vec<GpuAdapterEntry>> = OnceLock::new();
    ADAPTERS
        .get_or_init(|| {
            let mut seen = std::collections::HashSet::new();
            GpuContext::enumerate_adapters_sync()
                .into_iter()
                .filter(|a| seen.insert((a.name.clone(), a.backend.clone())))
                .map(|a| GpuAdapterEntry {
                    index: a.index,
                    name: a.name,
                    backend: a.backend,
                    device_type: a.device_type,
                    vendor: a.vendor,
                    device: a.device,
                    driver: a.driver,
                    supports_shader_f16: a.supports_shader_f16,
                    selector: a.selector,
                })
                .collect()
        })
        .clone()
}

fn parse_optional_f64(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("[n/a]")
        || trimmed.eq_ignore_ascii_case("n/a")
        || trimmed.eq_ignore_ascii_case("[not supported]")
        || trimmed.eq_ignore_ascii_case("[unknown error]")
    {
        return None;
    }
    trimmed.parse::<f64>().ok().filter(|v| v.is_finite())
}

#[cfg(target_os = "windows")]
fn command_no_window(program: &str) -> Command {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let mut cmd = Command::new(program);
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

#[cfg(not(target_os = "windows"))]
fn command_no_window(program: &str) -> Command {
    Command::new(program)
}

fn nvidia_smi_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        command_no_window("nvidia-smi")
            .args(["--query-gpu=name", "--format=csv,noheader"])
            .output()
            .is_ok_and(|out| out.status.success())
    })
}

fn parse_optional_str(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("[n/a]")
        || trimmed.eq_ignore_ascii_case("n/a")
        || trimmed.eq_ignore_ascii_case("[not supported]")
        || trimmed.eq_ignore_ascii_case("[unknown error]")
    {
        return None;
    }
    Some(trimmed.to_string())
}

fn parse_nvidia_gpus(csv: &str) -> Vec<NvidiaGpuSample> {
    csv.lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return None;
            }
            let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
            if parts.len() < 9 {
                return None;
            }
            let index = parts[0].parse::<u32>().ok()?;
            Some(NvidiaGpuSample {
                index,
                name: parts[1].to_string(),
                utilization_gpu_pct: parse_optional_f64(parts[2]),
                utilization_mem_pct: parse_optional_f64(parts[3]),
                memory_used_mb: parse_optional_f64(parts[4]),
                memory_total_mb: parse_optional_f64(parts[5]),
                memory_free_mb: parts.get(9).and_then(|v| parse_optional_f64(v)),
                temperature_c: parse_optional_f64(parts[6]),
                power_draw_w: parse_optional_f64(parts[7]),
                power_limit_w: parse_optional_f64(parts[8]),
                driver_version: parts.get(10).and_then(|v| parse_optional_str(v)),
                pci_bus_id: parts.get(11).and_then(|v| parse_optional_str(v)),
                clock_graphics_mhz: parts.get(12).and_then(|v| parse_optional_f64(v)),
                clock_memory_mhz: parts.get(13).and_then(|v| parse_optional_f64(v)),
                pstate: parts.get(14).and_then(|v| parse_optional_str(v)),
            })
        })
        .collect()
}

fn parse_nvidia_processes(csv: &str, self_pid: u32) -> Vec<NvidiaProcessSample> {
    csv.lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return None;
            }
            let parts: Vec<&str> = trimmed.splitn(3, ',').map(str::trim).collect();
            if parts.len() < 3 {
                return None;
            }
            let pid = parts[0].parse::<u32>().ok()?;
            Some(NvidiaProcessSample {
                pid,
                process_name: parts[1].to_string(),
                used_memory_mb: parse_optional_f64(parts[2]),
                is_self: pid == self_pid,
            })
        })
        .collect()
}

fn query_nvidia_telemetry(self_pid: u32) -> Option<NvidiaTelemetry> {
    if !nvidia_smi_available() {
        return None;
    }
    let gpu_out = command_no_window("nvidia-smi")
        .args([
            "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit,memory.free,driver_version,pci.bus_id,clocks.gr,clocks.mem,pstate",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !gpu_out.status.success() {
        return None;
    }
    let gpu_csv = String::from_utf8_lossy(&gpu_out.stdout);
    let gpus = parse_nvidia_gpus(&gpu_csv);
    if gpus.is_empty() {
        return None;
    }

    let processes = command_no_window("nvidia-smi")
        .args([
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| {
            let csv = String::from_utf8_lossy(&out.stdout);
            parse_nvidia_processes(&csv, self_pid)
        })
        .unwrap_or_default();

    let self_memory_mb = processes
        .iter()
        .find(|p| p.is_self)
        .and_then(|p| p.used_memory_mb);

    Some(NvidiaTelemetry {
        gpus,
        processes,
        self_memory_mb,
    })
}

#[cfg(target_os = "windows")]
fn current_process_commit_bytes() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut counters = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        ..Default::default()
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    (ok != 0).then_some(counters.pagefile_usage as u64)
}

#[cfg(not(target_os = "windows"))]
fn current_process_commit_bytes() -> Option<u64> {
    None
}

fn current_process_memory() -> (Option<u64>, Option<u64>) {
    (
        embedroute_router::process_rss_bytes(),
        current_process_commit_bytes(),
    )
}

pub fn collect_gpu_status(
    active_adapter: String,
    active_backend: String,
    active_precision: String,
    loaded_models: Vec<LoadedModelInfo>,
) -> GpuStatusResponse {
    let timestamp_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let pid = std::process::id();
    let total_weight_bytes = loaded_models.iter().filter_map(|m| m.weight_bytes).sum();
    let (process_rss_bytes, process_commit_bytes) = current_process_memory();
    let nvidia = query_nvidia_telemetry(pid);
    let telemetry_source = if nvidia.is_some() {
        "nvidia-smi"
    } else {
        "process+weights"
    };

    GpuStatusResponse {
        timestamp_ms,
        pid,
        active_adapter,
        active_backend,
        active_precision,
        telemetry_source,
        adapters: cached_adapters(),
        loaded_models,
        total_weight_bytes,
        process_rss_bytes,
        process_commit_bytes,
        nvidia,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_gpu_csv_with_na_fields() {
        let sample = "0, NVIDIA GeForce RTX 4050 Laptop GPU, 12, 4, 812, 6141, 45, 9.82, [N/A], 5120, 616.64, 00000000:01:00.0, 210, 405, P8\n";
        let gpus = parse_nvidia_gpus(sample);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[0].utilization_gpu_pct, Some(12.0));
        assert_eq!(gpus[0].memory_used_mb, Some(812.0));
        assert_eq!(gpus[0].memory_total_mb, Some(6141.0));
        assert_eq!(gpus[0].memory_free_mb, Some(5120.0));
        assert_eq!(gpus[0].power_draw_w, Some(9.82));
        assert_eq!(gpus[0].power_limit_w, None);
        assert_eq!(gpus[0].driver_version.as_deref(), Some("616.64"));
        assert_eq!(gpus[0].pci_bus_id.as_deref(), Some("00000000:01:00.0"));
        assert_eq!(gpus[0].clock_graphics_mhz, Some(210.0));
        assert_eq!(gpus[0].clock_memory_mhz, Some(405.0));
        assert_eq!(gpus[0].pstate.as_deref(), Some("P8"));
    }

    #[test]
    fn parses_nvidia_processes_marks_self() {
        let sample = "4120, C:\\Program Files\\embedroute-server.exe, 240\n9000, C:\\app\\other.exe, [N/A]\n";
        let procs = parse_nvidia_processes(sample, 4120);
        assert_eq!(procs.len(), 2);
        assert!(procs[0].is_self);
        assert_eq!(procs[0].used_memory_mb, Some(240.0));
        assert!(!procs[1].is_self);
        assert_eq!(procs[1].used_memory_mb, None);
    }
}

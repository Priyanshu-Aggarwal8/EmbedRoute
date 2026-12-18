use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tokio::io::AsyncWriteExt;

use crate::http::TaskLog;

static TLS_INIT: OnceLock<()> = OnceLock::new();

// ring compiles cleanly across Windows/Linux/macOS without CMake or NASM.
#[allow(deprecated)]
fn ensure_rustls_provider() {
    TLS_INIT.get_or_init(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct PresetModelSpec {
    pub id: &'static str,
    pub repo_id: &'static str,
    pub kind: &'static str,
    pub arch: &'static str,
    pub approx_mb: u64,
    pub needs_tokenizer: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PresetCatalogEntry {
    pub id: &'static str,
    pub repo_id: &'static str,
    pub kind: &'static str,
    pub arch: &'static str,
    pub approx_mb: u64,
    pub downloaded: bool,
    pub model_path: Option<String>,
}

pub const PRESET_MODELS: &[PresetModelSpec] = &[
    PresetModelSpec {
        id: "bge-small",
        repo_id: "BAAI/bge-small-en-v1.5",
        kind: "embed",
        arch: "BERT · 384d",
        approx_mb: 127,
        needs_tokenizer: true,
    },
    PresetModelSpec {
        id: "minilm",
        repo_id: "sentence-transformers/all-MiniLM-L6-v2",
        kind: "embed",
        arch: "MiniLM · 384d",
        approx_mb: 87,
        needs_tokenizer: true,
    },
    PresetModelSpec {
        id: "nomic",
        repo_id: "nomic-ai/nomic-embed-text-v1.5",
        kind: "embed",
        arch: "Nomic RoPE · 768d",
        approx_mb: 522,
        needs_tokenizer: true,
    },
    PresetModelSpec {
        id: "bge-reranker",
        repo_id: "BAAI/bge-reranker-base",
        kind: "rerank",
        arch: "XLM-R Cross-Encoder",
        approx_mb: 1061,
        needs_tokenizer: true,
    },
    PresetModelSpec {
        id: "modernbert",
        repo_id: "answerdotai/ModernBERT-base",
        kind: "embed",
        arch: "ModernBERT · 768d",
        approx_mb: 571,
        needs_tokenizer: true,
    },
    PresetModelSpec {
        id: "smollm2",
        repo_id: "HuggingFaceTB/SmolLM2-135M-Instruct",
        kind: "chat",
        arch: "Llama GQA · 576d",
        approx_mb: 257,
        needs_tokenizer: true,
    },
    PresetModelSpec {
        id: "qwen2.5",
        repo_id: "Qwen/Qwen2.5-0.5B-Instruct",
        kind: "chat",
        arch: "Qwen2 GQA · 896d",
        approx_mb: 942,
        needs_tokenizer: true,
    },
    PresetModelSpec {
        id: "vit-base",
        repo_id: "google/vit-base-patch16-224",
        kind: "vision",
        arch: "ViT · 224px · 768d",
        approx_mb: 330,
        needs_tokenizer: false,
    },
    PresetModelSpec {
        id: "siglip-base",
        repo_id: "google/siglip-base-patch16-224",
        kind: "vision",
        arch: "SigLIP · 224px · 768d",
        approx_mb: 775,
        needs_tokenizer: false,
    },
];

fn is_valid_hf_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg.len() <= 96
        && !seg.starts_with('.')
        && !seg.contains("..")
        && seg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

pub fn resolve_repo_input(
    input: &str,
) -> Result<(String, Option<&'static PresetModelSpec>), String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err("preset id or HuggingFace repo (owner/repo) is required".to_string());
    }
    if let Some(preset) = PRESET_MODELS
        .iter()
        .find(|p| p.id.eq_ignore_ascii_case(trimmed) || p.repo_id.eq_ignore_ascii_case(trimmed))
    {
        return Ok((preset.repo_id.to_string(), Some(preset)));
    }
    let mut parts = trimmed.split('/');
    let owner = parts.next().unwrap_or("");
    let repo = parts.next().unwrap_or("");
    if parts.next().is_some() || !is_valid_hf_segment(owner) || !is_valid_hf_segment(repo) {
        return Err(
            "repo must be a known preset or valid HuggingFace 'owner/repo' identifier".to_string(),
        );
    }
    Ok((format!("{owner}/{repo}"), None))
}

#[derive(Debug, Clone, Serialize)]
pub struct HfDownloadJob {
    pub job_id: String,
    pub repo_id: String,
    pub preset_id: Option<String>,
    pub kind: String,
    pub dest_dir: String,
    pub model_path: String,
    pub status: String,
    pub current_file: String,
    pub files_done: usize,
    pub files_total: usize,
    pub bytes_downloaded: u64,
    pub total_bytes: Option<u64>,
    pub error: Option<String>,
    pub started_ms: u128,
    pub updated_ms: u128,
}

#[derive(Clone)]
struct JobEntry {
    info: HfDownloadJob,
    cancel: Arc<AtomicBool>,
}

#[derive(Clone)]
pub struct DownloadManager {
    models_root: PathBuf,
    hub_base_url: String,
    jobs: Arc<Mutex<Vec<JobEntry>>>,
    next_id: Arc<AtomicU64>,
}

impl Default for DownloadManager {
    fn default() -> Self {
        Self::new(PathBuf::from("models"))
    }
}

impl DownloadManager {
    pub fn new(models_root: PathBuf) -> Self {
        Self {
            models_root,
            hub_base_url: "https://huggingface.co".to_string(),
            jobs: Arc::new(Mutex::new(Vec::new())),
            next_id: Arc::new(AtomicU64::new(1)),
        }
    }

    pub fn with_hub_base_url(mut self, hub_base_url: impl Into<String>) -> Self {
        self.hub_base_url = hub_base_url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn models_root(&self) -> &Path {
        &self.models_root
    }

    pub fn preset_catalog(&self) -> Vec<PresetCatalogEntry> {
        PRESET_MODELS
            .iter()
            .map(|spec| {
                let folder = spec.repo_id.rsplit('/').next().unwrap_or(spec.id);
                let model_file = self.models_root.join(folder).join("model.safetensors");
                let downloaded = model_file
                    .metadata()
                    .map(|m| m.is_file() && m.len() > 0)
                    .unwrap_or(false);
                PresetCatalogEntry {
                    id: spec.id,
                    repo_id: spec.repo_id,
                    kind: spec.kind,
                    arch: spec.arch,
                    approx_mb: spec.approx_mb,
                    downloaded,
                    model_path: downloaded.then(|| model_file.to_string_lossy().into_owned()),
                }
            })
            .collect()
    }

    pub fn list_jobs(&self) -> Vec<HfDownloadJob> {
        let Ok(guard) = self.jobs.lock() else {
            return Vec::new();
        };
        guard.iter().rev().map(|j| j.info.clone()).collect()
    }

    pub fn cancel_job(&self, job_id: &str) -> Result<HfDownloadJob, String> {
        let mut guard = self
            .jobs
            .lock()
            .map_err(|_| "download registry poisoned".to_string())?;
        let Some(entry) = guard.iter_mut().find(|j| j.info.job_id == job_id) else {
            return Err(format!("download job '{job_id}' not found"));
        };
        if matches!(entry.info.status.as_str(), "queued" | "downloading") {
            entry.cancel.store(true, Ordering::SeqCst);
            entry.info.status = "cancelled".to_string();
            entry.info.error = Some("cancelled by user".to_string());
            entry.info.updated_ms = now_ms();
        }
        Ok(entry.info.clone())
    }

    pub fn start_download(
        &self,
        input: &str,
        tasks: TaskLog,
    ) -> Result<(HfDownloadJob, bool), String> {
        let (repo_id, preset) = resolve_repo_input(input)?;
        let folder = repo_id
            .rsplit('/')
            .next()
            .ok_or_else(|| "invalid repository name".to_string())?;
        let dest_dir = self.models_root.join(folder);
        let model_path = dest_dir.join("model.safetensors");
        let kind = preset.map_or("embed", |p| p.kind).to_string();
        let needs_tok_hint = preset.map(|p| p.needs_tokenizer);

        let mut guard = self
            .jobs
            .lock()
            .map_err(|_| "download registry poisoned".to_string())?;
        if let Some(active) = guard.iter().find(|j| {
            j.info.repo_id == repo_id && matches!(j.info.status.as_str(), "queued" | "downloading")
        }) {
            return Ok((active.info.clone(), true));
        }

        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let now = now_ms();
        let job_id = format!("hf-{seq}");
        let job = HfDownloadJob {
            job_id: job_id.clone(),
            repo_id: repo_id.clone(),
            preset_id: preset.map(|p| p.id.to_string()),
            kind,
            dest_dir: dest_dir.to_string_lossy().into_owned(),
            model_path: model_path.to_string_lossy().into_owned(),
            status: "queued".to_string(),
            current_file: "config.json".to_string(),
            files_done: 0,
            files_total: if needs_tok_hint == Some(false) { 2 } else { 3 },
            bytes_downloaded: 0,
            total_bytes: None,
            error: None,
            started_ms: now,
            updated_ms: now,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        if guard.len() >= 32
            && let Some(pos) = guard
                .iter()
                .position(|j| !matches!(j.info.status.as_str(), "queued" | "downloading"))
        {
            guard.remove(pos);
        }
        guard.push(JobEntry {
            info: job.clone(),
            cancel: cancel.clone(),
        });
        drop(guard);

        let jobs = self.jobs.clone();
        let hub_base = self.hub_base_url.clone();
        tokio::spawn(async move {
            run_download_job(
                jobs,
                job_id,
                repo_id,
                hub_base,
                dest_dir,
                needs_tok_hint,
                cancel,
                tasks,
            )
            .await;
        });

        Ok((job, false))
    }
}

fn update_job(jobs: &Arc<Mutex<Vec<JobEntry>>>, job_id: &str, f: impl FnOnce(&mut HfDownloadJob)) {
    if let Ok(mut guard) = jobs.lock()
        && let Some(entry) = guard.iter_mut().find(|j| j.info.job_id == job_id)
    {
        f(&mut entry.info);
        entry.info.updated_ms = now_ms();
    }
}

fn config_looks_like_vision(config_path: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    if val.get("vision_config").is_some() {
        return true;
    }
    val.get("model_type")
        .and_then(|v| v.as_str())
        .is_some_and(|t| {
            let l = t.to_ascii_lowercase();
            l.contains("vit") || l.contains("clip") || l.contains("siglip")
        })
}

#[allow(clippy::too_many_arguments)]
async fn run_download_job(
    jobs: Arc<Mutex<Vec<JobEntry>>>,
    job_id: String,
    repo_id: String,
    hub_base: String,
    dest_dir: PathBuf,
    needs_tok_hint: Option<bool>,
    cancel: Arc<AtomicBool>,
    tasks: TaskLog,
) {
    let start = Instant::now();
    update_job(&jobs, &job_id, |j| {
        j.status = "downloading".to_string();
    });

    let outcome = execute_download(
        &jobs,
        &job_id,
        &repo_id,
        &hub_base,
        &dest_dir,
        needs_tok_hint,
        &cancel,
    )
    .await;

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    match outcome {
        Ok(total_bytes) => {
            update_job(&jobs, &job_id, |j| {
                j.status = "completed".to_string();
                j.current_file = "ready".to_string();
                j.files_done = j.files_total;
                if j.total_bytes.is_none() {
                    j.total_bytes = Some(total_bytes);
                }
            });
            tasks.record(
                "hf_download",
                &repo_id,
                "safetensors",
                200,
                elapsed_ms,
                format!(
                    "downloaded {:.1} MB -> {}",
                    total_bytes as f64 / (1024.0 * 1024.0),
                    dest_dir.display()
                ),
            );
        }
        Err(err) => {
            let cancelled = cancel.load(Ordering::SeqCst);
            let final_status = if cancelled { "cancelled" } else { "failed" };
            update_job(&jobs, &job_id, |j| {
                j.status = final_status.to_string();
                j.error = Some(err.clone());
            });
            tasks.record(
                "hf_download",
                &repo_id,
                "safetensors",
                if cancelled { 499 } else { 502 },
                elapsed_ms,
                err,
            );
        }
    }
}

async fn execute_download(
    jobs: &Arc<Mutex<Vec<JobEntry>>>,
    job_id: &str,
    repo_id: &str,
    hub_base: &str,
    dest_dir: &Path,
    needs_tok_hint: Option<bool>,
    cancel: &AtomicBool,
) -> Result<u64, String> {
    tokio::fs::create_dir_all(dest_dir)
        .await
        .map_err(|e| format!("failed to create {}: {e}", dest_dir.display()))?;

    ensure_rustls_provider();
    let client = reqwest::Client::builder()
        .user_agent(concat!("EmbedRoute/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| format!("failed to create HTTP client: {e}"))?;
    let hf_token = std::env::var("HF_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut cumulative_bytes: u64 = 0;

    let cfg_bytes = download_single_file(
        &client,
        hf_token.as_deref(),
        hub_base,
        repo_id,
        dest_dir,
        "config.json",
        false,
        cancel,
        jobs,
        job_id,
        cumulative_bytes,
    )
    .await?
    .ok_or_else(|| "missing config.json".to_string())?;
    cumulative_bytes += cfg_bytes;

    let needs_tokenizer =
        needs_tok_hint.unwrap_or_else(|| !config_looks_like_vision(&dest_dir.join("config.json")));
    update_job(jobs, job_id, |j| {
        j.files_done = 1;
        j.files_total = if needs_tokenizer { 3 } else { 2 };
    });

    if needs_tokenizer {
        let mut tok_bytes = None;
        for cand in ["tokenizer.json", "vocab.txt"] {
            if let Some(n) = download_single_file(
                &client,
                hf_token.as_deref(),
                hub_base,
                repo_id,
                dest_dir,
                cand,
                true,
                cancel,
                jobs,
                job_id,
                cumulative_bytes,
            )
            .await?
            {
                tok_bytes = Some(n);
                break;
            }
        }
        let n = tok_bytes
            .ok_or_else(|| format!("neither tokenizer.json nor vocab.txt exists in {repo_id}"))?;
        cumulative_bytes += n;
        if let Ok(Some(pool_bytes)) = download_single_file(
            &client,
            hf_token.as_deref(),
            hub_base,
            repo_id,
            dest_dir,
            "1_Pooling/config.json",
            true,
            cancel,
            jobs,
            job_id,
            cumulative_bytes,
        )
        .await
        {
            cumulative_bytes += pool_bytes;
        }
        update_job(jobs, job_id, |j| {
            j.files_done = 2;
        });
    }

    let weight_bytes = download_single_file(
        &client,
        hf_token.as_deref(),
        hub_base,
        repo_id,
        dest_dir,
        "model.safetensors",
        false,
        cancel,
        jobs,
        job_id,
        cumulative_bytes,
    )
    .await?
    .ok_or_else(|| "missing model.safetensors".to_string())?;
    cumulative_bytes += weight_bytes;

    Ok(cumulative_bytes)
}

#[allow(clippy::too_many_arguments)]
async fn download_single_file(
    client: &reqwest::Client,
    hf_token: Option<&str>,
    hub_base: &str,
    repo_id: &str,
    dest_dir: &Path,
    filename: &str,
    optional: bool,
    cancel: &AtomicBool,
    jobs: &Arc<Mutex<Vec<JobEntry>>>,
    job_id: &str,
    base_bytes: u64,
) -> Result<Option<u64>, String> {
    if cancel.load(Ordering::SeqCst) {
        return Err("cancelled by user".to_string());
    }
    let dest_path = dest_dir.join(filename);
    if let Ok(meta) = tokio::fs::metadata(&dest_path).await
        && meta.is_file()
        && meta.len() > 0
    {
        let existing = meta.len();
        update_job(jobs, job_id, |j| {
            j.current_file = format!("{filename} (cached)");
            j.bytes_downloaded = base_bytes + existing;
        });
        return Ok(Some(existing));
    }

    update_job(jobs, job_id, |j| {
        j.current_file = filename.to_string();
    });

    let url = format!("{hub_base}/{repo_id}/resolve/main/{filename}");
    let mut req = client.get(&url);
    if let Some(tok) = hf_token {
        req = req.bearer_auth(tok);
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("request failed for {filename}: {e}"))?;

    let status = resp.status();
    if optional && status == reqwest::StatusCode::NOT_FOUND {
        return Ok(None);
    }
    if !status.is_success() {
        return Err(format!("HTTP {status} fetching {filename} from {repo_id}"));
    }

    let content_len = resp.content_length();
    if let Some(cl) = content_len {
        update_job(jobs, job_id, |j| {
            j.total_bytes = Some(base_bytes + cl);
        });
    }

    let part_path = dest_dir.join(format!("{filename}.part"));
    if let Some(parent) = part_path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let mut file = tokio::fs::File::create(&part_path)
        .await
        .map_err(|e| format!("failed to create {}: {e}", part_path.display()))?;

    let mut written: u64 = 0;
    let mut last_report: u64 = 0;
    loop {
        if cancel.load(Ordering::SeqCst) {
            drop(file);
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err("cancelled by user".to_string());
        }
        let next_chunk = resp.chunk().await;
        match next_chunk {
            Ok(Some(chunk)) => {
                if let Err(e) = file.write_all(&chunk).await {
                    drop(file);
                    let _ = tokio::fs::remove_file(&part_path).await;
                    return Err(format!("write failed for {filename}: {e}"));
                }
                written += chunk.len() as u64;
                if written - last_report >= 128 * 1024 || content_len == Some(written) {
                    last_report = written;
                    update_job(jobs, job_id, |j| {
                        j.bytes_downloaded = base_bytes + written;
                    });
                }
            }
            Ok(None) => break,
            Err(e) => {
                drop(file);
                let _ = tokio::fs::remove_file(&part_path).await;
                return Err(format!("stream error for {filename}: {e}"));
            }
        }
    }

    if let Err(e) = file.flush().await {
        drop(file);
        let _ = tokio::fs::remove_file(&part_path).await;
        return Err(format!("flush failed for {filename}: {e}"));
    }
    drop(file);

    if dest_path.exists() {
        let _ = tokio::fs::remove_file(&dest_path).await;
    }
    tokio::fs::rename(&part_path, &dest_path)
        .await
        .map_err(|e| format!("rename failed for {filename}: {e}"))?;

    update_job(jobs, job_id, |j| {
        j.bytes_downloaded = base_bytes + written;
    });
    Ok(Some(written))
}

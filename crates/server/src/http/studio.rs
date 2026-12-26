use super::*;

#[derive(Serialize)]
struct DiscoveredModel {
    name: String,
    model_path: String,
    format: String,
    kind: &'static str,
    arch: String,
    size_mb: f64,
}

#[derive(Deserialize)]
pub(super) struct StudioBenchRequest {
    model_path: PathBuf,
    #[serde(default)]
    vocab_path: Option<PathBuf>,
    #[serde(default)]
    config_path: Option<PathBuf>,
    #[serde(default)]
    arch: Option<String>,
    #[serde(default)]
    precisions: Option<Vec<String>>,
    #[serde(default)]
    batch_sizes: Option<Vec<usize>>,
    #[serde(default)]
    iters: Option<usize>,
    #[serde(default)]
    max_seq_len: Option<usize>,
    #[serde(default)]
    include_cpu: Option<bool>,
    #[serde(default)]
    adapter: Option<String>,
}

pub(super) async fn studio_bench(
    State(state): State<AppState>,
    Json(req): Json<StudioBenchRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    state
        .runtime
        .validate_model_path(&req.model_path)
        .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    if let Some(vp) = &req.vocab_path {
        state
            .runtime
            .validate_model_path(vp)
            .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    }
    if let Some(cp) = &req.config_path {
        state
            .runtime
            .validate_model_path(cp)
            .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    }
    let model_name = req
        .model_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("bench-model")
        .to_string();
    let precisions = req.precisions.filter(|v| !v.is_empty()).unwrap_or_else(|| {
        vec![
            "f32".to_string(),
            "f16".to_string(),
            "i8".to_string(),
            "i4".to_string(),
        ]
    });
    let batch_sizes = req
        .batch_sizes
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![1, 8]);
    let iters = req.iters.unwrap_or(5).clamp(1, 50);
    let include_cpu = req.include_cpu.unwrap_or(true);
    let adapter_override = req
        .adapter
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let base_cfg = state.base_config.clone();
    let force_cpu = if adapter_override.is_some() {
        Some(false)
    } else {
        base_cfg.as_deref().map(|c| c.force_cpu)
    };
    let spec = ModelEntrySpec {
        id: model_name.clone(),
        model_path: req.model_path,
        vocab_path: req.vocab_path,
        config_path: req.config_path,
        arch: req.arch,
        precision: None,
        pooling: None,
        max_seq_len: req.max_seq_len,
        force_cpu,
        adapter: adapter_override,
    };

    let report = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            run_benchmark_matrix(
                base_cfg.as_deref(),
                &spec,
                &precisions,
                &batch_sizes,
                iters,
                include_cpu,
            )
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })
    })
    .await?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    state.tasks.record(
        "bench_matrix",
        &model_name,
        "multi",
        200,
        latency_ms,
        format!("rows={}, iters={iters}", report.rows.len()),
    );
    Ok(Json(serde_json::to_value(report).unwrap_or_default()))
}

#[derive(Deserialize)]
pub(super) struct StudioRetrievalBenchRequest {
    model_path: PathBuf,
    #[serde(default)]
    vocab_path: Option<PathBuf>,
    #[serde(default)]
    config_path: Option<PathBuf>,
    #[serde(default)]
    arch: Option<String>,
    #[serde(default)]
    precisions: Option<Vec<String>>,
    #[serde(default)]
    modes: Option<Vec<crate::RetrievalMode>>,
    #[serde(default)]
    corpus: Option<crate::RetrievalCorpus>,
    #[serde(default)]
    iters: Option<usize>,
    #[serde(default)]
    max_seq_len: Option<usize>,
    #[serde(default)]
    include_cpu: Option<bool>,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    rerank: Option<crate::RetrievalRerankStrategy>,
    #[serde(default)]
    rerank_top_k: Option<usize>,
}

pub(super) async fn studio_bench_retrieval(
    State(state): State<AppState>,
    Json(req): Json<StudioRetrievalBenchRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    state
        .runtime
        .validate_model_path(&req.model_path)
        .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    if let Some(vp) = &req.vocab_path {
        state
            .runtime
            .validate_model_path(vp)
            .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    }
    if let Some(cp) = &req.config_path {
        state
            .runtime
            .validate_model_path(cp)
            .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    }
    let model_name = req
        .model_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("retrieval-model")
        .to_string();
    let precisions = req.precisions.filter(|v| !v.is_empty()).unwrap_or_else(|| {
        vec![
            "f32".to_string(),
            "f16".to_string(),
            "i8".to_string(),
            "i4".to_string(),
        ]
    });
    let modes = req.modes.filter(|v| !v.is_empty()).unwrap_or_else(|| {
        vec![
            crate::RetrievalMode::Dense,
            crate::RetrievalMode::Hybrid { alpha: 0.35 },
        ]
    });
    let corpus = req.corpus.unwrap_or_else(crate::default_retrieval_corpus);
    let iters = req.iters.unwrap_or(3).clamp(1, 20);
    let include_cpu = req.include_cpu.unwrap_or(true);
    let rerank = req.rerank.unwrap_or(crate::RetrievalRerankStrategy::None);
    let rerank_top_k = req
        .rerank_top_k
        .unwrap_or(20)
        .clamp(1, corpus.documents.len().max(1));
    let adapter_override = req
        .adapter
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let base_cfg = state.base_config.clone();
    let force_cpu = if adapter_override.is_some() {
        Some(false)
    } else {
        base_cfg.as_deref().map(|c| c.force_cpu)
    };
    let spec = ModelEntrySpec {
        id: model_name.clone(),
        model_path: req.model_path,
        vocab_path: req.vocab_path,
        config_path: req.config_path,
        arch: req.arch,
        precision: None,
        pooling: None,
        max_seq_len: req.max_seq_len,
        force_cpu,
        adapter: adapter_override,
    };

    let report = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            run_retrieval_benchmark(
                base_cfg.as_deref(),
                &spec,
                &precisions,
                &modes,
                &corpus,
                iters,
                include_cpu,
                rerank,
                rerank_top_k,
            )
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })
    })
    .await?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    state.tasks.record(
        "bench_retrieval",
        &model_name,
        "multi",
        200,
        latency_ms,
        format!("rows={}, iters={iters}", report.rows.len()),
    );
    Ok(Json(serde_json::to_value(report).unwrap_or_default()))
}

#[derive(Deserialize)]
pub(super) struct StudioVerifyRequest {
    model_path: PathBuf,
    #[serde(default)]
    vocab_path: Option<PathBuf>,
    #[serde(default)]
    config_path: Option<PathBuf>,
    #[serde(default)]
    arch: Option<String>,
    #[serde(default)]
    precision: Option<String>,
    #[serde(default)]
    max_seq_len: Option<usize>,
    #[serde(default)]
    prompt: Option<String>,
}

fn scan_model_dir(dir: &std::path::Path, depth: usize, out: &mut Vec<DiscoveredModel>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && depth < 2 {
            scan_model_dir(&path, depth + 1, out);
            continue;
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        if matches!(ext.as_deref(), Some("safetensors" | "gguf"))
            && let Ok(meta) = entry.metadata()
        {
            let name = path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .filter(|s| *s != "models")
                .unwrap_or_else(|| {
                    path.file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("checkpoint")
                })
                .to_string();
            let (kind, arch) = inspect_checkpoint_arch(&path, None, None);
            out.push(DiscoveredModel {
                name,
                model_path: path.to_string_lossy().into_owned(),
                format: ext.unwrap_or_default(),
                kind,
                arch,
                size_mb: (meta.len() as f64) / (1024.0 * 1024.0),
            });
        }
    }
}

pub(super) async fn studio_ui() -> Html<&'static str> {
    Html(web_assets::INDEX_HTML)
}

pub(super) async fn studio_asset(Path(path): Path<String>) -> Response {
    let trimmed = path.trim_start_matches('/');
    let key = format!("assets/{trimmed}");
    match web_assets::lookup_asset(&key) {
        Some((mime, bytes)) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, mime),
                (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
            ],
            bytes,
        )
            .into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

pub(super) async fn studio_spa_fallback(uri: axum::http::Uri) -> Response {
    if uri.path().starts_with("/v1/") {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: "endpoint not found".to_string(),
            }),
        )
            .into_response();
    }
    Html(web_assets::INDEX_HTML).into_response()
}

pub(super) async fn studio_gpu_status(
    State(state): State<AppState>,
) -> Result<Json<crate::gpu_telemetry::GpuStatusResponse>, (StatusCode, Json<ErrorBody>)> {
    let active_adapter = state.embedder.adapter_name().to_string();
    let active_backend = state.embedder.backend_kind().to_string();
    let active_precision = state.embedder.precision_kind().to_string();
    let loaded_models = state.registry.details();
    let status = tokio::task::spawn_blocking(move || {
        crate::gpu_telemetry::collect_gpu_status(
            active_adapter,
            active_backend,
            active_precision,
            loaded_models,
        )
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    Ok(Json(status))
}

pub(super) async fn studio_catalog(State(state): State<AppState>) -> Json<serde_json::Value> {
    let mut on_disk = Vec::new();
    let models_dir = state.downloads.models_root();
    if models_dir.is_dir() {
        scan_model_dir(models_dir, 0, &mut on_disk);
    }
    if let Some(cfg) = &state.base_config
        && let Some(parent) = cfg.model_path.parent()
    {
        let already = on_disk
            .iter()
            .any(|m| std::path::Path::new(&m.model_path) == cfg.model_path);
        if !already && cfg.model_path.is_file() {
            scan_model_dir(parent, 2, &mut on_disk);
        }
    }
    on_disk.sort_by(|a, b| a.name.cmp(&b.name));
    let mut seen_canon = std::collections::HashSet::new();
    on_disk.retain(|item| {
        let key = std::fs::canonicalize(&item.model_path)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| item.model_path.clone());
        seen_canon.insert(key)
    });

    Json(serde_json::json!({
        "models_on_disk": on_disk,
        "presets": state.downloads.preset_catalog(),
        "loaded_models": state.registry.details(),
        "routes_path": state.routes_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
    }))
}

#[derive(Deserialize)]
pub(super) struct StudioDownloadRequest {
    repo: String,
}

pub(super) async fn studio_downloads(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "downloads": state.downloads.list_jobs(),
    }))
}

pub(super) async fn studio_start_download(
    State(state): State<AppState>,
    Json(req): Json<StudioDownloadRequest>,
) -> Result<(StatusCode, Json<serde_json::Value>), (StatusCode, Json<ErrorBody>)> {
    let (job, already_active) = state
        .downloads
        .start_download(&req.repo, state.tasks.clone())
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(ErrorBody { error: e })))?;
    let status = if already_active {
        StatusCode::OK
    } else {
        StatusCode::ACCEPTED
    };
    Ok((
        status,
        Json(serde_json::json!({
            "job": job,
            "already_active": already_active,
        })),
    ))
}

pub(super) async fn studio_cancel_download(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let job = state
        .downloads
        .cancel_job(&job_id)
        .map_err(|e| (StatusCode::NOT_FOUND, Json(ErrorBody { error: e })))?;
    Ok(Json(serde_json::json!({ "job": job })))
}

pub(super) async fn studio_tasks(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "tasks": state.tasks.list(),
    }))
}

pub(super) async fn studio_routes(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    if let Some(path) = &state.routes_path
        && let Ok(raw) = std::fs::read_to_string(path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        return Ok(Json(val));
    }
    let router = state.router.current().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    Ok(Json(serde_json::json!({
        "utterances": router.num_utterances(),
        "dim": router.dim(),
        "routes": [],
    })))
}

pub(super) async fn studio_verify(
    State(state): State<AppState>,
    Json(req): Json<StudioVerifyRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    state
        .runtime
        .validate_model_path(&req.model_path)
        .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    if let Some(vp) = &req.vocab_path {
        state
            .runtime
            .validate_model_path(vp)
            .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    }
    if let Some(cp) = &req.config_path {
        state
            .runtime
            .validate_model_path(cp)
            .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    }
    let precision_str = req.precision.unwrap_or_else(|| "f16".to_string());
    let prompt = req
        .prompt
        .unwrap_or_else(|| "EmbedRoute hardware-agnostic verification prompt".to_string());
    let base_cfg = state.base_config.clone();
    let cpu_spec = ModelEntrySpec {
        id: "verify-cpu".to_string(),
        model_path: req.model_path.clone(),
        vocab_path: req.vocab_path.clone(),
        config_path: req.config_path.clone(),
        arch: req.arch.clone(),
        precision: Some(precision_str.clone()),
        pooling: None,
        max_seq_len: req.max_seq_len,
        force_cpu: Some(true),
        adapter: None,
    };
    let gpu_spec = ModelEntrySpec {
        id: "verify-gpu".to_string(),
        force_cpu: Some(false),
        ..cpu_spec.clone()
    };

    let (arch, actual_prec, dim, adapter, backend, cos_sim, diff, min_cos) =
        run_guarded(&state, async move {
            tokio::task::spawn_blocking(move || {
                let min_cos = if precision_str.eq_ignore_ascii_case("i4")
                    || precision_str.eq_ignore_ascii_case("i4_packed")
                    || precision_str.eq_ignore_ascii_case("q4_k")
                    || precision_str.eq_ignore_ascii_case("q4k")
                {
                    0.95_f32
                } else if precision_str.eq_ignore_ascii_case("i8")
                    || precision_str.eq_ignore_ascii_case("i8_packed")
                {
                    0.99_f32
                } else {
                    0.999_f32
                };

                let is_vision = inspect_checkpoint_arch(
                    &cpu_spec.model_path,
                    cpu_spec.config_path.as_deref(),
                    cpu_spec.arch.as_deref(),
                )
                .0 == "vision";

                if is_vision {
                    let cpu = build_vision_embedder_from_spec(&VisionEntrySpec {
                        id: "verify-cpu".to_string(),
                        model_path: cpu_spec.model_path.clone(),
                        config_path: cpu_spec.config_path.clone(),
                        precision: Some("f32".to_string()),
                        force_cpu: Some(true),
                        adapter: None,
                    })?;
                    let gpu = build_vision_embedder_from_spec(&VisionEntrySpec {
                        id: "verify-gpu".to_string(),
                        model_path: gpu_spec.model_path.clone(),
                        config_path: gpu_spec.config_path.clone(),
                        precision: Some(precision_str.clone()),
                        force_cpu: Some(false),
                        adapter: None,
                    })?;
                    let pixels = deterministic_vision_pixels(cpu.num_channels(), cpu.image_size());
                    let expected = cpu
                        .embed_image(&pixels)
                        .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()))?;
                    let actual = gpu
                        .embed_image(&pixels)
                        .map_err(|e| embedroute_core::CoreError::InvalidConfig(e.to_string()))?;
                    let cos_sim: f32 = expected.iter().zip(actual.iter()).map(|(a, b)| a * b).sum();
                    let diff = max_abs_diff(&expected, &actual)?;
                    return Ok::<_, crate::ServerError>((
                        gpu.arch_kind(),
                        gpu.precision_kind(),
                        gpu.output_dim(),
                        gpu.adapter_name().to_string(),
                        "gpu",
                        cos_sim,
                        diff,
                        min_cos,
                    ));
                }

                let cpu = build_embedder_from_spec(base_cfg.as_deref(), &cpu_spec)?;
                let gpu = build_embedder_from_spec(base_cfg.as_deref(), &gpu_spec)?;
                let (expected, actual) = if cpu.supports_chat() {
                    let e = cpu.next_token_logits(&prompt).map_err(|err| {
                        embedroute_core::CoreError::InvalidConfig(err.to_string())
                    })?;
                    let a = gpu.next_token_logits(&prompt).map_err(|err| {
                        embedroute_core::CoreError::InvalidConfig(err.to_string())
                    })?;
                    (e, a)
                } else {
                    let e = cpu.embed(&prompt).map_err(|err| {
                        embedroute_core::CoreError::InvalidConfig(err.to_string())
                    })?;
                    let a = gpu.embed(&prompt).map_err(|err| {
                        embedroute_core::CoreError::InvalidConfig(err.to_string())
                    })?;
                    (e, a)
                };
                let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
                for (a, b) in expected.iter().zip(actual.iter()) {
                    let (af, bf) = (*a as f64, *b as f64);
                    dot += af * bf;
                    na += af * af;
                    nb += bf * bf;
                }
                let denom = na.sqrt() * nb.sqrt();
                let cos_sim = if denom > 0.0 {
                    (dot / denom) as f32
                } else {
                    0.0
                };
                let diff = max_abs_diff(&expected, &actual)?;
                Ok::<_, crate::ServerError>((
                    gpu.arch_kind(),
                    gpu.precision_kind(),
                    gpu.dim(),
                    gpu.adapter_name().to_string(),
                    gpu.backend_kind(),
                    cos_sim,
                    diff,
                    min_cos,
                ))
            })
            .await
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
            })?
            .map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
            })
        })
        .await?;

    let passed = cos_sim >= min_cos;
    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let model_label = req
        .model_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("verify-model");
    state.tasks.record(
        "verify_parity",
        model_label,
        actual_prec,
        200,
        latency_ms,
        format!("cos={cos_sim:.5}, max_diff={diff:.2e}, passed={passed}"),
    );

    Ok(Json(serde_json::json!({
        "passed": passed,
        "arch": arch,
        "precision": actual_prec,
        "dim": dim,
        "backend": backend,
        "adapter": adapter,
        "cosine_similarity": cos_sim,
        "max_abs_diff": diff,
        "min_required_cos": min_cos,
        "latency_ms": latency_ms,
    })))
}

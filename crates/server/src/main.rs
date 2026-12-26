use std::io::{BufRead, BufWriter, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use embedroute_core::{AnyTokenizer, ModelWeights, PoolingStrategy, max_abs_diff};
use embedroute_router::TextEmbedder;
use embedroute_server::backend::BertEmbedder;
use embedroute_server::{
    ModelEntrySpec, ModelRegistry, RetrievalCorpus, RetrievalMode, RetrievalRerankStrategy,
    RoutesManifest, ServerConfig, ServerRuntime, default_retrieval_corpus, load_model_weights_auto,
    load_server_components_auto, parse_weight_precision, run_benchmark_matrix,
    run_retrieval_benchmark, serve_dual_with_config,
};

fn load_config_from_env(require_routes: bool) -> Result<Option<ServerConfig>, String> {
    let Some(model_path) = std::env::var_os("EMBEDROUTE_MODEL").map(PathBuf::from) else {
        return Ok(None);
    };
    let vocab_path = if let Some(p) = std::env::var_os("EMBEDROUTE_VOCAB").map(PathBuf::from) {
        p
    } else if model_path.with_file_name("tokenizer.json").is_file() {
        model_path.with_file_name("tokenizer.json")
    } else if model_path.with_file_name("vocab.txt").is_file() {
        model_path.with_file_name("vocab.txt")
    } else {
        return Err(
            "EMBEDROUTE_VOCAB is required (no tokenizer.json or vocab.txt beside model)"
                .to_string(),
        );
    };
    let routes_path = match std::env::var_os("EMBEDROUTE_ROUTES").map(PathBuf::from) {
        Some(p) => p,
        None if !require_routes => PathBuf::new(),
        None => return Err("EMBEDROUTE_ROUTES is required".to_string()),
    };

    let http_addr =
        std::env::var("EMBEDROUTE_HTTP_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".to_string());
    let grpc_addr =
        std::env::var("EMBEDROUTE_GRPC_ADDR").unwrap_or_else(|_| "0.0.0.0:50051".to_string());
    let force_cpu = std::env::var("EMBEDROUTE_BACKEND")
        .map(|v| v.eq_ignore_ascii_case("cpu"))
        .unwrap_or(false);
    let config_path = std::env::var_os("EMBEDROUTE_CONFIG").map(PathBuf::from);
    let arch = std::env::var("EMBEDROUTE_ARCH").ok();
    let precision = std::env::var("EMBEDROUTE_PRECISION").unwrap_or_else(|_| "f32".to_string());
    let pooling = std::env::var("EMBEDROUTE_POOLING").ok().and_then(|v| {
        if v.eq_ignore_ascii_case("cls") {
            Some(PoolingStrategy::Cls)
        } else if v.eq_ignore_ascii_case("mean") {
            Some(PoolingStrategy::Mean)
        } else if v.eq_ignore_ascii_case("last_token")
            || v.eq_ignore_ascii_case("last-token")
            || v.eq_ignore_ascii_case("last")
        {
            Some(PoolingStrategy::LastToken)
        } else {
            None
        }
    });
    let max_seq_len = std::env::var("EMBEDROUTE_MAX_SEQ_LEN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(128);
    let model_name = std::env::var("EMBEDROUTE_MODEL_NAME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            model_path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty() && *s != "models")
                .or_else(|| model_path.file_stem().and_then(|s| s.to_str()))
                .unwrap_or("embedroute-model")
                .to_string()
        });
    let batch_max_size = std::env::var("EMBEDROUTE_BATCH_MAX_SIZE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(32);
    let batch_window_ms = std::env::var("EMBEDROUTE_BATCH_WINDOW_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(2);

    Ok(Some(ServerConfig {
        http_addr,
        grpc_addr,
        model_path,
        vocab_path,
        routes_path,
        config_path,
        arch,
        precision,
        pooling,
        max_seq_len,
        force_cpu,
        model_name,
        batch_max_size,
        batch_window_ms,
        query_prefix: std::env::var("EMBEDROUTE_QUERY_PREFIX").ok(),
        document_prefix: std::env::var("EMBEDROUTE_DOC_PREFIX").ok(),
        exact_cache_capacity: std::env::var("EMBEDROUTE_EXACT_CACHE_CAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok()),
        semantic_cache_capacity: std::env::var("EMBEDROUTE_SEMANTIC_CACHE_CAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok()),
        semantic_cache_threshold: std::env::var("EMBEDROUTE_SEMANTIC_CACHE_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<f32>().ok()),
        route_index_path: std::env::var_os("EMBEDROUTE_ROUTE_INDEX").map(PathBuf::from),
        route_state_path: std::env::var_os("EMBEDROUTE_ROUTE_STATE_PATH").map(PathBuf::from),
        max_inflight: Some(
            std::env::var("EMBEDROUTE_MAX_INFLIGHT")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(256),
        ),
        request_timeout_ms: Some(
            std::env::var("EMBEDROUTE_REQUEST_TIMEOUT_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(30_000),
        ),
        api_key: std::env::var("EMBEDROUTE_API_KEY").ok(),
        admin_key: std::env::var("EMBEDROUTE_ADMIN_KEY").ok(),
        ivf_clusters: std::env::var("EMBEDROUTE_IVF_CLUSTERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok()),
        ivf_nprobe: std::env::var("EMBEDROUTE_IVF_NPROBE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok()),
        models_config_path: std::env::var_os("EMBEDROUTE_MODELS_CONFIG").map(PathBuf::from),
        batch_max_tokens: std::env::var("EMBEDROUTE_BATCH_MAX_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok()),
        max_loaded_models: std::env::var("EMBEDROUTE_MAX_LOADED_MODELS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok()),
        hybrid_alpha: std::env::var("EMBEDROUTE_HYBRID_ALPHA")
            .ok()
            .and_then(|v| v.parse::<f32>().ok()),
        rate_limit_rps: std::env::var("EMBEDROUTE_RATE_LIMIT_RPS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok()),
        cors_origins: std::env::var("EMBEDROUTE_CORS_ORIGINS").ok(),
        enable_studio: std::env::var("EMBEDROUTE_ENABLE_STUDIO")
            .ok()
            .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" => Some(true),
                "0" | "false" | "no" => Some(false),
                _ => None,
            }),
        metrics_protect: std::env::var("EMBEDROUTE_METRICS_PROTECT")
            .ok()
            .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" => Some(true),
                "0" | "false" | "no" => Some(false),
                _ => None,
            }),
        max_body_mb: std::env::var("EMBEDROUTE_MAX_BODY_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok()),
        models_dir: std::env::var_os("EMBEDROUTE_MODELS_DIR").map(PathBuf::from),
    }))
}

fn build_verify_embedder(
    cfg: &ServerConfig,
    weights: ModelWeights,
    tokenizer: Arc<AnyTokenizer>,
    force_cpu: bool,
) -> Result<BertEmbedder, String> {
    let precision = parse_weight_precision(&cfg.precision).map_err(|e| e.to_string())?;
    BertEmbedder::from_model_weights(
        weights,
        tokenizer,
        cfg.max_seq_len,
        &cfg.model_name,
        precision,
        force_cpu,
    )
    .map_err(|e| e.to_string())
}

fn flush_embedder_pipeline_cache(embedder: &BertEmbedder) {
    if let Some(gpu_ctx) = embedder.gpu_context()
        && let Err(err) = gpu_ctx.flush_pipeline_cache()
    {
        tracing::warn!(
            error = %err,
            pipeline_cache_status = gpu_ctx.pipeline_cache_status,
            "failed to persist wgpu pipeline cache"
        );
    }
}

fn run_verify(cfg: &ServerConfig) -> Result<(), String> {
    let weights = load_model_weights_auto(cfg).map_err(|e| e.to_string())?;
    let arch = match &weights {
        ModelWeights::Bert(b) if b.config.position_offset > 0 => "roberta",
        ModelWeights::Bert(_) => "bert",
        ModelWeights::Nomic(_) => "nomic_bert",
        ModelWeights::ModernBert(m) if m.config.is_causal => "causal_decoder",
        ModelWeights::ModernBert(_) => "modernbert",
    };
    let tokenizer = Arc::new(AnyTokenizer::from_file(&cfg.vocab_path).map_err(|e| e.to_string())?);
    let cpu = build_verify_embedder(cfg, weights.clone(), tokenizer.clone(), true)?;
    let target = build_verify_embedder(cfg, weights, tokenizer, cfg.force_cpu)?;

    let prompt = "EmbedRoute hardware-agnostic verification prompt";
    let expected = cpu.embed(prompt).map_err(|e| e.to_string())?;
    let actual = target.embed(prompt).map_err(|e| e.to_string())?;
    let cos_sim: f32 = expected.iter().zip(actual.iter()).map(|(a, b)| a * b).sum();
    let diff = max_abs_diff(&expected, &actual).map_err(|e| e.to_string())?;
    let min_cos = if cfg.precision.eq_ignore_ascii_case("i4")
        || cfg.precision.eq_ignore_ascii_case("i4_packed")
        || cfg.precision.eq_ignore_ascii_case("q4_k")
        || cfg.precision.eq_ignore_ascii_case("q4k")
    {
        0.95_f32
    } else if cfg.precision.eq_ignore_ascii_case("i8")
        || cfg.precision.eq_ignore_ascii_case("i8_packed")
    {
        0.99_f32
    } else {
        0.999_f32
    };
    let report = serde_json::json!({
        "model": target.model_name(),
        "arch": arch,
        "backend": target.backend_kind(),
        "adapter": target.adapter_name(),
        "precision": target.precision_kind(),
        "dim": target.dim(),
        "cosine_similarity": cos_sim,
        "max_abs_diff": diff,
        "passed": cos_sim >= min_cos,
    });
    println!("{report}");
    flush_embedder_pipeline_cache(&target);
    if cos_sim < min_cos {
        return Err(format!(
            "cosine similarity {cos_sim} below threshold {min_cos}"
        ));
    }
    Ok(())
}

fn run_eval_routes(cfg: &ServerConfig) -> Result<(), String> {
    let (router, embedder) = load_server_components_auto(cfg).map_err(|e| e.to_string())?;
    let manifest_bytes = std::fs::read(&cfg.routes_path).map_err(|e| e.to_string())?;
    let manifest: RoutesManifest =
        serde_json::from_slice(&manifest_bytes).map_err(|e| e.to_string())?;

    let mut total = 0_usize;
    let mut correct = 0_usize;
    let start = Instant::now();
    for route in &manifest.routes {
        for utterance in &route.utterances {
            total += 1;
            let decision = router.route(utterance).map_err(|e| e.to_string())?;
            if decision.matched && decision.route == route.name {
                correct += 1;
            }
        }
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let accuracy = if total == 0 {
        0.0
    } else {
        correct as f64 / total as f64
    };
    println!(
        "{}",
        serde_json::json!({
            "model": embedder.model_name(),
            "backend": embedder.backend_kind(),
            "precision": embedder.precision_kind(),
            "routes": manifest.routes.len(),
            "utterances": total,
            "correct": correct,
            "accuracy": accuracy,
            "elapsed_ms": elapsed_ms,
        })
    );
    Ok(())
}

fn run_bench(cfg: &ServerConfig, iters: usize) -> Result<(), String> {
    let weights = load_model_weights_auto(cfg).map_err(|e| e.to_string())?;
    let tokenizer = Arc::new(AnyTokenizer::from_file(&cfg.vocab_path).map_err(|e| e.to_string())?);
    let embedder = build_verify_embedder(cfg, weights, tokenizer, cfg.force_cpu)?;
    let iters = iters.max(1);
    let sample = "Compile hardware-agnostic WGSL compute shaders on Vulkan and Metal";

    for _ in 0..3 {
        let _ = embedder.embed(sample).map_err(|e| e.to_string())?;
    }

    let mut samples_ms = Vec::with_capacity(iters);
    let wall_start = Instant::now();
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = embedder.embed(sample).map_err(|e| e.to_string())?;
        samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_secs = wall_start.elapsed().as_secs_f64().max(1e-9);
    samples_ms.sort_by(f64::total_cmp);
    let p50 = samples_ms[samples_ms.len() / 2];
    let p95 = samples_ms[(samples_ms.len() * 95 / 100).min(samples_ms.len() - 1)];

    println!(
        "{}",
        serde_json::json!({
            "model": embedder.model_name(),
            "backend": embedder.backend_kind(),
            "adapter": embedder.adapter_name(),
            "precision": embedder.precision_kind(),
            "iters": iters,
            "p50_ms": p50,
            "p95_ms": p95,
            "vec_per_sec": (iters as f64) / total_secs,
        })
    );
    flush_embedder_pipeline_cache(&embedder);
    Ok(())
}

fn run_bench_matrix(cfg: &ServerConfig, iters: usize) -> Result<(), String> {
    let spec = ModelEntrySpec {
        id: cfg.model_name.clone(),
        model_path: cfg.model_path.clone(),
        vocab_path: Some(cfg.vocab_path.clone()),
        config_path: cfg.config_path.clone(),
        arch: cfg.arch.clone(),
        precision: Some(cfg.precision.clone()),
        pooling: cfg.pooling,
        max_seq_len: Some(cfg.max_seq_len),
        force_cpu: Some(cfg.force_cpu),
        adapter: None,
    };
    let precisions = ["f32", "f16", "f16_hw", "i8", "i4"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let report = run_benchmark_matrix(Some(cfg), &spec, &precisions, &[1, 8, 32], iters, true)
        .map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{json}");
    println!("\n{}", report.markdown);
    Ok(())
}

struct BenchRetrievalArgs {
    corpus_path: Option<PathBuf>,
    iters: usize,
    rerank: RetrievalRerankStrategy,
    rerank_top_k: usize,
    include_cpu: bool,
    precisions: Option<Vec<String>>,
}

fn parse_precisions_list(val: &str) -> Result<Vec<String>, String> {
    let list: Vec<String> = val
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if list.is_empty() {
        return Err(
            "--precisions requires at least one precision (e.g. f32,f16_hw,i8,i4,q4_k)".to_string(),
        );
    }
    Ok(list)
}

fn parse_bench_retrieval_args(
    args: impl IntoIterator<Item = String>,
) -> Result<BenchRetrievalArgs, String> {
    let mut iter = args.into_iter();
    let mut corpus_path: Option<PathBuf> = None;
    let mut iters: Option<usize> = None;
    let mut rerank = RetrievalRerankStrategy::None;
    let mut rerank_top_k: usize = 20;
    let mut include_cpu = true;
    let mut precisions: Option<Vec<String>> = None;

    while let Some(arg) = iter.next() {
        if let Some(val) = arg.strip_prefix("--rerank=") {
            rerank = val.parse::<RetrievalRerankStrategy>()?;
        } else if arg == "--rerank" {
            let val = iter.next().ok_or_else(|| {
                "--rerank requires a value (none|cross_encoder|maxsim)".to_string()
            })?;
            rerank = val.parse::<RetrievalRerankStrategy>()?;
        } else if let Some(val) = arg.strip_prefix("--rerank-top-k=") {
            rerank_top_k = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --rerank-top-k value '{val}'"))?;
        } else if arg == "--rerank-top-k" {
            let val = iter
                .next()
                .ok_or_else(|| "--rerank-top-k requires a positive integer".to_string())?;
            rerank_top_k = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --rerank-top-k value '{val}'"))?;
        } else if let Some(val) = arg.strip_prefix("--precisions=") {
            precisions = Some(parse_precisions_list(val)?);
        } else if arg == "--precisions" {
            let val = iter
                .next()
                .ok_or_else(|| "--precisions requires a comma-separated list".to_string())?;
            precisions = Some(parse_precisions_list(&val)?);
        } else if arg == "--skip-cpu" {
            include_cpu = false;
        } else if arg.starts_with('-') {
            return Err(format!("unknown bench-retrieval flag '{arg}'"));
        } else if corpus_path.is_none() && iters.is_none() {
            if let Ok(n) = arg.parse::<usize>() {
                iters = Some(n);
            } else {
                corpus_path = Some(PathBuf::from(arg));
            }
        } else if iters.is_none() {
            iters = Some(
                arg.parse::<usize>()
                    .map_err(|_| format!("invalid iters value '{arg}'"))?,
            );
        } else {
            return Err(format!("unexpected bench-retrieval argument '{arg}'"));
        }
    }

    Ok(BenchRetrievalArgs {
        corpus_path,
        iters: iters.unwrap_or(3),
        rerank,
        rerank_top_k,
        include_cpu,
        precisions,
    })
}

fn run_bench_retrieval(cfg: &ServerConfig, args: BenchRetrievalArgs) -> Result<(), String> {
    let corpus: RetrievalCorpus = match args.corpus_path {
        Some(path) => {
            let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
            serde_json::from_slice(&bytes).map_err(|e| e.to_string())?
        }
        None => default_retrieval_corpus(),
    };
    let rerank_top_k = args.rerank_top_k.clamp(1, corpus.documents.len().max(1));
    let spec = ModelEntrySpec {
        id: cfg.model_name.clone(),
        model_path: cfg.model_path.clone(),
        vocab_path: Some(cfg.vocab_path.clone()),
        config_path: cfg.config_path.clone(),
        arch: cfg.arch.clone(),
        precision: Some(cfg.precision.clone()),
        pooling: cfg.pooling,
        max_seq_len: Some(cfg.max_seq_len),
        force_cpu: Some(cfg.force_cpu),
        adapter: None,
    };
    let precisions = args.precisions.unwrap_or_else(|| {
        ["f32", "f16", "f16_hw", "i8", "i4"]
            .into_iter()
            .map(str::to_string)
            .collect()
    });
    let modes = [
        RetrievalMode::Dense,
        RetrievalMode::Ivf {
            clusters: 4,
            nprobe: 2,
        },
        RetrievalMode::Hybrid { alpha: 0.35 },
    ];
    let report = run_retrieval_benchmark(
        Some(cfg),
        &spec,
        &precisions,
        &modes,
        &corpus,
        args.iters,
        args.include_cpu,
        args.rerank,
        rerank_top_k,
    )
    .map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{json}");
    println!("\n{}", report.markdown);
    Ok(())
}

fn print_usage() {
    println!(
        "embedroute-server [serve | verify | eval-routes | bench [iters] | bench-matrix [iters] | bench-retrieval [corpus.json] [iters] [--rerank none|cross_encoder|maxsim] [--rerank-top-k N] [--precisions list] [--skip-cpu] | embed-batch --input <in.jsonl> --output <out.jsonl> [--batch-size N] [--text-field text] [--id-field id] [--dimensions D] | --help]\n\
         Environment: EMBEDROUTE_MODEL, EMBEDROUTE_VOCAB, EMBEDROUTE_ROUTES, EMBEDROUTE_ROUTE_STATE_PATH, EMBEDROUTE_API_KEY, EMBEDROUTE_ADMIN_KEY, EMBEDROUTE_PRECISION (f32|f16|f16_hw|i8|i4|q4_k)"
    );
}

struct EmbedBatchArgs {
    input: PathBuf,
    output: PathBuf,
    batch_size: usize,
    text_field: String,
    id_field: String,
    dimensions: Option<usize>,
}

fn parse_embed_batch_args(
    args: impl IntoIterator<Item = String>,
) -> Result<EmbedBatchArgs, String> {
    let mut iter = args.into_iter();
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut batch_size: usize = 32;
    let mut text_field = "text".to_string();
    let mut id_field = "id".to_string();
    let mut dimensions: Option<usize> = None;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--input" | "-i" => {
                input =
                    Some(PathBuf::from(iter.next().ok_or_else(|| {
                        "--input requires a JSONL path".to_string()
                    })?));
            }
            "--output" | "-o" => {
                output =
                    Some(PathBuf::from(iter.next().ok_or_else(|| {
                        "--output requires a JSONL path".to_string()
                    })?));
            }
            "--batch-size" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--batch-size requires a positive integer".to_string())?;
                batch_size = raw
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --batch-size '{raw}'"))?;
            }
            "--text-field" => {
                text_field = iter
                    .next()
                    .ok_or_else(|| "--text-field requires a field name".to_string())?;
            }
            "--id-field" => {
                id_field = iter
                    .next()
                    .ok_or_else(|| "--id-field requires a field name".to_string())?;
            }
            "--dimensions" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--dimensions requires a positive integer".to_string())?;
                dimensions = Some(
                    raw.parse::<usize>()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| format!("invalid --dimensions '{raw}'"))?,
                );
            }
            other => return Err(format!("unknown embed-batch argument '{other}'")),
        }
    }

    Ok(EmbedBatchArgs {
        input: input.ok_or_else(|| "embed-batch requires --input <in.jsonl>".to_string())?,
        output: output.ok_or_else(|| "embed-batch requires --output <out.jsonl>".to_string())?,
        batch_size,
        text_field,
        id_field,
        dimensions,
    })
}

fn run_embed_batch(cfg: &ServerConfig, args: EmbedBatchArgs) -> Result<(), String> {
    let spec = ModelEntrySpec {
        id: cfg.model_name.clone(),
        model_path: cfg.model_path.clone(),
        vocab_path: Some(cfg.vocab_path.clone()),
        config_path: cfg.config_path.clone(),
        arch: cfg.arch.clone(),
        precision: Some(cfg.precision.clone()),
        pooling: cfg.pooling,
        max_seq_len: Some(cfg.max_seq_len),
        force_cpu: Some(cfg.force_cpu),
        adapter: None,
    };
    let embedder =
        embedroute_server::build_embedder_from_spec(Some(cfg), &spec).map_err(|e| e.to_string())?;
    let model_dim = embedder.dim();
    let in_file = std::fs::File::open(&args.input)
        .map_err(|e| format!("failed to open '{}': {e}", args.input.display()))?;
    if let Some(parent) = args.output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let out_file = std::fs::File::create(&args.output)
        .map_err(|e| format!("failed to create '{}': {e}", args.output.display()))?;
    let reader = std::io::BufReader::new(in_file);
    let mut writer = BufWriter::new(out_file);

    let mut batch_ids: Vec<serde_json::Value> = Vec::with_capacity(args.batch_size);
    let mut batch_texts: Vec<String> = Vec::with_capacity(args.batch_size);
    let mut total = 0_usize;
    let start = Instant::now();

    let flush_batch = |ids: &mut Vec<serde_json::Value>,
                       texts: &mut Vec<String>,
                       writer: &mut BufWriter<std::fs::File>,
                       total: &mut usize|
     -> Result<(), String> {
        if texts.is_empty() {
            return Ok(());
        }
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let raw_vecs = embedder.embed_batch(&refs).map_err(|e| e.to_string())?;
        let vecs = embedroute_server::apply_matryoshka(raw_vecs, args.dimensions, model_dim)?;
        for (id, emb) in ids.drain(..).zip(vecs) {
            let line = serde_json::json!({ "id": id, "embedding": emb });
            serde_json::to_writer(&mut *writer, &line).map_err(|e| e.to_string())?;
            writer.write_all(b"\n").map_err(|e| e.to_string())?;
            *total += 1;
        }
        texts.clear();
        writer.flush().map_err(|e| e.to_string())?;
        Ok(())
    };

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = if line_no == 0 {
            line.trim_start_matches('\u{feff}').trim()
        } else {
            line.trim()
        };
        if trimmed.is_empty() {
            continue;
        }
        let obj: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON on line {}: {e}", line_no + 1))?;
        let text = obj
            .get(&args.text_field)
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                format!(
                    "missing string field '{}' on line {}",
                    args.text_field,
                    line_no + 1
                )
            })?
            .to_string();
        let id = obj
            .get(&args.id_field)
            .cloned()
            .unwrap_or_else(|| serde_json::Value::from(line_no));
        batch_ids.push(id);
        batch_texts.push(text);
        if batch_texts.len() >= args.batch_size {
            flush_batch(&mut batch_ids, &mut batch_texts, &mut writer, &mut total)?;
        }
    }
    flush_batch(&mut batch_ids, &mut batch_texts, &mut writer, &mut total)?;
    let elapsed_s = start.elapsed().as_secs_f64();
    let vec_per_s = if elapsed_s > 0.0 {
        total as f64 / elapsed_s
    } else {
        0.0
    };
    tracing::info!(
        input = %args.input.display(),
        output = %args.output.display(),
        records = total,
        batch_size = args.batch_size,
        elapsed_s,
        vec_per_s,
        "completed streaming embed-batch"
    );
    println!(
        "{{\"records\":{total},\"elapsed_s\":{elapsed_s:.3},\"vec_per_s\":{vec_per_s:.1},\"output\":\"{}\"}}",
        args.output.display().to_string().replace('\\', "\\\\")
    );
    Ok(())
}

#[tokio::main]
async fn main() {
    embedroute_server::otel::init_tracing();

    let mut args = std::env::args().skip(1);
    let subcmd = args.next();
    if matches!(subcmd.as_deref(), Some("help" | "--help" | "-h")) {
        print_usage();
        return;
    }

    let require_routes = matches!(subcmd.as_deref(), None | Some("serve" | "eval-routes"));
    let cfg = match load_config_from_env(require_routes) {
        Ok(Some(c)) => c,
        Ok(None) => {
            tracing::info!(
                "set EMBEDROUTE_MODEL, EMBEDROUTE_VOCAB, and EMBEDROUTE_ROUTES to start the server"
            );
            return;
        }
        Err(msg) => {
            tracing::error!("{msg}");
            std::process::exit(1);
        }
    };

    match subcmd.as_deref() {
        Some("verify") => {
            if let Err(err) = run_verify(&cfg) {
                tracing::error!(error = %err, "verification failed");
                std::process::exit(1);
            }
            return;
        }
        Some("eval-routes") => {
            if let Err(err) = run_eval_routes(&cfg) {
                tracing::error!(error = %err, "route evaluation failed");
                std::process::exit(1);
            }
            return;
        }
        Some("bench") => {
            let iters = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20);
            if let Err(err) = run_bench(&cfg, iters) {
                tracing::error!(error = %err, "benchmark failed");
                std::process::exit(1);
            }
            return;
        }
        Some("bench-matrix") => {
            let iters = args
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            if let Err(err) = run_bench_matrix(&cfg, iters) {
                tracing::error!(error = %err, "benchmark matrix failed");
                std::process::exit(1);
            }
            return;
        }
        Some("bench-retrieval") => {
            let parsed = match parse_bench_retrieval_args(args) {
                Ok(parsed) => parsed,
                Err(err) => {
                    tracing::error!(error = %err, "invalid bench-retrieval arguments");
                    print_usage();
                    std::process::exit(1);
                }
            };
            if let Err(err) = run_bench_retrieval(&cfg, parsed) {
                tracing::error!(error = %err, "retrieval benchmark failed");
                std::process::exit(1);
            }
            return;
        }
        Some("embed-batch") => {
            let parsed = match parse_embed_batch_args(args) {
                Ok(parsed) => parsed,
                Err(err) => {
                    tracing::error!(error = %err, "invalid embed-batch arguments");
                    print_usage();
                    std::process::exit(1);
                }
            };
            if let Err(err) = run_embed_batch(&cfg, parsed) {
                tracing::error!(error = %err, "embed-batch failed");
                std::process::exit(1);
            }
            return;
        }
        None | Some("serve") => {}
        Some(other) => {
            tracing::error!("unknown subcommand '{other}'");
            print_usage();
            std::process::exit(1);
        }
    }

    let init_start = Instant::now();
    let (router, embedder) = load_server_components_auto(&cfg).unwrap_or_else(|e| {
        tracing::error!(error = %e, "failed to load model or routes");
        std::process::exit(1);
    });
    let init_ms = init_start.elapsed().as_secs_f64() * 1000.0;
    if let Some(gpu_ctx) = embedder.gpu_context() {
        if let Err(err) = gpu_ctx.flush_pipeline_cache() {
            tracing::warn!(
                error = %err,
                pipeline_cache_status = gpu_ctx.pipeline_cache_status,
                init_ms,
                "failed to persist wgpu pipeline cache"
            );
        } else {
            tracing::info!(
                pipeline_cache_status = gpu_ctx.pipeline_cache_status,
                init_ms,
                "initialized model with pipeline cache status"
            );
        }
    }

    let http_addr: SocketAddr = cfg.http_addr.parse().unwrap_or_else(|e| {
        tracing::error!(addr = %cfg.http_addr, error = %e, "invalid EMBEDROUTE_HTTP_ADDR");
        std::process::exit(1);
    });
    let grpc_addr: SocketAddr = cfg.grpc_addr.parse().unwrap_or_else(|e| {
        tracing::error!(addr = %cfg.grpc_addr, error = %e, "invalid EMBEDROUTE_GRPC_ADDR");
        std::process::exit(1);
    });
    let runtime = ServerRuntime::from_config(&cfg);
    let registry = ModelRegistry::with_capacity(embedder.clone(), cfg.max_loaded_models);
    if let Some(models_path) = &cfg.models_config_path {
        match registry.register_manifest_file(&cfg, models_path) {
            Ok(extra) => tracing::info!(extra_models = extra, "loaded additional registry models"),
            Err(err) => {
                tracing::error!(error = %err, "failed to load EMBEDROUTE_MODELS_CONFIG");
                std::process::exit(1);
            }
        }
    }

    tracing::info!(
        %http_addr,
        %grpc_addr,
        backend = embedder.backend_kind(),
        arch = embedder.arch_kind(),
        precision = embedder.precision_kind(),
        adapter = embedder.adapter_name(),
        models = ?registry.list(),
        auth_enabled = runtime.api_key.is_some(),
        "starting embedroute dual HTTP/gRPC server"
    );

    let base_cfg = Arc::new(cfg.clone());
    if let Err(err) = serve_dual_with_config(
        http_addr,
        grpc_addr,
        router,
        registry,
        Some(cfg.routes_path),
        runtime,
        Some(base_cfg),
    )
    .await
    {
        tracing::error!(error = %err, "server exited with error");
        std::process::exit(1);
    }
}

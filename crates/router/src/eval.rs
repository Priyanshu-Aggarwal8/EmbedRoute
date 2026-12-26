use std::collections::HashSet;
use std::time::Instant;

use embedroute_core::l2_normalize_cpu;
use serde::{Deserialize, Serialize};

use crate::{IvfIndex, RouteDefinition, RouterError, SparseIndex, TextEmbedder};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalDocument {
    pub id: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalQuery {
    pub query: String,
    pub relevant_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalCorpus {
    pub documents: Vec<RetrievalDocument>,
    pub queries: Vec<RetrievalQuery>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RetrievalMode {
    Dense,
    Ivf {
        clusters: usize,
        nprobe: usize,
    },
    Hybrid {
        alpha: f32,
    },
    IvfHybrid {
        clusters: usize,
        nprobe: usize,
        alpha: f32,
    },
}

impl RetrievalMode {
    pub fn label(&self) -> String {
        match *self {
            Self::Dense => "dense".to_string(),
            Self::Ivf { clusters, nprobe } => format!("ivf(c={clusters},p={nprobe})"),
            Self::Hybrid { alpha } => format!("hybrid(a={alpha:.2})"),
            Self::IvfHybrid {
                clusters,
                nprobe,
                alpha,
            } => format!("ivf_hybrid(c={clusters},p={nprobe},a={alpha:.2})"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalRerankStrategy {
    #[default]
    None,
    CrossEncoder,
    #[serde(alias = "maxsim")]
    MaxSim,
}

impl RetrievalRerankStrategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::CrossEncoder => "cross_encoder",
            Self::MaxSim => "maxsim",
        }
    }
}

impl std::str::FromStr for RetrievalRerankStrategy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "cross_encoder" | "cross-encoder" => Ok(Self::CrossEncoder),
            "maxsim" => Ok(Self::MaxSim),
            other => Err(format!(
                "invalid rerank strategy '{other}' (expected none, cross_encoder, or maxsim)"
            )),
        }
    }
}

pub trait RetrievalReranker: Send + Sync {
    fn rerank_candidates(
        &self,
        query: &str,
        documents: &[String],
        top_k: usize,
        strategy: RetrievalRerankStrategy,
    ) -> Result<Vec<(usize, f32)>, RouterError>;
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RetrievalQualityMetrics {
    pub recall_at_1: f64,
    pub recall_at_5: f64,
    pub recall_at_10: f64,
    pub ndcg_at_10: f64,
    pub mrr: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalStageReport {
    pub stage: String,
    pub quality: RetrievalQualityMetrics,
    pub delta_vs_first_stage: RetrievalQualityMetrics,
    pub p50_ms: f64,
    pub p95_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalEvalOutput {
    pub mode: String,
    pub documents: usize,
    pub queries: usize,
    pub iters: usize,
    pub quality: RetrievalQualityMetrics,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub queries_per_sec: f64,
    pub index_bytes: usize,
    pub process_rss_bytes: Option<u64>,
    #[serde(default)]
    pub stages: Vec<RetrievalStageReport>,
}

pub fn recall_at_k(ranked_ids: &[String], relevant: &HashSet<&str>, k: usize) -> f64 {
    if relevant.is_empty() || k == 0 {
        return 0.0;
    }
    let hits = ranked_ids
        .iter()
        .take(k)
        .filter(|id| relevant.contains(id.as_str()))
        .count();
    hits as f64 / relevant.len() as f64
}

pub fn ndcg_at_k(ranked_ids: &[String], relevant: &HashSet<&str>, k: usize) -> f64 {
    if relevant.is_empty() || k == 0 {
        return 0.0;
    }
    let dcg: f64 = ranked_ids
        .iter()
        .take(k)
        .enumerate()
        .filter(|(_, id)| relevant.contains(id.as_str()))
        .map(|(idx, _)| 1.0 / ((idx as f64) + 2.0).log2())
        .sum();
    let ideal_hits = relevant.len().min(k);
    let idcg: f64 = (0..ideal_hits)
        .map(|idx| 1.0 / ((idx as f64) + 2.0).log2())
        .sum();
    if idcg == 0.0 { 0.0 } else { dcg / idcg }
}

pub fn reciprocal_rank(ranked_ids: &[String], relevant: &HashSet<&str>) -> f64 {
    if relevant.is_empty() {
        return 0.0;
    }
    ranked_ids
        .iter()
        .position(|id| relevant.contains(id.as_str()))
        .map_or(0.0, |idx| 1.0 / ((idx as f64) + 1.0))
}

pub fn evaluate_ranked_lists(
    queries: &[RetrievalQuery],
    ranked_per_query: &[Vec<String>],
) -> RetrievalQualityMetrics {
    if queries.is_empty() || queries.len() != ranked_per_query.len() {
        return RetrievalQualityMetrics::default();
    }
    let mut r1 = 0.0;
    let mut r5 = 0.0;
    let mut r10 = 0.0;
    let mut ndcg10 = 0.0;
    let mut mrr = 0.0;
    for (q, ranked) in queries.iter().zip(ranked_per_query.iter()) {
        let rel: HashSet<&str> = q.relevant_ids.iter().map(String::as_str).collect();
        r1 += recall_at_k(ranked, &rel, 1);
        r5 += recall_at_k(ranked, &rel, 5);
        r10 += recall_at_k(ranked, &rel, 10);
        ndcg10 += ndcg_at_k(ranked, &rel, 10);
        mrr += reciprocal_rank(ranked, &rel);
    }
    let n = queries.len() as f64;
    RetrievalQualityMetrics {
        recall_at_1: r1 / n,
        recall_at_5: r5 / n,
        recall_at_10: r10 / n,
        ndcg_at_10: ndcg10 / n,
        mrr: mrr / n,
    }
}

pub fn process_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    }
    #[cfg(target_os = "windows")]
    {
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
        let ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        (ok != 0).then_some(counters.working_set_size as u64)
    }
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        #[derive(Default)]
        struct TimeValue {
            seconds: i32,
            microseconds: i32,
        }

        #[repr(C)]
        #[derive(Default)]
        struct MachTaskBasicInfo {
            virtual_size: u64,
            resident_size: u64,
            resident_size_max: u64,
            user_time: TimeValue,
            system_time: TimeValue,
            policy: i32,
            suspend_count: i32,
        }

        #[link(name = "System")]
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn task_info(
                target_task: u32,
                flavor: u32,
                task_info_out: *mut i32,
                task_info_out_cnt: *mut u32,
            ) -> i32;
        }

        const MACH_TASK_BASIC_INFO: u32 = 20;
        let mut info = MachTaskBasicInfo::default();
        let mut count =
            (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;
        let kr = unsafe {
            task_info(
                mach_task_self_,
                MACH_TASK_BASIC_INFO,
                (&mut info as *mut MachTaskBasicInfo).cast::<i32>(),
                &mut count,
            )
        };
        (kr == 0).then_some(info.resident_size)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        None
    }
}

pub fn default_retrieval_corpus() -> RetrievalCorpus {
    let docs = [
        (
            "wgsl_vulkan",
            "WGSL compute shaders run across Vulkan Metal and DirectX 12 GPUs via wgpu without CUDA lock-in.",
        ),
        (
            "lavapipe_ci",
            "Mesa Lavapipe software Vulkan tests run sequentially with RUST_TEST_THREADS set to 1 to avoid LLVM races.",
        ),
        (
            "naga_validation",
            "naga translates every WGSL shader to SPIR-V MSL and HLSL in continuous integration.",
        ),
        (
            "f16_packing",
            "Half precision weights and KV pages pack two f16 floats into one u32 word using pack2x16float.",
        ),
        (
            "q4_k_quant",
            "GGUF Q4_K super-block quantization compresses neural network weights with native WGSL matmul shaders.",
        ),
        (
            "i8_quant",
            "Symmetric per-column INT8 quantization cuts weight buffer memory by four times compared to f32.",
        ),
        (
            "semantic_cache",
            "Exact L1 cache and semantic L1.5 cosine similarity cache avoid redundant embedding inference calls.",
        ),
        (
            "ivf_index",
            "Spherical K-Means IVF clustering partitions utterance embeddings into coarse buckets for fast lookup.",
        ),
        (
            "hybrid_bm25",
            "Hybrid BM25 lexical scoring blends sparse term matches with dense cosine vectors for exact identifiers.",
        ),
        (
            "paged_kv",
            "vLLM style PagedAttention allocates fixed size KV cache blocks with prefix fork sharing across sequences.",
        ),
        (
            "colbert_maxsim",
            "ColBERT late interaction MaxSim reranking scores token level query document similarity on GPU.",
        ),
        (
            "cross_encoder",
            "Cross encoder reranking pairs query and document tokens through a single classification logit head.",
        ),
        (
            "route_reload",
            "Atomic temp file sync and rename with generation fenced tombstones prevent stale updates after restart.",
        ),
        (
            "grpc_http",
            "Dual Axum HTTP and Tonic gRPC server exposes OpenAI compatible embeddings routing and health probes.",
        ),
        (
            "rate_limit",
            "Token bucket rate limiting bearer authentication CORS headers and request IDs protect gateway traffic.",
        ),
        (
            "wordpiece_bpe",
            "Pure Rust HuggingFace tokenizer supports WordPiece byte level BPE and SentencePiece Unigram models.",
        ),
    ];
    let queries = [
        (
            "cross vendor GPU shaders without CUDA",
            vec!["wgsl_vulkan", "naga_validation"],
        ),
        (
            "compress model weights with INT8 or Q4_K quantization",
            vec!["i8_quant", "q4_k_quant"],
        ),
        (
            "avoid recomputing repeated or similar embedding queries",
            vec!["semantic_cache"],
        ),
        (
            "combine lexical BM25 keyword scores with dense embeddings",
            vec!["hybrid_bm25"],
        ),
        (
            "prevent delayed stale route updates and tombstones after restart",
            vec!["route_reload"],
        ),
        (
            "KV cache block allocator for transformer decoding",
            vec!["paged_kv", "f16_packing"],
        ),
        (
            "rerank query document pairs using MaxSim or cross encoder",
            vec!["colbert_maxsim", "cross_encoder"],
        ),
        (
            "OpenAI compatible HTTP and gRPC API gateway with auth",
            vec!["grpc_http", "rate_limit"],
        ),
    ];
    RetrievalCorpus {
        documents: docs
            .into_iter()
            .map(|(id, text)| RetrievalDocument {
                id: id.to_string(),
                text: text.to_string(),
            })
            .collect(),
        queries: queries
            .into_iter()
            .map(|(q, ids)| RetrievalQuery {
                query: q.to_string(),
                relevant_ids: ids.into_iter().map(str::to_string).collect(),
            })
            .collect(),
    }
}

fn quality_delta(
    stage: RetrievalQualityMetrics,
    first_stage: RetrievalQualityMetrics,
) -> RetrievalQualityMetrics {
    RetrievalQualityMetrics {
        recall_at_1: stage.recall_at_1 - first_stage.recall_at_1,
        recall_at_5: stage.recall_at_5 - first_stage.recall_at_5,
        recall_at_10: stage.recall_at_10 - first_stage.recall_at_10,
        ndcg_at_10: stage.ndcg_at_10 - first_stage.ndcg_at_10,
        mrr: stage.mrr - first_stage.mrr,
    }
}

pub fn evaluate_retrieval_corpus(
    embedder: &dyn TextEmbedder,
    corpus: &RetrievalCorpus,
    mode: RetrievalMode,
    iters: usize,
) -> Result<RetrievalEvalOutput, RouterError> {
    evaluate_retrieval_corpus_with_reranker(
        embedder,
        corpus,
        mode,
        iters,
        None,
        RetrievalRerankStrategy::None,
        0,
    )
}

pub fn embed_corpus_matrix(
    embedder: &dyn TextEmbedder,
    corpus: &RetrievalCorpus,
) -> Result<Vec<f32>, RouterError> {
    if corpus.documents.is_empty() {
        return Err(RouterError::EmptyRoutes);
    }
    let dim = embedder.dim();
    if dim == 0 {
        return Err(RouterError::EmbeddingDimMismatch {
            expected: 1,
            actual: 0,
        });
    }
    let doc_refs: Vec<&str> = corpus.documents.iter().map(|d| d.text.as_str()).collect();
    let doc_vecs = embedder.embed_batch(&doc_refs)?;
    if doc_vecs.len() != corpus.documents.len() {
        return Err(RouterError::EmbedFailed(format!(
            "batch embed returned {} vectors for {} documents",
            doc_vecs.len(),
            corpus.documents.len()
        )));
    }
    let mut doc_matrix = Vec::with_capacity(doc_vecs.len() * dim);
    for raw in doc_vecs {
        if raw.len() != dim {
            return Err(RouterError::EmbeddingDimMismatch {
                expected: dim,
                actual: raw.len(),
            });
        }
        let norm = l2_normalize_cpu(&raw);
        doc_matrix.extend_from_slice(&norm);
    }
    Ok(doc_matrix)
}

pub fn evaluate_retrieval_corpus_with_reranker(
    embedder: &dyn TextEmbedder,
    corpus: &RetrievalCorpus,
    mode: RetrievalMode,
    iters: usize,
    reranker: Option<&dyn RetrievalReranker>,
    rerank_strategy: RetrievalRerankStrategy,
    rerank_top_k: usize,
) -> Result<RetrievalEvalOutput, RouterError> {
    let doc_matrix = embed_corpus_matrix(embedder, corpus)?;
    evaluate_retrieval_corpus_with_matrix(
        embedder,
        corpus,
        &doc_matrix,
        mode,
        iters,
        reranker,
        rerank_strategy,
        rerank_top_k,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_retrieval_corpus_with_matrix(
    embedder: &dyn TextEmbedder,
    corpus: &RetrievalCorpus,
    doc_matrix: &[f32],
    mode: RetrievalMode,
    iters: usize,
    reranker: Option<&dyn RetrievalReranker>,
    rerank_strategy: RetrievalRerankStrategy,
    rerank_top_k: usize,
) -> Result<RetrievalEvalOutput, RouterError> {
    if corpus.documents.is_empty() {
        return Err(RouterError::EmptyRoutes);
    }
    let dim = embedder.dim();
    if dim == 0 {
        return Err(RouterError::EmbeddingDimMismatch {
            expected: 1,
            actual: 0,
        });
    }
    let num_docs = corpus.documents.len();
    let expected_len = num_docs.checked_mul(dim).ok_or_else(|| {
        RouterError::EmbedFailed("document matrix dimensions overflow".to_string())
    })?;
    if doc_matrix.len() != expected_len {
        return Err(RouterError::EmbeddingDimMismatch {
            expected: expected_len,
            actual: doc_matrix.len(),
        });
    }
    let active_reranker = match rerank_strategy {
        RetrievalRerankStrategy::None => None,
        RetrievalRerankStrategy::CrossEncoder | RetrievalRerankStrategy::MaxSim => {
            Some(reranker.ok_or_else(|| {
                RouterError::EmbedFailed(format!(
                    "reranker is required when rerank_strategy is '{}'",
                    rerank_strategy.as_str()
                ))
            })?)
        }
    };
    let effective_rerank_top_k = rerank_top_k.clamp(1, num_docs);

    let (ivf_cfg, hybrid_alpha) = match mode {
        RetrievalMode::Dense => (None, 0.0_f32),
        RetrievalMode::Ivf { clusters, nprobe } => (Some((clusters, nprobe.max(1))), 0.0_f32),
        RetrievalMode::Hybrid { alpha } => (None, alpha.clamp(0.0, 1.0)),
        RetrievalMode::IvfHybrid {
            clusters,
            nprobe,
            alpha,
        } => (Some((clusters, nprobe.max(1))), alpha.clamp(0.0, 1.0)),
    };

    let ivf = ivf_cfg.and_then(|(clusters, nprobe)| {
        IvfIndex::build(doc_matrix, num_docs, dim, clusters, nprobe)
    });
    let sparse = (hybrid_alpha > 0.0).then(|| {
        let fake_routes: Vec<RouteDefinition> = corpus
            .documents
            .iter()
            .map(|d| RouteDefinition {
                name: d.id.clone(),
                utterances: vec![d.text.clone()],
                threshold: 0.0,
            })
            .collect();
        SparseIndex::from_routes(&fake_routes)
    });

    let mut index_bytes = std::mem::size_of_val(doc_matrix);
    if let Some(ivf_idx) = &ivf {
        index_bytes += ivf_idx.centroids.len() * std::mem::size_of::<f32>();
        index_bytes += ivf_idx
            .buckets
            .iter()
            .map(|b| (1 + b.len()) * std::mem::size_of::<usize>())
            .sum::<usize>();
    }

    let score_one = |query_text: &str| -> Result<Vec<usize>, RouterError> {
        let raw_q = embedder.embed(query_text)?;
        if raw_q.len() != dim {
            return Err(RouterError::EmbeddingDimMismatch {
                expected: dim,
                actual: raw_q.len(),
            });
        }
        let q_vec = l2_normalize_cpu(&raw_q);
        let dense_scores = if let Some(ivf_idx) = &ivf {
            ivf_idx.score_query(doc_matrix, num_docs, dim, &q_vec)
        } else {
            let mut scores = Vec::with_capacity(num_docs);
            for i in 0..num_docs {
                let row = &doc_matrix[i * dim..(i + 1) * dim];
                let dot: f32 = row.iter().zip(q_vec.iter()).map(|(a, b)| a * b).sum();
                scores.push(dot);
            }
            scores
        };
        let final_scores: Vec<f32> = if let Some(sp_idx) = &sparse
            && hybrid_alpha > 0.0
        {
            let sp_scores = sp_idx.score_query(query_text);
            dense_scores
                .into_iter()
                .zip(sp_scores)
                .map(|(d, s)| {
                    if d.is_finite() {
                        (1.0 - hybrid_alpha) * d + hybrid_alpha * s
                    } else {
                        hybrid_alpha * s
                    }
                })
                .collect()
        } else {
            dense_scores
        };
        let mut order: Vec<(usize, f32)> = final_scores.into_iter().enumerate().collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(order.into_iter().map(|(idx, _)| idx).collect())
    };

    let rerank_one =
        |reranker: &dyn RetrievalReranker, query_text: &str, stage1_order: &[usize]| {
            let candidate_indices = &stage1_order[..effective_rerank_top_k];
            let candidate_docs: Vec<String> = candidate_indices
                .iter()
                .map(|&idx| corpus.documents[idx].text.clone())
                .collect();
            let reranked = reranker.rerank_candidates(
                query_text,
                &candidate_docs,
                effective_rerank_top_k,
                rerank_strategy,
            )?;
            let mut seen = vec![false; candidate_indices.len()];
            let mut stage2_order = Vec::with_capacity(stage1_order.len());
            for (cand_pos, _score) in reranked {
                if cand_pos < candidate_indices.len() && !seen[cand_pos] {
                    seen[cand_pos] = true;
                    stage2_order.push(candidate_indices[cand_pos]);
                }
            }
            for (cand_pos, &doc_idx) in candidate_indices.iter().enumerate() {
                if !seen[cand_pos] {
                    stage2_order.push(doc_idx);
                }
            }
            stage2_order.extend_from_slice(&stage1_order[effective_rerank_top_k..]);
            Ok::<Vec<usize>, RouterError>(stage2_order)
        };

    let ids_from_order = |order: &[usize]| -> Vec<String> {
        order
            .iter()
            .map(|&idx| corpus.documents[idx].id.clone())
            .collect()
    };

    if let Some(first) = corpus.queries.first() {
        let warmup_order = score_one(&first.query)?;
        if let Some(r) = active_reranker {
            let _ = rerank_one(r, &first.query, &warmup_order)?;
        }
    }

    let iters = iters.max(1);
    let total_samples = corpus.queries.len() * iters;
    let mut stage1_ranked = Vec::with_capacity(corpus.queries.len());
    let mut stage2_ranked = Vec::with_capacity(if active_reranker.is_some() {
        corpus.queries.len()
    } else {
        0
    });
    let mut stage1_latencies_ms = Vec::with_capacity(total_samples);
    let mut stage2_latencies_ms = Vec::with_capacity(if active_reranker.is_some() {
        total_samples
    } else {
        0
    });
    let mut total_latencies_ms = Vec::with_capacity(total_samples);

    let total_start = Instant::now();
    for iter_idx in 0..iters {
        for q in &corpus.queries {
            let t0 = Instant::now();
            let stage1_order = score_one(&q.query)?;
            let s1_ms = t0.elapsed().as_secs_f64() * 1000.0;
            stage1_latencies_ms.push(s1_ms);

            if let Some(r) = active_reranker {
                let t1 = Instant::now();
                let stage2_order = rerank_one(r, &q.query, &stage1_order)?;
                let s2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                stage2_latencies_ms.push(s2_ms);
                total_latencies_ms.push(s1_ms + s2_ms);
                if iter_idx == 0 {
                    stage2_ranked.push(ids_from_order(&stage2_order));
                }
            } else {
                total_latencies_ms.push(s1_ms);
            }

            if iter_idx == 0 {
                stage1_ranked.push(ids_from_order(&stage1_order));
            }
        }
    }
    let total_secs = total_start.elapsed().as_secs_f64();

    let stage1_quality = evaluate_ranked_lists(&corpus.queries, &stage1_ranked);
    stage1_latencies_ms.sort_by(f64::total_cmp);
    let stage1_p50_ms = percentile_ms(&stage1_latencies_ms, 0.50);
    let stage1_p95_ms = percentile_ms(&stage1_latencies_ms, 0.95);

    let mut stages = vec![RetrievalStageReport {
        stage: "stage1".to_string(),
        quality: stage1_quality,
        delta_vs_first_stage: RetrievalQualityMetrics::default(),
        p50_ms: stage1_p50_ms,
        p95_ms: stage1_p95_ms,
    }];

    let quality = if active_reranker.is_some() {
        let stage2_quality = evaluate_ranked_lists(&corpus.queries, &stage2_ranked);
        stage2_latencies_ms.sort_by(f64::total_cmp);
        stages.push(RetrievalStageReport {
            stage: format!("stage2_{}", rerank_strategy.as_str()),
            quality: stage2_quality,
            delta_vs_first_stage: quality_delta(stage2_quality, stage1_quality),
            p50_ms: percentile_ms(&stage2_latencies_ms, 0.50),
            p95_ms: percentile_ms(&stage2_latencies_ms, 0.95),
        });
        stage2_quality
    } else {
        stage1_quality
    };

    total_latencies_ms.sort_by(f64::total_cmp);
    let p50_ms = percentile_ms(&total_latencies_ms, 0.50);
    let p95_ms = percentile_ms(&total_latencies_ms, 0.95);
    let queries_per_sec = if total_secs > 0.0 {
        total_latencies_ms.len() as f64 / total_secs
    } else {
        0.0
    };

    Ok(RetrievalEvalOutput {
        mode: mode.label(),
        documents: num_docs,
        queries: corpus.queries.len(),
        iters,
        quality,
        p50_ms,
        p95_ms,
        queries_per_sec,
        index_bytes,
        process_rss_bytes: process_rss_bytes(),
        stages,
    })
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestEmbedder;

    impl TextEmbedder for TestEmbedder {
        fn dim(&self) -> usize {
            3
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            let lower = text.to_ascii_lowercase();
            if lower.contains("vulkan") || lower.contains("shader") {
                Ok(vec![1.0, 0.0, 0.0])
            } else if lower.contains("quant") || lower.contains("int8") {
                Ok(vec![0.0, 1.0, 0.0])
            } else {
                Ok(vec![0.0, 0.0, 1.0])
            }
        }
    }

    #[test]
    fn ir_metrics_match_closed_form_values() {
        let rel: HashSet<&str> = ["d1", "d3"].into_iter().collect();
        let ranked = vec!["d2".to_string(), "d1".to_string(), "d3".to_string()];

        assert!((recall_at_k(&ranked, &rel, 1) - 0.0).abs() < 1e-12);
        assert!((recall_at_k(&ranked, &rel, 2) - 0.5).abs() < 1e-12);
        assert!((recall_at_k(&ranked, &rel, 3) - 1.0).abs() < 1e-12);
        assert!((reciprocal_rank(&ranked, &rel) - 0.5).abs() < 1e-12);

        let expected_dcg = 1.0 / 3.0_f64.log2() + 1.0 / 4.0_f64.log2();
        let expected_idcg = 1.0 / 2.0_f64.log2() + 1.0 / 3.0_f64.log2();
        assert!((ndcg_at_k(&ranked, &rel, 10) - expected_dcg / expected_idcg).abs() < 1e-12);

        let empty: HashSet<&str> = HashSet::new();
        assert_eq!(recall_at_k(&ranked, &empty, 5), 0.0);
        assert_eq!(ndcg_at_k(&ranked, &empty, 5), 0.0);
        assert_eq!(reciprocal_rank(&ranked, &empty), 0.0);
    }

    #[test]
    fn evaluate_retrieval_corpus_reports_quality_latency_and_index_bytes() {
        let corpus = RetrievalCorpus {
            documents: vec![
                RetrievalDocument {
                    id: "gpu".to_string(),
                    text: "vulkan shader pipeline".to_string(),
                },
                RetrievalDocument {
                    id: "quant".to_string(),
                    text: "int8 quantization weights".to_string(),
                },
                RetrievalDocument {
                    id: "misc".to_string(),
                    text: "exact_token_alpha".to_string(),
                },
            ],
            queries: vec![
                RetrievalQuery {
                    query: "vulkan compute".to_string(),
                    relevant_ids: vec!["gpu".to_string()],
                },
                RetrievalQuery {
                    query: "int8 compression".to_string(),
                    relevant_ids: vec!["quant".to_string()],
                },
            ],
        };
        let out =
            evaluate_retrieval_corpus(&TestEmbedder, &corpus, RetrievalMode::Dense, 3).unwrap();
        assert!((out.quality.recall_at_1 - 1.0).abs() < 1e-12);
        assert!((out.quality.ndcg_at_10 - 1.0).abs() < 1e-12);
        assert!((out.quality.mrr - 1.0).abs() < 1e-12);
        assert_eq!(out.index_bytes, 3 * 3 * std::mem::size_of::<f32>());
        assert_eq!(out.iters, 3);
        assert!(out.queries_per_sec >= 0.0);
        assert!(out.p95_ms >= out.p50_ms);
    }

    #[test]
    fn hybrid_retrieval_rescues_lexical_identifier_match() {
        let corpus = RetrievalCorpus {
            documents: vec![
                RetrievalDocument {
                    id: "a".to_string(),
                    text: "general record one".to_string(),
                },
                RetrievalDocument {
                    id: "b".to_string(),
                    text: "general record emrtidx3".to_string(),
                },
            ],
            queries: vec![RetrievalQuery {
                query: "emrtidx3".to_string(),
                relevant_ids: vec!["b".to_string()],
            }],
        };
        let hybrid = evaluate_retrieval_corpus(
            &TestEmbedder,
            &corpus,
            RetrievalMode::Hybrid { alpha: 0.5 },
            1,
        )
        .unwrap();
        assert!((hybrid.quality.recall_at_1 - 1.0).abs() < 1e-12);
        assert!((hybrid.quality.ndcg_at_10 - 1.0).abs() < 1e-12);
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    fn process_rss_bytes_reports_positive_rss() {
        let rss = process_rss_bytes();
        assert!(
            matches!(rss, Some(n) if n > 0),
            "expected positive RSS, got {rss:?}"
        );
    }

    struct PromotingMockReranker {
        target_substr: &'static str,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl RetrievalReranker for PromotingMockReranker {
        fn rerank_candidates(
            &self,
            _query: &str,
            documents: &[String],
            top_k: usize,
            _strategy: RetrievalRerankStrategy,
        ) -> Result<Vec<(usize, f32)>, RouterError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let target_pos = documents
                .iter()
                .position(|doc| doc.contains(self.target_substr));
            let mut out = Vec::with_capacity(top_k);
            if let Some(pos) = target_pos {
                out.push((pos, 0.99));
            }
            for idx in 0..documents.len() {
                if Some(idx) != target_pos {
                    out.push((idx, 0.1));
                }
            }
            out.truncate(top_k);
            Ok(out)
        }
    }

    #[test]
    fn rerank_stage_promotes_relevant_doc_and_computes_exact_deltas() {
        let corpus = RetrievalCorpus {
            documents: vec![
                RetrievalDocument {
                    id: "d0".to_string(),
                    text: "vulkan shader first".to_string(),
                },
                RetrievalDocument {
                    id: "d1".to_string(),
                    text: "misc filler".to_string(),
                },
                RetrievalDocument {
                    id: "d2".to_string(),
                    text: "misc target_doc".to_string(),
                },
                RetrievalDocument {
                    id: "d3".to_string(),
                    text: "misc tail".to_string(),
                },
            ],
            queries: vec![RetrievalQuery {
                query: "vulkan compute".to_string(),
                relevant_ids: vec!["d2".to_string()],
            }],
        };

        let reranker = PromotingMockReranker {
            target_substr: "target_doc",
            calls: std::sync::atomic::AtomicUsize::new(0),
        };

        let out_none = evaluate_retrieval_corpus_with_reranker(
            &TestEmbedder,
            &corpus,
            RetrievalMode::Dense,
            2,
            Some(&reranker),
            RetrievalRerankStrategy::None,
            3,
        )
        .unwrap();
        assert_eq!(
            reranker.calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "reranker must not be called when strategy is None"
        );
        assert_eq!(out_none.stages.len(), 1);
        assert_eq!(out_none.stages[0].stage, "stage1");
        assert!((out_none.quality.recall_at_1 - 0.0).abs() < 1e-12);
        assert!((out_none.quality.recall_at_5 - 1.0).abs() < 1e-12);
        assert!((out_none.quality.recall_at_10 - 1.0).abs() < 1e-12);
        assert!((out_none.quality.ndcg_at_10 - 0.5).abs() < 1e-12);
        assert!((out_none.quality.mrr - (1.0 / 3.0)).abs() < 1e-12);
        assert_eq!(out_none.stages[0].delta_vs_first_stage.recall_at_1, 0.0);
        assert_eq!(out_none.stages[0].delta_vs_first_stage.mrr, 0.0);

        let err = evaluate_retrieval_corpus_with_reranker(
            &TestEmbedder,
            &corpus,
            RetrievalMode::Dense,
            1,
            None,
            RetrievalRerankStrategy::MaxSim,
            3,
        );
        assert!(err.is_err());

        let out_reranked = evaluate_retrieval_corpus_with_reranker(
            &TestEmbedder,
            &corpus,
            RetrievalMode::Dense,
            2,
            Some(&reranker),
            RetrievalRerankStrategy::MaxSim,
            3,
        )
        .unwrap();
        // 1 warmup + 2 timed iterations
        assert_eq!(reranker.calls.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert_eq!(out_reranked.stages.len(), 2);
        let stage1 = &out_reranked.stages[0];
        let stage2 = &out_reranked.stages[1];
        assert_eq!(stage1.stage, "stage1");
        assert_eq!(stage2.stage, "stage2_maxsim");

        assert!((stage1.quality.recall_at_1 - 0.0).abs() < 1e-12);
        assert!((stage1.quality.ndcg_at_10 - 0.5).abs() < 1e-12);
        assert!((stage1.quality.mrr - (1.0 / 3.0)).abs() < 1e-12);

        assert!((stage2.quality.recall_at_1 - 1.0).abs() < 1e-12);
        assert!((stage2.quality.recall_at_5 - 1.0).abs() < 1e-12);
        assert!((stage2.quality.recall_at_10 - 1.0).abs() < 1e-12);
        assert!((stage2.quality.ndcg_at_10 - 1.0).abs() < 1e-12);
        assert!((stage2.quality.mrr - 1.0).abs() < 1e-12);
        assert!((out_reranked.quality.recall_at_1 - stage2.quality.recall_at_1).abs() < 1e-12);

        let d = stage2.delta_vs_first_stage;
        assert!(d.recall_at_1 > 0.0);
        assert!(d.mrr > 0.0);
        assert_eq!(
            d.recall_at_1,
            stage2.quality.recall_at_1 - stage1.quality.recall_at_1
        );
        assert_eq!(
            d.recall_at_5,
            stage2.quality.recall_at_5 - stage1.quality.recall_at_5
        );
        assert_eq!(
            d.recall_at_10,
            stage2.quality.recall_at_10 - stage1.quality.recall_at_10
        );
        assert_eq!(
            d.ndcg_at_10,
            stage2.quality.ndcg_at_10 - stage1.quality.ndcg_at_10
        );
        assert_eq!(d.mrr, stage2.quality.mrr - stage1.quality.mrr);
        assert!((d.recall_at_1 - 1.0).abs() < 1e-12);
        assert!((d.ndcg_at_10 - 0.5).abs() < 1e-12);
        assert!((d.mrr - (2.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn rerank_stage_keeps_tail_beyond_top_k_in_stage1_order() {
        let corpus = RetrievalCorpus {
            documents: vec![
                RetrievalDocument {
                    id: "d0".to_string(),
                    text: "vulkan shader first".to_string(),
                },
                RetrievalDocument {
                    id: "d1".to_string(),
                    text: "misc second".to_string(),
                },
                RetrievalDocument {
                    id: "d2".to_string(),
                    text: "misc target_doc".to_string(),
                },
                RetrievalDocument {
                    id: "d3".to_string(),
                    text: "misc fourth".to_string(),
                },
            ],
            queries: vec![RetrievalQuery {
                query: "vulkan compute".to_string(),
                relevant_ids: vec!["d2".to_string()],
            }],
        };

        let reranker = PromotingMockReranker {
            target_substr: "target_doc",
            calls: std::sync::atomic::AtomicUsize::new(0),
        };

        // top_k = 2 excludes d2 (rank 3), so stage2 must keep d2 at rank 3.
        let out = evaluate_retrieval_corpus_with_reranker(
            &TestEmbedder,
            &corpus,
            RetrievalMode::Dense,
            1,
            Some(&reranker),
            RetrievalRerankStrategy::CrossEncoder,
            2,
        )
        .unwrap();
        assert_eq!(out.stages.len(), 2);
        assert_eq!(out.stages[1].stage, "stage2_cross_encoder");
        assert_eq!(out.stages[1].delta_vs_first_stage.recall_at_1, 0.0);
        assert_eq!(out.stages[1].delta_vs_first_stage.ndcg_at_10, 0.0);
        assert_eq!(out.stages[1].delta_vs_first_stage.mrr, 0.0);
        assert!((out.stages[1].quality.mrr - (1.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn shared_doc_matrix_matches_single_mode_eval_and_avoids_reembedding() {
        struct CountingEmbedder(std::sync::atomic::AtomicUsize);
        impl TextEmbedder for CountingEmbedder {
            fn dim(&self) -> usize {
                3
            }
            fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                TestEmbedder.embed(text)
            }
        }

        let corpus = default_retrieval_corpus();
        let embedder = CountingEmbedder(std::sync::atomic::AtomicUsize::new(0));
        let matrix = embed_corpus_matrix(&embedder, &corpus).unwrap();
        let after_docs = embedder.0.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(after_docs, corpus.documents.len());

        let dense_shared = evaluate_retrieval_corpus_with_matrix(
            &embedder,
            &corpus,
            &matrix,
            RetrievalMode::Dense,
            1,
            None,
            RetrievalRerankStrategy::None,
            0,
        )
        .unwrap();
        let hybrid_shared = evaluate_retrieval_corpus_with_matrix(
            &embedder,
            &corpus,
            &matrix,
            RetrievalMode::Hybrid { alpha: 0.35 },
            1,
            None,
            RetrievalRerankStrategy::None,
            0,
        )
        .unwrap();
        let total_calls = embedder.0.load(std::sync::atomic::Ordering::Relaxed);
        let expected_calls = corpus.documents.len() + 2 * (1 + corpus.queries.len());
        assert_eq!(total_calls, expected_calls);

        let dense_ref =
            evaluate_retrieval_corpus(&TestEmbedder, &corpus, RetrievalMode::Dense, 1).unwrap();
        assert_eq!(
            dense_shared.quality.ndcg_at_10,
            dense_ref.quality.ndcg_at_10
        );
        assert_eq!(dense_shared.quality.mrr, dense_ref.quality.mrr);
        assert!(hybrid_shared.quality.ndcg_at_10 > 0.0);
    }
}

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

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RetrievalQualityMetrics {
    pub recall_at_1: f64,
    pub recall_at_5: f64,
    pub recall_at_10: f64,
    pub ndcg_at_10: f64,
    pub mrr: f64,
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
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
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

pub fn evaluate_retrieval_corpus(
    embedder: &dyn TextEmbedder,
    corpus: &RetrievalCorpus,
    mode: RetrievalMode,
    iters: usize,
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
    let num_docs = corpus.documents.len();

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
        IvfIndex::build(&doc_matrix, num_docs, dim, clusters, nprobe)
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

    let mut index_bytes = doc_matrix.len() * std::mem::size_of::<f32>();
    if let Some(ivf_idx) = &ivf {
        index_bytes += ivf_idx.centroids.len() * std::mem::size_of::<f32>();
        index_bytes += ivf_idx
            .buckets
            .iter()
            .map(|b| (1 + b.len()) * std::mem::size_of::<usize>())
            .sum::<usize>();
    }

    let score_one = |query_text: &str| -> Result<Vec<String>, RouterError> {
        let raw_q = embedder.embed(query_text)?;
        if raw_q.len() != dim {
            return Err(RouterError::EmbeddingDimMismatch {
                expected: dim,
                actual: raw_q.len(),
            });
        }
        let q_vec = l2_normalize_cpu(&raw_q);
        let dense_scores = if let Some(ivf_idx) = &ivf {
            ivf_idx.score_query(&doc_matrix, num_docs, dim, &q_vec)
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
        Ok(order
            .into_iter()
            .map(|(idx, _)| corpus.documents[idx].id.clone())
            .collect())
    };

    if let Some(first) = corpus.queries.first() {
        let _ = score_one(&first.query)?;
    }

    let iters = iters.max(1);
    let mut ranked_per_query = Vec::with_capacity(corpus.queries.len());
    let mut latencies_ms = Vec::with_capacity(corpus.queries.len() * iters);
    let total_start = Instant::now();
    for iter_idx in 0..iters {
        for q in &corpus.queries {
            let t0 = Instant::now();
            let ranked = score_one(&q.query)?;
            latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            if iter_idx == 0 {
                ranked_per_query.push(ranked);
            }
        }
    }
    let total_secs = total_start.elapsed().as_secs_f64();
    let quality = evaluate_ranked_lists(&corpus.queries, &ranked_per_query);

    latencies_ms.sort_by(f64::total_cmp);
    let p50_ms = percentile_ms(&latencies_ms, 0.50);
    let p95_ms = percentile_ms(&latencies_ms, 0.95);
    let queries_per_sec = if total_secs > 0.0 {
        latencies_ms.len() as f64 / total_secs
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
}

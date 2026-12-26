use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use std::sync::Mutex;

struct KeywordEmbedder {
    calls: AtomicUsize,
}

impl KeywordEmbedder {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl TextEmbedder for KeywordEmbedder {
    fn dim(&self) -> usize {
        3
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let lower = text.to_ascii_lowercase();
        if lower.contains("invoice") || lower.contains("billing") {
            Ok(vec![1.0, 0.0, 0.0])
        } else if lower.contains("gpu") || lower.contains("shader") {
            Ok(vec![0.0, 1.0, 0.0])
        } else {
            Ok(vec![0.0, 0.0, 1.0])
        }
    }
}

fn build_router() -> (SemanticRouter, Arc<KeywordEmbedder>) {
    let embedder = Arc::new(KeywordEmbedder::new());
    let routes = vec![
        RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["check my invoice".to_string()],
            threshold: 0.8,
        },
        RouteDefinition {
            name: "compute".to_string(),
            utterances: vec!["compile wgsl shader".to_string()],
            threshold: 0.8,
        },
    ];
    let router = SemanticRouter::new(embedder.clone(), routes, RouterConfig::default()).unwrap();
    (router, embedder)
}

#[test]
fn l2_lookup_selects_matching_route_and_fallback() {
    let (router, _) = build_router();

    let hit = router.route("Where is my billing statement?").unwrap();
    assert!(hit.matched);
    assert_eq!(hit.route, "billing");
    assert!(!hit.cache_hit);
    assert!(hit.score > 0.99);

    let miss = router.route("What is the weather today?").unwrap();
    assert!(!miss.matched);
    assert_eq!(miss.route, "fallback");
}

#[test]
fn l1_exact_cache_bypasses_embedder_on_repeat_query() {
    let (router, embedder) = build_router();
    let baseline_calls = embedder.call_count();

    let first = router.route("Compile WGSL shader").unwrap();
    assert!(!first.cache_hit);
    assert_eq!(embedder.call_count(), baseline_calls + 1);

    let second = router.route("  compile wgsl shader ").unwrap();
    assert!(second.cache_hit);
    assert_eq!(second.route, "compute");
    assert_eq!(embedder.call_count(), baseline_calls + 1);
}

#[test]
fn exact_cache_evicts_oldest_entry_at_capacity() {
    let embedder = Arc::new(KeywordEmbedder::new());
    let routes = vec![RouteDefinition {
        name: "billing".to_string(),
        utterances: vec!["invoice".to_string()],
        threshold: 0.5,
    }];
    let cfg = RouterConfig {
        exact_cache_capacity: 1,
        ..Default::default()
    };
    let router = SemanticRouter::new(embedder.clone(), routes, cfg).unwrap();

    assert!(!router.route("invoice one").unwrap().cache_hit);
    assert!(router.route("invoice one").unwrap().cache_hit);
    assert!(!router.route("invoice two").unwrap().cache_hit);
    assert!(!router.route("invoice one").unwrap().cache_hit);
}

#[test]
fn route_initialization_uses_embed_batch() {
    struct BatchCountingEmbedder {
        batches: AtomicUsize,
    }

    impl TextEmbedder for BatchCountingEmbedder {
        fn dim(&self) -> usize {
            2
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            Ok(vec![if text.contains("a") { 1.0 } else { 0.0 }, 1.0])
        }

        fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, RouterError> {
            self.batches.fetch_add(1, Ordering::SeqCst);
            texts.iter().map(|t| self.embed(t)).collect()
        }
    }

    let embedder = Arc::new(BatchCountingEmbedder {
        batches: AtomicUsize::new(0),
    });
    let routes = vec![
        RouteDefinition {
            name: "alpha".to_string(),
            utterances: vec!["alpha one".to_string(), "alpha two".to_string()],
            threshold: 0.5,
        },
        RouteDefinition {
            name: "beta".to_string(),
            utterances: vec!["beta one".to_string()],
            threshold: 0.5,
        },
    ];
    let _ = SemanticRouter::new(embedder.clone(), routes, RouterConfig::default()).unwrap();
    assert_eq!(embedder.batches.load(Ordering::SeqCst), 1);
}

#[test]
fn route_batch_partitions_l1_hits_from_single_embed_batch() {
    struct CountingBatchEmbedder {
        batches: AtomicUsize,
        items: AtomicUsize,
    }

    impl TextEmbedder for CountingBatchEmbedder {
        fn dim(&self) -> usize {
            2
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            if text.contains("invoice") {
                Ok(vec![1.0, 0.0])
            } else if text.contains("shader") {
                Ok(vec![0.0, 1.0])
            } else {
                Ok(vec![0.7, 0.7])
            }
        }

        fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, RouterError> {
            self.batches.fetch_add(1, Ordering::SeqCst);
            self.items.fetch_add(texts.len(), Ordering::SeqCst);
            texts.iter().map(|t| self.embed(t)).collect()
        }
    }

    let embedder = Arc::new(CountingBatchEmbedder {
        batches: AtomicUsize::new(0),
        items: AtomicUsize::new(0),
    });
    let routes = vec![
        RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["invoice".to_string()],
            threshold: 0.9,
        },
        RouteDefinition {
            name: "compute".to_string(),
            utterances: vec!["shader".to_string()],
            threshold: 0.9,
        },
    ];
    let router = SemanticRouter::new(embedder.clone(), routes, RouterConfig::default()).unwrap();
    let _ = router.route("invoice").unwrap();
    let init_and_warm_batches = embedder.batches.load(Ordering::SeqCst);
    let init_and_warm_items = embedder.items.load(Ordering::SeqCst);

    let batch = router
        .route_batch(&["invoice", "compile shader", "invoice"])
        .unwrap();
    assert_eq!(batch.len(), 3);
    assert!(batch[0].cache_hit);
    assert_eq!(batch[0].route, "billing");
    assert!(!batch[1].cache_hit);
    assert_eq!(batch[1].route, "compute");
    assert!(batch[2].cache_hit);
    assert_eq!(batch[2].route, "billing");

    assert_eq!(
        embedder.batches.load(Ordering::SeqCst),
        init_and_warm_batches + 1
    );
    assert_eq!(
        embedder.items.load(Ordering::SeqCst),
        init_and_warm_items + 1
    );

    let stats = router.stats().unwrap();
    assert_eq!(stats.total_requests, 4);
    assert_eq!(stats.l1_hits, 2);
    assert_eq!(stats.misses, 2);
}

#[test]
fn semantic_l1_5_cache_hits_near_duplicate_embeddings() {
    let embedder = Arc::new(KeywordEmbedder::new());
    let routes = vec![
        RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["invoice".to_string()],
            threshold: 0.8,
        },
        RouteDefinition {
            name: "compute".to_string(),
            utterances: vec!["shader".to_string()],
            threshold: 0.8,
        },
    ];
    let router = SemanticRouter::new(embedder, routes, RouterConfig::default())
        .unwrap()
        .with_semantic_cache(16, 0.99)
        .unwrap();

    let first = router.route("invoice payment").unwrap();
    assert!(!first.cache_hit);
    assert_eq!(first.route, "billing");

    let second = router.route("another billing statement").unwrap();
    assert!(second.cache_hit);
    assert_eq!(second.route, "billing");

    let stats = router.stats().unwrap();
    assert_eq!(stats.l1_5_hits, 1);
}

#[test]
fn router_computes_top_k_candidates_via_custom_matrix_scorer() {
    struct MockScorer {
        calls: AtomicUsize,
        dim: usize,
        utterances: Vec<f32>,
        num_utterances: usize,
    }

    impl MatrixScorer for MockScorer {
        fn score_queries(
            &self,
            queries: &[f32],
            num_queries: usize,
        ) -> Result<Vec<f32>, RouterError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut scores = Vec::with_capacity(num_queries * self.num_utterances);
            for q in 0..num_queries {
                let qr = &queries[q * self.dim..(q + 1) * self.dim];
                for u in 0..self.num_utterances {
                    let ur = &self.utterances[u * self.dim..(u + 1) * self.dim];
                    scores.push(qr.iter().zip(ur.iter()).map(|(a, b)| a * b).sum());
                }
            }
            Ok(scores)
        }
    }

    let embedder = Arc::new(KeywordEmbedder::new());
    let routes = vec![
        RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["invoice".to_string()],
            threshold: 0.7,
        },
        RouteDefinition {
            name: "compute".to_string(),
            utterances: vec!["shader".to_string()],
            threshold: 0.7,
        },
    ];
    let base = SemanticRouter::new(embedder, routes, RouterConfig::default()).unwrap();
    let scorer = Arc::new(MockScorer {
        calls: AtomicUsize::new(0),
        dim: base.dim(),
        utterances: base.utterance_matrix().to_vec(),
        num_utterances: base.num_utterances(),
    });
    let router = base.with_matrix_scorer(scorer.clone());

    let decision = router.route_with_top_k("invoice statement", 2).unwrap();
    assert_eq!(decision.route, "billing");
    assert_eq!(decision.top_k.len(), 2);
    assert_eq!(decision.top_k[0].route, "billing");
    assert!(decision.top_k[0].score >= decision.top_k[1].score);
    assert_eq!(scorer.calls.load(Ordering::SeqCst), 1);
}

#[test]
fn query_and_document_prefixes_apply_on_init_and_miss_without_polluting_cache_key() {
    use std::sync::Mutex;

    struct RecordingEmbedder {
        seen: Mutex<Vec<String>>,
    }

    impl TextEmbedder for RecordingEmbedder {
        fn dim(&self) -> usize {
            2
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            self.seen.lock().unwrap().push(text.to_string());
            if text.contains("invoice") {
                Ok(vec![1.0, 0.0])
            } else {
                Ok(vec![0.0, 1.0])
            }
        }
    }

    let embedder = Arc::new(RecordingEmbedder {
        seen: Mutex::new(Vec::new()),
    });
    let routes = vec![RouteDefinition {
        name: "billing".to_string(),
        utterances: vec!["invoice".to_string()],
        threshold: 0.9,
    }];
    let cfg = RouterConfig {
        query_prefix: Some("search_query: ".to_string()),
        document_prefix: Some("search_document: ".to_string()),
        ..Default::default()
    };
    let router = SemanticRouter::new(embedder.clone(), routes, cfg).unwrap();

    let first = router.route("invoice").unwrap();
    assert!(first.matched);
    assert!(!first.cache_hit);
    let second = router.route("invoice").unwrap();
    assert!(second.cache_hit);

    let recorded = embedder.seen.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec![
            "search_document: invoice".to_string(),
            "search_query: invoice".to_string(),
        ]
    );
}

#[test]
fn route_index_saves_reloads_without_embedding_and_invalidates_on_change() {
    struct CountingKeyword {
        calls: AtomicUsize,
    }

    impl TextEmbedder for CountingKeyword {
        fn dim(&self) -> usize {
            2
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if text.contains("invoice") {
                Ok(vec![1.0, 0.0])
            } else {
                Ok(vec![0.0, 1.0])
            }
        }
    }

    let dir = std::env::temp_dir().join(format!("embedroute_idx_test_{}", std::process::id()));
    let idx_path = dir.join("routes.idx");
    let _ = std::fs::remove_file(&idx_path);

    let routes = vec![RouteDefinition {
        name: "billing".to_string(),
        utterances: vec!["invoice".to_string()],
        threshold: 0.9,
    }];
    let first_embedder = Arc::new(CountingKeyword {
        calls: AtomicUsize::new(0),
    });
    let (r1, hit1) = SemanticRouter::from_index_or_build(
        first_embedder.clone(),
        routes.clone(),
        RouterConfig::default(),
        Some(&idx_path),
        "bge-small",
    )
    .unwrap();
    assert!(!hit1);
    assert_eq!(first_embedder.calls.load(Ordering::SeqCst), 1);
    assert_eq!(r1.num_utterances(), 1);

    let warm_embedder = Arc::new(CountingKeyword {
        calls: AtomicUsize::new(0),
    });
    let (r2, hit2) = SemanticRouter::from_index_or_build(
        warm_embedder.clone(),
        routes.clone(),
        RouterConfig::default(),
        Some(&idx_path),
        "bge-small",
    )
    .unwrap();
    assert!(hit2);
    assert_eq!(warm_embedder.calls.load(Ordering::SeqCst), 0);
    assert_eq!(r2.utterance_matrix(), r1.utterance_matrix());

    let stale_embedder = Arc::new(CountingKeyword {
        calls: AtomicUsize::new(0),
    });
    let (r3, hit3) = SemanticRouter::from_index_or_build(
        stale_embedder.clone(),
        vec![RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["invoice".to_string(), "receipt".to_string()],
            threshold: 0.9,
        }],
        RouterConfig::default(),
        Some(&idx_path),
        "bge-small",
    )
    .unwrap();
    assert!(!hit3);
    assert_eq!(stale_embedder.calls.load(Ordering::SeqCst), 2);
    assert_eq!(r3.num_utterances(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ivf_clustered_index_routes_accurately_and_persists_emrtidx2() {
    struct SyntheticBank;
    impl TextEmbedder for SyntheticBank {
        fn dim(&self) -> usize {
            16
        }
        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            let cluster: usize = text
                .split('_')
                .nth(1)
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let mut v = vec![0.02_f32; 16];
            v[cluster % 16] = 1.0;
            Ok(v)
        }
    }

    let routes: Vec<RouteDefinition> = (0..16)
        .map(|c| RouteDefinition {
            name: format!("cluster_{c}"),
            utterances: (0..40).map(|u| format!("utt_{c}_{u}")).collect(),
            threshold: 0.7,
        })
        .collect();
    let cfg = RouterConfig {
        ivf_clusters: 16,
        ivf_nprobe: 2,
        exact_cache_capacity: 0,
        ..Default::default()
    };
    let dir = std::env::temp_dir().join(format!("embedroute_ivf_test_{}", std::process::id()));
    let idx_path = dir.join("ivf.idx");
    let _ = std::fs::remove_file(&idx_path);

    let (router, cached) = SemanticRouter::from_index_or_build(
        Arc::new(SyntheticBank),
        routes.clone(),
        cfg.clone(),
        Some(&idx_path),
        "synth",
    )
    .unwrap();
    assert!(!cached);
    assert_eq!(router.ivf_cluster_count(), 16);

    for c in [0_usize, 5, 11, 15] {
        let decision = router.route(&format!("query_{c}_test")).unwrap();
        assert!(decision.matched);
        assert_eq!(decision.route, format!("cluster_{c}"));
    }

    let (reloaded, hit) = SemanticRouter::from_index_or_build(
        Arc::new(SyntheticBank),
        routes,
        cfg,
        Some(&idx_path),
        "synth",
    )
    .unwrap();
    assert!(hit);
    assert_eq!(reloaded.ivf_cluster_count(), 16);
    let dec = reloaded.route("query_11_test").unwrap();
    assert_eq!(dec.route, "cluster_11");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hybrid_dense_sparse_routing_rescues_lexical_matches_and_persists_emrtidx3() {
    let embedder = Arc::new(KeywordEmbedder::new());
    let routes = vec![
        RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["refund invoice discrepancy".to_string()],
            threshold: 0.4,
        },
        RouteDefinition {
            name: "ops".to_string(),
            utterances: vec!["restart kubernetes pod".to_string()],
            threshold: 0.4,
        },
    ];
    let cfg = RouterConfig {
        hybrid_alpha: 0.5,
        exact_cache_capacity: 0,
        ..Default::default()
    };
    let dir = std::env::temp_dir().join(format!("embedroute_hybrid_test_{}", std::process::id()));
    let idx_path = dir.join("hybrid.idx");
    let _ = std::fs::remove_file(&idx_path);

    let (router, cached) = SemanticRouter::from_index_or_build(
        embedder.clone(),
        routes.clone(),
        cfg.clone(),
        Some(&idx_path),
        "kw",
    )
    .unwrap();
    assert!(!cached);
    let bytes = std::fs::read(&idx_path).unwrap();
    assert_eq!(&bytes[0..8], INDEX_MAGIC_V3);

    let dec = router.route("kubernetes pod crash").unwrap();
    assert!(dec.matched);
    assert_eq!(dec.route, "ops");

    let (reloaded, hit) =
        SemanticRouter::from_index_or_build(embedder, routes, cfg, Some(&idx_path), "kw").unwrap();
    assert!(hit);
    let dec2 = reloaded.route("kubernetes pod crash").unwrap();
    assert_eq!(dec2.route, "ops");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn l1_cache_hits_when_top_k_exceeds_route_count() {
    let (router, embedder) = build_router();
    let after_init = embedder.call_count();

    let first = router.route_with_top_k("check my invoice", 10).unwrap();
    assert!(!first.cache_hit);
    assert_eq!(embedder.call_count(), after_init + 1);

    let second = router.route_with_top_k("check my invoice", 10).unwrap();
    assert!(second.cache_hit);
    assert_eq!(second.route, "billing");
    assert_eq!(embedder.call_count(), after_init + 1);
}

#[test]
fn delayed_old_upsert_does_not_overwrite_newer_generation() {
    let embedder = Arc::new(KeywordEmbedder::new());
    let store = RouteStore::new(embedder, RouterConfig::default(), None);

    let newer = store
        .apply(RouteMutation::Upsert {
            generation: Generation(2),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["compile wgsl shader".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(newer.applied);
    assert_eq!(newer.active_generation, Generation(2));
    assert!(newer.embed_ms >= 0.0);
    assert!(newer.accept_to_visible_ms >= newer.embed_ms);

    let stale = store
        .apply(RouteMutation::Upsert {
            generation: Generation(1),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(!stale.applied);
    assert_eq!(stale.active_generation, Generation(2));

    let router = store.current_router().unwrap();
    let gpu_hit = router.route("gpu shader task").unwrap();
    assert!(gpu_hit.matched);
    assert_eq!(gpu_hit.route, "billing");

    let stale_miss = router.route("check my invoice").unwrap();
    assert!(!stale_miss.matched);
    assert_eq!(stale_miss.route, "fallback");
}

#[test]
fn deleted_route_stays_absent_after_old_upsert_and_purges_caches() {
    let embedder = Arc::new(KeywordEmbedder::new());
    let store = RouteStore::new(embedder, RouterConfig::default(), None)
        .with_semantic_cache(16, 0.95)
        .unwrap();

    let created = store
        .apply(RouteMutation::Upsert {
            generation: Generation(1),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(created.applied);

    let before_delete = store.current_router().unwrap();
    let warm = before_delete.route("check my invoice").unwrap();
    assert!(warm.matched);
    assert_eq!(warm.route, "billing");
    let cached = before_delete.route("check my invoice").unwrap();
    assert!(cached.cache_hit);

    let deleted = store
        .apply(RouteMutation::Delete {
            generation: Generation(2),
            name: "billing".to_string(),
        })
        .unwrap();
    assert!(deleted.applied);
    assert_eq!(deleted.active_generation, Generation(2));

    let after_delete = store.current_router().unwrap();
    let absent = after_delete.route("check my invoice").unwrap();
    assert!(!absent.matched);
    assert!(!absent.cache_hit);
    assert_eq!(absent.route, "fallback");

    let replayed = store
        .apply(RouteMutation::Upsert {
            generation: Generation(1),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(!replayed.applied);
    assert_eq!(replayed.active_generation, Generation(2));

    let after_replay = store.current_router().unwrap();
    let still_absent = after_replay.route("check my invoice").unwrap();
    assert!(!still_absent.matched);
    assert_eq!(still_absent.route, "fallback");
}

#[test]
fn restart_after_commit_preserves_generation_and_tombstones_idempotently() {
    let dir = std::env::temp_dir().join(format!(
        "embedroute_routestore_restart_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let state_path = dir.join("routes.state.json");

    let embedder = Arc::new(KeywordEmbedder::new());
    let store = RouteStore::new(
        embedder.clone(),
        RouterConfig::default(),
        Some(state_path.clone()),
    );
    assert!(
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap()
            .applied
    );
    assert!(
        store
            .apply(RouteMutation::Delete {
                generation: Generation(2),
                name: "billing".to_string(),
            })
            .unwrap()
            .applied
    );
    drop(store);

    let leftover_tmps: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftover_tmps.is_empty());

    let recovered = RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
    assert_eq!(recovered.active_generation().unwrap(), Generation(2));

    let retry_delete = recovered
        .apply(RouteMutation::Delete {
            generation: Generation(2),
            name: "billing".to_string(),
        })
        .unwrap();
    assert!(!retry_delete.applied);

    let stale_upsert = recovered
        .apply(RouteMutation::Upsert {
            generation: Generation(1),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(!stale_upsert.applied);

    let router = recovered.current_router().unwrap();
    assert!(!router.route("check my invoice").unwrap().matched);

    let resurrect = recovered
        .apply(RouteMutation::Upsert {
            generation: Generation(3),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(resurrect.applied);
    assert_eq!(resurrect.active_generation, Generation(3));
    assert!(
        recovered
            .current_router()
            .unwrap()
            .route("check my invoice")
            .unwrap()
            .matched
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn snapshot_summary_tracks_active_tombstones_and_stale_outcomes() {
    let embedder = Arc::new(KeywordEmbedder::new());
    let store = RouteStore::new(embedder, RouterConfig::default(), None);

    let initial = store.snapshot_summary().unwrap();
    assert_eq!(initial.active_generation, Generation(0));
    assert_eq!(initial.active_count, 0);
    assert_eq!(initial.tombstone_count, 0);
    assert!(initial.routes.is_empty());

    let up_billing = store
        .apply(RouteMutation::Upsert {
            generation: Generation(2),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string(), "billing help".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(up_billing.applied);

    let up_compute = store
        .apply(RouteMutation::Upsert {
            generation: Generation(3),
            route: RouteDefinition {
                name: "compute".to_string(),
                utterances: vec!["compile wgsl shader".to_string()],
                threshold: 0.75,
            },
        })
        .unwrap();
    assert!(up_compute.applied);

    let stale = store
        .apply(RouteMutation::Upsert {
            generation: Generation(1),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["stale invoice".to_string()],
                threshold: 0.5,
            },
        })
        .unwrap();
    assert!(!stale.applied);
    assert_eq!(stale.active_generation, Generation(3));

    let deleted = store
        .apply(RouteMutation::Delete {
            generation: Generation(4),
            name: "billing".to_string(),
        })
        .unwrap();
    assert!(deleted.applied);

    let summary = store.snapshot_summary().unwrap();
    assert_eq!(summary.active_generation, Generation(4));
    assert_eq!(summary.active_count, 1);
    assert_eq!(summary.tombstone_count, 1);
    assert_eq!(summary.routes.len(), 2);

    assert_eq!(summary.routes[0].name, "billing");
    assert_eq!(summary.routes[0].generation, Generation(4));
    assert_eq!(summary.routes[0].kind, "tombstone");
    assert_eq!(summary.routes[0].utterance_count, None);

    assert_eq!(summary.routes[1].name, "compute");
    assert_eq!(summary.routes[1].generation, Generation(3));
    assert_eq!(summary.routes[1].kind, "active");
    assert_eq!(summary.routes[1].utterance_count, Some(1));
}

#[test]
fn save_index_writes_atomically_without_leaving_temp_files() {
    let dir = std::env::temp_dir().join(format!("embedroute_atomic_idx_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let idx_path = dir.join("routes.idx");

    let (router, _) = build_router();
    router.save_index(&idx_path, "kw").unwrap();
    assert!(idx_path.exists());

    let tmp_count = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .count();
    assert_eq!(tmp_count, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wal_grows_compacts_to_zero_and_recovers_post_snapshot_mutations() {
    let dir = std::env::temp_dir().join(format!(
        "embedroute_wal_compact_recover_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let state_path = dir.join("routes.json");
    let wal_path = wal_path_for(&state_path);
    assert_eq!(wal_path, dir.join("routes.json.wal"));

    let embedder = Arc::new(KeywordEmbedder::new());
    let store = RouteStore::load_or_new(
        embedder.clone(),
        RouterConfig::default(),
        state_path.clone(),
    )
    .unwrap()
    .with_wal_compact_every(3);

    // Mutations 1 and 2 append to the WAL without creating/rewriting the snapshot yet.
    store
        .apply(RouteMutation::Upsert {
            generation: Generation(1),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    let len_after_1 = store.wal().unwrap().len_bytes();
    assert!(len_after_1 > 0);
    assert!(!state_path.exists());

    store
        .apply(RouteMutation::Upsert {
            generation: Generation(2),
            route: RouteDefinition {
                name: "gpu".to_string(),
                utterances: vec!["compile wgsl shader".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    let len_after_2 = store.wal().unwrap().len_bytes();
    assert!(len_after_2 > len_after_1);
    assert!(!state_path.exists());

    // Mutation 3 hits compact_every=3 -> snapshot written atomically and WAL truncated to 0.
    store
        .apply(RouteMutation::Delete {
            generation: Generation(3),
            name: "billing".to_string(),
        })
        .unwrap();
    assert!(state_path.exists());
    assert_eq!(store.wal().unwrap().len_bytes(), 0);

    // Mutation 4 is post-snapshot and only lives in the WAL until recovery/compaction.
    store
        .apply(RouteMutation::Upsert {
            generation: Generation(4),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["billing help".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(store.wal().unwrap().len_bytes() > 0);
    drop(store);

    let recovered =
        RouteStore::load_or_new(embedder, RouterConfig::default(), state_path.clone()).unwrap();
    assert_eq!(recovered.active_generation().unwrap(), Generation(4));
    let router = recovered.current_router().unwrap();
    assert!(router.route("billing help").unwrap().matched);
    assert_eq!(router.route("billing help").unwrap().route, "billing");
    assert!(router.route("gpu shader task").unwrap().matched);
    assert_eq!(router.route("gpu shader task").unwrap().route, "gpu");

    // Explicit compaction resets WAL size to 0 and persists the latest generation.
    recovered.compact_snapshot().unwrap();
    assert_eq!(recovered.wal().unwrap().len_bytes(), 0);
    let snap: RouteStateSnapshot =
        serde_json::from_slice(&std::fs::read(&state_path).unwrap()).unwrap();
    assert_eq!(snap.generation, Generation(4));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wal_legacy_json_snapshot_migrates_without_wal_file() {
    let dir =
        std::env::temp_dir().join(format!("embedroute_wal_legacy_json_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state_path = dir.join("routes.state.json");
    let wal_path = wal_path_for(&state_path);

    let mut records = BTreeMap::new();
    records.insert(
        "billing".to_string(),
        RouteRecord::Active {
            generation: Generation(5),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        },
    );
    let snapshot = RouteStateSnapshot {
        generation: Generation(5),
        tombstone_gc_watermark: Generation(0),
        records,
    };
    std::fs::write(&state_path, serde_json::to_vec_pretty(&snapshot).unwrap()).unwrap();
    assert!(!wal_path.exists());

    let embedder = Arc::new(KeywordEmbedder::new());
    let store = RouteStore::load_or_new(
        embedder.clone(),
        RouterConfig::default(),
        state_path.clone(),
    )
    .unwrap();
    assert_eq!(store.active_generation().unwrap(), Generation(5));
    assert!(
        store
            .current_router()
            .unwrap()
            .route("check my invoice")
            .unwrap()
            .matched
    );

    // Stale mutation must not be appended to WAL.
    let stale = store
        .apply(RouteMutation::Upsert {
            generation: Generation(5),
            route: RouteDefinition {
                name: "billing".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(!stale.applied);
    assert_eq!(store.wal().unwrap().len_bytes(), 0);

    // Post-migration mutation appends to the new WAL and survives restart.
    store
        .apply(RouteMutation::Upsert {
            generation: Generation(6),
            route: RouteDefinition {
                name: "gpu".to_string(),
                utterances: vec!["compile wgsl shader".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(store.wal().unwrap().len_bytes() > 0);
    drop(store);

    let recovered = RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
    assert_eq!(recovered.active_generation().unwrap(), Generation(6));
    assert!(
        recovered
            .current_router()
            .unwrap()
            .route("check my invoice")
            .unwrap()
            .matched
    );
    assert!(
        recovered
            .current_router()
            .unwrap()
            .route("gpu shader task")
            .unwrap()
            .matched
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wal_recovery_skips_stale_wal_entries_older_than_snapshot() {
    let dir = std::env::temp_dir().join(format!(
        "embedroute_wal_stale_replay_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state_path = dir.join("routes.json");
    let wal_path = wal_path_for(&state_path);

    // Snapshot already holds billing deleted at generation 10.
    let mut records = BTreeMap::new();
    records.insert(
        "billing".to_string(),
        RouteRecord::Tombstone {
            generation: Generation(10),
        },
    );
    let snapshot = RouteStateSnapshot {
        generation: Generation(10),
        tombstone_gc_watermark: Generation(0),
        records,
    };
    std::fs::write(&state_path, serde_json::to_vec_pretty(&snapshot).unwrap()).unwrap();

    // Simulate a stale WAL entry left behind from before truncation.
    let wal = RouteWal::open(wal_path).unwrap();
    wal.append_and_sync(&RouteMutation::Upsert {
        generation: Generation(9),
        route: RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["check my invoice".to_string()],
            threshold: 0.8,
        },
    })
    .unwrap();
    drop(wal);

    let embedder = Arc::new(KeywordEmbedder::new());
    let recovered = RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
    assert_eq!(recovered.active_generation().unwrap(), Generation(10));
    assert!(
        !recovered
            .current_router()
            .unwrap()
            .route("check my invoice")
            .unwrap()
            .matched
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn incremental_upsert_and_delete_embed_only_mutated_route_utterances() {
    struct RecordingBatchEmbedder {
        batches: Mutex<Vec<Vec<String>>>,
    }

    impl RecordingBatchEmbedder {
        fn new() -> Self {
            Self {
                batches: Mutex::new(Vec::new()),
            }
        }

        fn take_batches(&self) -> Vec<Vec<String>> {
            std::mem::take(&mut *self.batches.lock().unwrap())
        }
    }

    impl TextEmbedder for RecordingBatchEmbedder {
        fn dim(&self) -> usize {
            3
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            let lower = text.to_ascii_lowercase();
            if lower.contains("alpha") || lower.contains("invoice") {
                Ok(vec![1.0, 0.0, 0.0])
            } else if lower.contains("beta") || lower.contains("shader") {
                Ok(vec![0.0, 1.0, 0.0])
            } else {
                Ok(vec![0.0, 0.0, 1.0])
            }
        }

        fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, RouterError> {
            self.batches
                .lock()
                .unwrap()
                .push(texts.iter().map(|t| (*t).to_string()).collect());
            texts.iter().map(|t| self.embed(t)).collect()
        }
    }

    let embedder = Arc::new(RecordingBatchEmbedder::new());
    let store = RouteStore::new(
        embedder.clone(),
        RouterConfig {
            document_prefix: Some("doc: ".to_string()),
            exact_cache_capacity: 16,
            ..Default::default()
        },
        None,
    );

    let up_a = store
        .apply(RouteMutation::Upsert {
            generation: Generation(1),
            route: RouteDefinition {
                name: "alpha".to_string(),
                utterances: vec!["alpha one".to_string(), "alpha two".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(up_a.applied);
    assert_eq!(
        embedder.take_batches(),
        vec![vec![
            "doc: alpha one".to_string(),
            "doc: alpha two".to_string()
        ]]
    );

    let up_b = store
        .apply(RouteMutation::Upsert {
            generation: Generation(2),
            route: RouteDefinition {
                name: "beta".to_string(),
                utterances: vec![
                    "beta one".to_string(),
                    "beta two".to_string(),
                    "beta three".to_string(),
                ],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(up_b.applied);
    assert_eq!(
        embedder.take_batches(),
        vec![vec![
            "doc: beta one".to_string(),
            "doc: beta two".to_string(),
            "doc: beta three".to_string(),
        ]]
    );

    // Updating route alpha embeds only alpha's new utterance.
    let upd_a = store
        .apply(RouteMutation::Upsert {
            generation: Generation(3),
            route: RouteDefinition {
                name: "alpha".to_string(),
                utterances: vec!["invoice check".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(upd_a.applied);
    assert_eq!(
        embedder.take_batches(),
        vec![vec!["doc: invoice check".to_string()]]
    );

    // Deleting a nonexistent route succeeds, records a tombstone, and embeds nothing.
    let del_missing = store
        .apply(RouteMutation::Delete {
            generation: Generation(4),
            name: "nonexistent".to_string(),
        })
        .unwrap();
    assert!(del_missing.applied);
    assert!(embedder.take_batches().is_empty());
    assert_eq!(store.snapshot_summary().unwrap().tombstone_count, 1);

    // Deleting alpha embeds nothing and leaves beta active.
    let del_a = store
        .apply(RouteMutation::Delete {
            generation: Generation(5),
            name: "alpha".to_string(),
        })
        .unwrap();
    assert!(del_a.applied);
    assert!(embedder.take_batches().is_empty());
    let r = store.current_router().unwrap();
    assert!(!r.route("invoice check").unwrap().matched);
    assert_eq!(r.route("shader run").unwrap().route, "beta");

    // Deleting the last active route yields an empty router with zero embeds.
    embedder.take_batches();
    let del_b = store
        .apply(RouteMutation::Delete {
            generation: Generation(6),
            name: "beta".to_string(),
        })
        .unwrap();
    assert!(del_b.applied);
    assert!(embedder.take_batches().is_empty());
    let empty = store.current_router().unwrap();
    assert_eq!(empty.num_utterances(), 0);
    assert!(!empty.route("shader run").unwrap().matched);
    assert_eq!(empty.route("shader run").unwrap().route, "fallback");

    // Upserting into the emptied router re-initializes the matrix with only the new route.
    embedder.take_batches();
    let re_add = store
        .apply(RouteMutation::Upsert {
            generation: Generation(7),
            route: RouteDefinition {
                name: "delta".to_string(),
                utterances: vec!["delta ready".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(re_add.applied);
    assert_eq!(
        embedder.take_batches(),
        vec![vec!["doc: delta ready".to_string()]]
    );
    let restored = store.current_router().unwrap();
    assert_eq!(restored.dim(), 3);
    assert_eq!(restored.route("delta ready").unwrap().route, "delta");
}

#[test]
fn incremental_dense_ivf_and_hybrid_scores_match_fresh_rebuild() {
    struct DeterministicEmbedder;

    impl TextEmbedder for DeterministicEmbedder {
        fn dim(&self) -> usize {
            8
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            let lower = text.to_ascii_lowercase();
            let mut v = vec![0.01_f32; 8];
            if let Some(bucket) = lower
                .split('_')
                .nth(1)
                .and_then(|s| s.parse::<usize>().ok())
            {
                v[bucket % 8] = 1.0;
                v[(bucket + 3) % 8] = 0.25;
            } else {
                for (i, b) in lower.bytes().enumerate() {
                    v[i % 8] += f32::from(b % 7) * 0.05;
                }
            }
            Ok(v)
        }
    }

    fn assert_decisions_match(
        inc: &SemanticRouter,
        fresh: &SemanticRouter,
        queries: &[&str],
        top_k: usize,
    ) {
        for &q in queries {
            let d_inc = inc.route_with_top_k(q, top_k).unwrap();
            let d_fresh = fresh.route_with_top_k(q, top_k).unwrap();
            assert_eq!(d_inc.matched, d_fresh.matched, "matched mismatch for {q}");
            assert_eq!(d_inc.route, d_fresh.route, "route mismatch for {q}");
            assert!(
                (d_inc.score - d_fresh.score).abs() <= 1e-4,
                "score mismatch for {q}: inc={} fresh={}",
                d_inc.score,
                d_fresh.score
            );
            assert_eq!(d_inc.top_k.len(), d_fresh.top_k.len(), "top_k len for {q}");
            for (c_inc, c_fresh) in d_inc.top_k.iter().zip(d_fresh.top_k.iter()) {
                assert_eq!(c_inc.route, c_fresh.route, "top_k route for {q}");
                assert!(
                    (c_inc.score - c_fresh.score).abs() <= 1e-4,
                    "top_k score for {q} route {}: inc={} fresh={}",
                    c_inc.route,
                    c_inc.score,
                    c_fresh.score
                );
            }
        }
    }

    let embedder: Arc<dyn TextEmbedder> = Arc::new(DeterministicEmbedder);
    let queries = [
        "q_0 refund invoice",
        "q_1 kubernetes pod restart",
        "q_2 wgsl shader compiler",
        "q_3 database migration plan",
        "q_4 billing statement tax",
        "q_5 oauth token revoke",
        "unmatched random phrase",
    ];

    // 1. Dense + Hybrid (alpha = 0.45) and pure Dense (alpha = 0.0).
    for alpha in [0.0_f32, 0.45_f32] {
        let cfg = RouterConfig {
            exact_cache_capacity: 0,
            hybrid_alpha: alpha,
            ..Default::default()
        };
        let store = RouteStore::new(embedder.clone(), cfg.clone(), None);
        let initial = vec![
            RouteDefinition {
                name: "billing".to_string(),
                utterances: vec![
                    "u_0 refund invoice discrepancy".to_string(),
                    "u_0 billing statement tax".to_string(),
                ],
                threshold: 0.3,
            },
            RouteDefinition {
                name: "ops".to_string(),
                utterances: vec![
                    "u_1 restart kubernetes pod".to_string(),
                    "u_1 drain cluster node".to_string(),
                ],
                threshold: 0.3,
            },
            RouteDefinition {
                name: "gpu".to_string(),
                utterances: vec!["u_2 compile wgsl shader pipeline".to_string()],
                threshold: 0.3,
            },
            RouteDefinition {
                name: "db".to_string(),
                utterances: vec!["u_3 schema database migration".to_string()],
                threshold: 0.3,
            },
        ];
        let mut next_gen = 1_u64;
        for route in initial {
            store
                .apply(RouteMutation::Upsert {
                    generation: Generation(next_gen),
                    route,
                })
                .unwrap();
            next_gen += 1;
        }
        // Upsert existing route (shrink utterances), delete one, add one.
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(next_gen),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["u_4 billing invoice tax ledger".to_string()],
                    threshold: 0.3,
                },
            })
            .unwrap();
        next_gen += 1;
        store
            .apply(RouteMutation::Delete {
                generation: Generation(next_gen),
                name: "db".to_string(),
            })
            .unwrap();
        next_gen += 1;
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(next_gen),
                route: RouteDefinition {
                    name: "auth".to_string(),
                    utterances: vec![
                        "u_5 oauth token revoke".to_string(),
                        "u_5 rotate api key".to_string(),
                    ],
                    threshold: 0.3,
                },
            })
            .unwrap();

        let inc = store.current_router().unwrap();
        let fresh =
            SemanticRouter::new(embedder.clone(), store.active_routes().unwrap(), cfg).unwrap();
        assert_decisions_match(&inc, &fresh, &queries, 10);
    }

    // 2. IVF incremental updates, rebuild (>25% tombstoned & >2x active rows), and <= clusters guard.
    let ivf_cfg = RouterConfig {
        exact_cache_capacity: 0,
        ivf_clusters: 4,
        ivf_nprobe: 2,
        hybrid_alpha: 0.3,
        ..Default::default()
    };
    let ivf_store = RouteStore::new(embedder.clone(), ivf_cfg.clone(), None);
    let mut next_gen = 1_u64;
    for c in 0..4_usize {
        ivf_store
            .apply(RouteMutation::Upsert {
                generation: Generation(next_gen),
                route: RouteDefinition {
                    name: format!("c{c}"),
                    utterances: (0..4).map(|i| format!("u_{c} term{c} item{i}")).collect(),
                    threshold: 0.3,
                },
            })
            .unwrap();
        next_gen += 1;
    }
    assert_eq!(ivf_store.current_router().unwrap().ivf_cluster_count(), 4);

    // Incremental upsert replacing c0 with same utterance count keeps tombstoned ratio 0%.
    ivf_store
        .apply(RouteMutation::Upsert {
            generation: Generation(next_gen),
            route: RouteDefinition {
                name: "c0".to_string(),
                utterances: (0..4)
                    .map(|i| format!("u_0 refund invoice item{i}"))
                    .collect(),
                threshold: 0.3,
            },
        })
        .unwrap();
    next_gen += 1;
    // Adding a 5th route increases active rows without triggering >2x rebuild yet.
    ivf_store
        .apply(RouteMutation::Upsert {
            generation: Generation(next_gen),
            route: RouteDefinition {
                name: "c4".to_string(),
                utterances: vec![
                    "u_4 billing statement tax".to_string(),
                    "u_4 ledger audit".to_string(),
                ],
                threshold: 0.3,
            },
        })
        .unwrap();
    next_gen += 1;
    let inc_ivf = ivf_store.current_router().unwrap();
    let fresh_ivf = SemanticRouter::new(
        embedder.clone(),
        ivf_store.active_routes().unwrap(),
        ivf_cfg.clone(),
    )
    .unwrap();
    assert_decisions_match(
        &inc_ivf,
        &fresh_ivf,
        &[
            "q_0 refund invoice",
            "q_1 term1",
            "q_2 term2",
            "q_3 term3",
            "q_4 billing statement tax",
        ],
        5,
    );

    // Delete two routes (tombstoned ratio > 25%) -> triggers rebuild over active rows.
    for name in ["c2", "c3"] {
        ivf_store
            .apply(RouteMutation::Delete {
                generation: Generation(next_gen),
                name: name.to_string(),
            })
            .unwrap();
        next_gen += 1;
    }
    let after_gc_rebuild = ivf_store.current_router().unwrap();
    assert_eq!(after_gc_rebuild.ivf_cluster_count(), 4);
    let fresh_after_del = SemanticRouter::new(
        embedder.clone(),
        ivf_store.active_routes().unwrap(),
        ivf_cfg.clone(),
    )
    .unwrap();
    assert_decisions_match(
        &after_gc_rebuild,
        &fresh_after_del,
        &[
            "q_0 refund invoice",
            "q_1 term1",
            "q_4 billing statement tax",
        ],
        5,
    );

    // Grow active count > 2x build_active_count -> triggers rebuild.
    ivf_store
        .apply(RouteMutation::Upsert {
            generation: Generation(next_gen),
            route: RouteDefinition {
                name: "big".to_string(),
                utterances: (0..24)
                    .map(|i| format!("u_5 oauth token revoke {i}"))
                    .collect(),
                threshold: 0.3,
            },
        })
        .unwrap();
    next_gen += 1;
    assert_eq!(ivf_store.current_router().unwrap().ivf_cluster_count(), 4);

    // Delete down to <= clusters (active_rows == 4 <= 4) -> IVF disables cleanly.
    for name in ["big", "c1", "c4"] {
        ivf_store
            .apply(RouteMutation::Delete {
                generation: Generation(next_gen),
                name: name.to_string(),
            })
            .unwrap();
        next_gen += 1;
    }
    let small = ivf_store.current_router().unwrap();
    assert_eq!(small.ivf_cluster_count(), 0);
    assert_eq!(small.route("q_0 refund invoice").unwrap().route, "c0");

    // 3. MatrixScorer refresh with >= 64 active rows ensures deleted slots never win.
    struct FullMatrixScorer {
        dim: usize,
        matrix: Vec<f32>,
        num_rows: usize,
    }
    impl MatrixScorer for FullMatrixScorer {
        fn score_queries(
            &self,
            queries: &[f32],
            num_queries: usize,
        ) -> Result<Vec<f32>, RouterError> {
            let mut out = Vec::with_capacity(num_queries * self.num_rows);
            for q in 0..num_queries {
                let qr = &queries[q * self.dim..(q + 1) * self.dim];
                for r in 0..self.num_rows {
                    let rr = &self.matrix[r * self.dim..(r + 1) * self.dim];
                    out.push(qr.iter().zip(rr.iter()).map(|(a, b)| a * b).sum());
                }
            }
            Ok(out)
        }
    }
    let factory: MatrixScorerFactory = Arc::new(|matrix, num_rows| {
        Some(Arc::new(FullMatrixScorer {
            dim: 8,
            matrix: matrix.to_vec(),
            num_rows,
        }))
    });
    let scored_store = RouteStore::new(
        embedder,
        RouterConfig {
            exact_cache_capacity: 0,
            ..Default::default()
        },
        None,
    )
    .with_matrix_scorer_factory(factory)
    .unwrap();
    scored_store
        .apply(RouteMutation::Upsert {
            generation: Generation(1),
            route: RouteDefinition {
                name: "keep_many".to_string(),
                utterances: (0..64).map(|i| format!("u_1 keep {i}")).collect(),
                threshold: 0.5,
            },
        })
        .unwrap();
    scored_store
        .apply(RouteMutation::Upsert {
            generation: Generation(2),
            route: RouteDefinition {
                name: "ephemeral".to_string(),
                utterances: vec!["u_6 ephemeral".to_string()],
                threshold: 0.5,
            },
        })
        .unwrap();
    assert_eq!(
        scored_store
            .current_router()
            .unwrap()
            .route("q_6 test")
            .unwrap()
            .route,
        "ephemeral"
    );
    scored_store
        .apply(RouteMutation::Delete {
            generation: Generation(3),
            name: "ephemeral".to_string(),
        })
        .unwrap();
    let after_scorer_del = scored_store.current_router().unwrap();
    let miss = after_scorer_del.route("q_6 test").unwrap();
    assert_ne!(miss.route, "ephemeral");
}

#[test]
fn incremental_compact_tombstones_reclaims_old_and_fences_stale_writes() {
    // Legacy snapshot JSON without tombstone_gc_watermark still deserializes cleanly.
    let legacy: RouteStateSnapshot =
        serde_json::from_str(r#"{"generation":7,"records":{}}"#).unwrap();
    assert_eq!(legacy.generation, Generation(7));
    assert_eq!(legacy.tombstone_gc_watermark, Generation(0));

    let dir =
        std::env::temp_dir().join(format!("embedroute_incremental_gc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let state_path = dir.join("routes.state.json");

    let embedder = Arc::new(KeywordEmbedder::new());
    let store = RouteStore::load_or_new(
        embedder.clone(),
        RouterConfig::default(),
        state_path.clone(),
    )
    .unwrap()
    .with_wal_compact_every(100);

    store
        .apply(RouteMutation::Upsert {
            generation: Generation(1),
            route: RouteDefinition {
                name: "keep".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    store
        .apply(RouteMutation::Upsert {
            generation: Generation(2),
            route: RouteDefinition {
                name: "old_del".to_string(),
                utterances: vec!["compile wgsl shader".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    store
        .apply(RouteMutation::Delete {
            generation: Generation(3),
            name: "old_del".to_string(),
        })
        .unwrap();
    store
        .apply(RouteMutation::Upsert {
            generation: Generation(4),
            route: RouteDefinition {
                name: "new_del".to_string(),
                utterances: vec!["gpu compute".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    store
        .apply(RouteMutation::Delete {
            generation: Generation(6),
            name: "new_del".to_string(),
        })
        .unwrap();
    assert!(store.wal().unwrap().len_bytes() > 0);
    assert_eq!(store.tombstone_gc_watermark().unwrap(), Generation(0));

    let removed = store.compact_tombstones(Generation(4)).unwrap();
    assert_eq!(removed, 1);
    assert_eq!(store.tombstone_gc_watermark().unwrap(), Generation(4));
    assert_eq!(store.wal().unwrap().len_bytes(), 0);

    let summary = store.snapshot_summary().unwrap();
    assert_eq!(summary.active_generation, Generation(6));
    assert_eq!(summary.active_count, 1);
    assert_eq!(summary.tombstone_count, 1);
    assert!(
        summary
            .routes
            .iter()
            .any(|r| r.name == "keep" && r.kind == "active")
    );
    assert!(
        summary
            .routes
            .iter()
            .any(|r| r.name == "new_del" && r.kind == "tombstone" && r.generation == Generation(6))
    );
    assert!(!summary.routes.iter().any(|r| r.name == "old_del"));

    // Any mutation <= watermark is fenced without invoking the embedder.
    let calls_before = embedder.call_count();
    for stale_gen in [Generation(3), Generation(4)] {
        let outcome = store
            .apply(RouteMutation::Upsert {
                generation: stale_gen,
                route: RouteDefinition {
                    name: "old_del".to_string(),
                    utterances: vec!["compile wgsl shader".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        assert!(!outcome.applied);
        assert_eq!(outcome.active_generation, Generation(6));
    }
    let stale_keep = store
        .apply(RouteMutation::Upsert {
            generation: Generation(4),
            route: RouteDefinition {
                name: "keep".to_string(),
                utterances: vec!["gpu shader".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(!stale_keep.applied);
    assert_eq!(embedder.call_count(), calls_before);

    // Newer tombstone (gen 6) still fences gen 5 even though gen 5 > watermark 4.
    let still_fenced = store
        .apply(RouteMutation::Upsert {
            generation: Generation(5),
            route: RouteDefinition {
                name: "new_del".to_string(),
                utterances: vec!["gpu compute".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(!still_fenced.applied);

    // Mutation strictly newer than watermark succeeds for the GC'd route.
    let resurrected = store
        .apply(RouteMutation::Upsert {
            generation: Generation(5),
            route: RouteDefinition {
                name: "old_del".to_string(),
                utterances: vec!["compile wgsl shader".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    assert!(resurrected.applied);
    drop(store);

    // Inject a stale WAL entry <= watermark to verify recovery also enforces the watermark.
    let wal = RouteWal::open(wal_path_for(&state_path)).unwrap();
    wal.append_and_sync(&RouteMutation::Upsert {
        generation: Generation(4),
        route: RouteDefinition {
            name: "ghost".to_string(),
            utterances: vec!["ghost route".to_string()],
            threshold: 0.5,
        },
    })
    .unwrap();
    drop(wal);

    let recovered = RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
    assert_eq!(recovered.tombstone_gc_watermark().unwrap(), Generation(4));
    assert_eq!(recovered.active_generation().unwrap(), Generation(6));
    let rec_summary = recovered.snapshot_summary().unwrap();
    assert!(!rec_summary.routes.iter().any(|r| r.name == "ghost"));
    assert!(
        rec_summary
            .routes
            .iter()
            .any(|r| r.name == "keep" && r.kind == "active")
    );
    assert!(
        rec_summary
            .routes
            .iter()
            .any(|r| r.name == "new_del" && r.kind == "tombstone")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compact_tombstones_fault_leaves_memory_watermark_and_tombstones_unchanged() {
    use std::sync::atomic::AtomicBool;

    let dir = std::env::temp_dir().join(format!(
        "embedroute_compact_tombstones_fault_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let state_path = dir.join("routes.state.json");
    let armed = Arc::new(AtomicBool::new(false));
    let hook: PersistenceFaultHook = {
        let armed = armed.clone();
        Arc::new(move |point| {
            if point == PersistenceFaultPoint::AfterSnapshotTempWrite
                && armed.load(Ordering::SeqCst)
            {
                return Err(RouterError::Io(std::io::Error::other(
                    "injected AfterSnapshotTempWrite",
                )));
            }
            Ok(())
        })
    };

    let embedder = Arc::new(KeywordEmbedder::new());
    let store = RouteStore::load_or_new(embedder, RouterConfig::default(), state_path)
        .unwrap()
        .with_wal_compact_every(100)
        .with_persistence_fault_hook(hook);

    store
        .apply(RouteMutation::Upsert {
            generation: Generation(1),
            route: RouteDefinition {
                name: "keep".to_string(),
                utterances: vec!["check my invoice".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    store
        .apply(RouteMutation::Upsert {
            generation: Generation(2),
            route: RouteDefinition {
                name: "old_del".to_string(),
                utterances: vec!["compile wgsl shader".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    store
        .apply(RouteMutation::Delete {
            generation: Generation(3),
            name: "old_del".to_string(),
        })
        .unwrap();
    store
        .apply(RouteMutation::Upsert {
            generation: Generation(4),
            route: RouteDefinition {
                name: "new_del".to_string(),
                utterances: vec!["gpu compute".to_string()],
                threshold: 0.8,
            },
        })
        .unwrap();
    store
        .apply(RouteMutation::Delete {
            generation: Generation(6),
            name: "new_del".to_string(),
        })
        .unwrap();
    let wal_len_before = store.wal().unwrap().len_bytes();
    assert!(wal_len_before > 0);

    armed.store(true, Ordering::SeqCst);
    let err = store.compact_tombstones(Generation(4)).unwrap_err();
    assert!(err.to_string().contains("AfterSnapshotTempWrite"));

    // In-memory watermark, tombstones, and WAL must remain unchanged on snapshot failure.
    assert_eq!(store.tombstone_gc_watermark().unwrap(), Generation(0));
    assert_eq!(store.wal().unwrap().len_bytes(), wal_len_before);
    let summary = store.snapshot_summary().unwrap();
    assert_eq!(summary.active_count, 1);
    assert_eq!(summary.tombstone_count, 2);
    assert!(summary.routes.iter().any(|r| {
        r.name == "old_del" && r.kind == "tombstone" && r.generation == Generation(3)
    }));
    assert!(summary.routes.iter().any(|r| {
        r.name == "new_del" && r.kind == "tombstone" && r.generation == Generation(6)
    }));

    // Once the fault clears, compaction advances watermark and drops the old tombstone.
    armed.store(false, Ordering::SeqCst);
    assert_eq!(store.compact_tombstones(Generation(4)).unwrap(), 1);
    assert_eq!(store.tombstone_gc_watermark().unwrap(), Generation(4));
    assert_eq!(store.wal().unwrap().len_bytes(), 0);
    assert_eq!(store.snapshot_summary().unwrap().tombstone_count, 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ivf_compacts_slots_on_high_tombstones_without_subsequent_rebuild_thrash() {
    struct BucketEmbedder;
    impl TextEmbedder for BucketEmbedder {
        fn dim(&self) -> usize {
            8
        }
        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            let mut v = vec![0.01_f32; 8];
            let bucket = text
                .to_ascii_lowercase()
                .split('_')
                .nth(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            v[bucket % 8] = 1.0;
            Ok(v)
        }
    }

    let embedder: Arc<dyn TextEmbedder> = Arc::new(BucketEmbedder);
    let cfg = RouterConfig {
        exact_cache_capacity: 0,
        ivf_clusters: 4,
        ivf_nprobe: 2,
        hybrid_alpha: 0.3,
        ..Default::default()
    };
    let store = RouteStore::new(embedder.clone(), cfg.clone(), None);
    let mut next_gen = 1_u64;
    for c in 0..5_usize {
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(next_gen),
                route: RouteDefinition {
                    name: format!("c{c}"),
                    utterances: (0..4).map(|i| format!("u_{c} term{c} item{i}")).collect(),
                    threshold: 0.3,
                },
            })
            .unwrap();
        next_gen += 1;
    }
    let initial = store.current_router().unwrap();
    assert!(initial.free_slots.is_empty());
    assert_eq!(initial.utterance_active.len(), 20);
    // After crossing >2x of the initial 8-row IVF build, build_active_count advances to 20.
    assert_eq!(initial.ivf.as_ref().unwrap().build_active_count, 20);

    // Deleting 4/20 (20%, not > 25%) removes incrementally without compacting or rebuilding.
    store
        .apply(RouteMutation::Delete {
            generation: Generation(next_gen),
            name: "c4".to_string(),
        })
        .unwrap();
    next_gen += 1;
    let after_one_del = store.current_router().unwrap();
    assert_eq!(after_one_del.free_slots.len(), 4);
    assert_eq!(after_one_del.ivf.as_ref().unwrap().build_active_count, 20);

    // Deleting another 4/20 (40% > 25%) physically compacts slots and rebuilds IVF/sparse.
    store
        .apply(RouteMutation::Delete {
            generation: Generation(next_gen),
            name: "c3".to_string(),
        })
        .unwrap();
    next_gen += 1;
    let compacted = store.current_router().unwrap();
    assert!(compacted.free_slots.is_empty());
    assert_eq!(compacted.utterance_active.len(), 12);
    assert!(compacted.utterance_active.iter().all(|&a| a));
    assert_eq!(compacted.utterance_route_idx.len(), 12);
    assert_eq!(compacted.utterance_matrix.len(), 12 * 8);
    assert_eq!(
        compacted.route_rows.values().map(Vec::len).sum::<usize>(),
        12
    );
    assert!(
        compacted
            .route_rows
            .values()
            .flatten()
            .all(|&slot| slot < 12)
    );
    assert_eq!(compacted.sparse.as_ref().unwrap().doc_tfs.len(), 12);
    assert_eq!(compacted.ivf.as_ref().unwrap().build_active_count, 12);

    let fresh = SemanticRouter::new(embedder, store.active_routes().unwrap(), cfg).unwrap();
    for q in ["q_0 term0", "q_1 term1", "q_2 term2"] {
        let inc_d = compacted.route_with_top_k(q, 5).unwrap();
        let fresh_d = fresh.route_with_top_k(q, 5).unwrap();
        assert_eq!(inc_d.route, fresh_d.route);
        assert!((inc_d.score - fresh_d.score).abs() <= 1e-4);
    }

    // Subsequent mutations stay incremental and do not keep thrashing IVF rebuilds.
    store
        .apply(RouteMutation::Upsert {
            generation: Generation(next_gen),
            route: RouteDefinition {
                name: "c5".to_string(),
                utterances: vec!["u_5 alpha".to_string(), "u_5 beta".to_string()],
                threshold: 0.3,
            },
        })
        .unwrap();
    next_gen += 1;
    let after_add = store.current_router().unwrap();
    assert!(after_add.free_slots.is_empty());
    assert_eq!(after_add.ivf.as_ref().unwrap().build_active_count, 12);

    store
        .apply(RouteMutation::Upsert {
            generation: Generation(next_gen),
            route: RouteDefinition {
                name: "c5".to_string(),
                utterances: vec!["u_5 gamma".to_string()],
                threshold: 0.3,
            },
        })
        .unwrap();
    let after_shrink = store.current_router().unwrap();
    assert_eq!(after_shrink.free_slots.len(), 1);
    assert_eq!(after_shrink.ivf.as_ref().unwrap().build_active_count, 12);
}

#[test]
fn seed_if_empty_returns_false_after_deleting_and_compacting_all_routes() {
    let dir = std::env::temp_dir().join(format!("embedroute_seed_after_gc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let state_path = dir.join("routes.state.json");

    let embedder = Arc::new(KeywordEmbedder::new());
    let fresh_mem = RouteStore::new(embedder.clone(), RouterConfig::default(), None);
    let seed_routes = vec![RouteDefinition {
        name: "billing".to_string(),
        utterances: vec!["check my invoice".to_string()],
        threshold: 0.8,
    }];
    assert!(
        fresh_mem
            .seed_if_empty(seed_routes.clone(), Generation(1))
            .unwrap()
    );

    let store = RouteStore::load_or_new(
        embedder.clone(),
        RouterConfig::default(),
        state_path.clone(),
    )
    .unwrap();
    assert!(
        store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: seed_routes[0].clone(),
            })
            .unwrap()
            .applied
    );
    assert!(
        store
            .apply(RouteMutation::Delete {
                generation: Generation(2),
                name: "billing".to_string(),
            })
            .unwrap()
            .applied
    );
    assert_eq!(store.compact_tombstones(Generation(2)).unwrap(), 1);
    assert_eq!(store.snapshot_summary().unwrap().active_count, 0);
    assert_eq!(store.snapshot_summary().unwrap().tombstone_count, 0);
    assert_eq!(store.tombstone_gc_watermark().unwrap(), Generation(2));

    assert!(
        !store
            .seed_if_empty(seed_routes.clone(), Generation(1))
            .unwrap()
    );
    assert!(store.active_routes().unwrap().is_empty());
    drop(store);

    let reopened = RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
    assert!(!reopened.seed_if_empty(seed_routes, Generation(1)).unwrap());
    assert!(reopened.active_routes().unwrap().is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tenant_cache_isolates_exact_and_semantic_hits() {
    let (router, _) = build_router();
    let router = router.with_semantic_cache(16, 0.95).unwrap();

    let a1 = router
        .route_with_tenant_top_k(Some("tenant-a"), "check my invoice", 2)
        .unwrap();
    assert!(!a1.cache_hit);

    let a2 = router
        .route_with_tenant_top_k(Some("tenant-a"), "check my invoice", 2)
        .unwrap();
    assert!(a2.cache_hit);

    let b1 = router
        .route_with_tenant_top_k(Some("tenant-b"), "check my invoice", 2)
        .unwrap();
    assert!(!b1.cache_hit);

    let b2 = router
        .route_with_tenant_top_k(Some("tenant-b"), "billing question", 2)
        .unwrap();
    assert!(b2.cache_hit);
}

#[test]
fn local_fs_snapshot_backend_roundtrips_bytes_atomically() {
    let dir = std::env::temp_dir().join(format!(
        "embedroute_snapshot_backend_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let backend = LocalFsSnapshotBackend::new(dir.join("snap.bin"));
    assert!(backend.load().unwrap().is_none());
    backend.store(b"gen-42-snapshot").unwrap();
    assert_eq!(
        backend.load().unwrap().as_deref(),
        Some(&b"gen-42-snapshot"[..])
    );
    let _ = std::fs::remove_dir_all(&dir);
}

use super::*;

#[test]
fn encodes_f32_base64_and_verifies_bearer() {
    let encoded = encode_f32_base64(&[1.0]);
    assert_eq!(encoded, "AACAPw==");
    assert!(verify_bearer(Some("secret-123"), Some("Bearer secret-123")));
    assert!(verify_bearer(Some("secret-123"), Some("bearer secret-123")));
    assert!(!verify_bearer(Some("secret-123"), Some("Bearer wrong")));
    assert!(!verify_bearer(Some("secret-123"), None));
    assert!(verify_bearer(None, None));
}

#[test]
fn retrieval_benchmark_row_serializes_memory_breakdown_fields() {
    let row = RetrievalBenchmarkRow {
        model: "test-model".to_string(),
        adapter: "test-adapter".to_string(),
        backend: "gpu".to_string(),
        precision: "f32".to_string(),
        mode: "dense".to_string(),
        documents: 10,
        queries: 4,
        iters: 3,
        recall_at_1: 0.5,
        recall_at_5: 0.75,
        recall_at_10: 1.0,
        ndcg_at_10: 0.8,
        mrr: 0.65,
        p50_ms: 1.2,
        p95_ms: 2.3,
        queries_per_sec: 100.0,
        weight_bytes: Some(4096),
        index_bytes: 512,
        process_rss_bytes: Some(8192),
        scratch_bytes: Some(1024),
        kv_cache_bytes: Some(2048),
        peak_vram_estimate_bytes: Some(7168),
        rerank: RetrievalRerankStrategy::None,
        rerank_top_k: None,
        stages: Vec::new(),
    };
    let value = serde_json::to_value(&row).expect("serialize RetrievalBenchmarkRow");
    assert_eq!(
        value.get("scratch_bytes").and_then(|v| v.as_u64()),
        Some(1024)
    );
    assert_eq!(
        value.get("kv_cache_bytes").and_then(|v| v.as_u64()),
        Some(2048)
    );
    assert_eq!(
        value
            .get("peak_vram_estimate_bytes")
            .and_then(|v| v.as_u64()),
        Some(7168)
    );
    let roundtrip: RetrievalBenchmarkRow =
        serde_json::from_value(value).expect("deserialize RetrievalBenchmarkRow");
    assert_eq!(roundtrip.scratch_bytes, Some(1024));
    assert_eq!(roundtrip.kv_cache_bytes, Some(2048));
    assert_eq!(roundtrip.peak_vram_estimate_bytes, Some(7168));
}

mod replication_tests {
    use std::sync::atomic::AtomicUsize;

    use embedroute_core::ModernBertWeights;
    use embedroute_router::RouterError;
    use safetensors::tensor::{Dtype, TensorView, serialize};

    use super::*;

    struct KeywordEmbedder;

    impl TextEmbedder for KeywordEmbedder {
        fn dim(&self) -> usize {
            3
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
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

    fn dummy_bert_embedder() -> Arc<backend::BertEmbedder> {
        let hf_cfg_json = r#"{
                "model_type": "qwen2",
                "vocab_size": 8,
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": 8,
                "max_position_embeddings": 16,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": true
            }"#;
        let cfg = match ModelConfig::from_hf_config_str(hf_cfg_json, None).unwrap() {
            ModelConfig::ModernBert(c) => c,
            _ => panic!("expected ModernBertConfig"),
        };
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let raw: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "model.embed_tokens.weight".into(),
                vec![cfg.vocab_size, h],
                vec![0.01; cfg.vocab_size * h],
            ),
            ("model.norm.weight".into(), vec![h], vec![1.0; h]),
            (
                "model.layers.0.input_layernorm.weight".into(),
                vec![h],
                vec![1.0; h],
            ),
            (
                "model.layers.0.self_attn.q_proj.weight".into(),
                vec![h, h],
                vec![0.01; h * h],
            ),
            (
                "model.layers.0.self_attn.q_proj.bias".into(),
                vec![h],
                vec![0.0; h],
            ),
            (
                "model.layers.0.self_attn.k_proj.weight".into(),
                vec![h, h],
                vec![0.01; h * h],
            ),
            (
                "model.layers.0.self_attn.k_proj.bias".into(),
                vec![h],
                vec![0.0; h],
            ),
            (
                "model.layers.0.self_attn.v_proj.weight".into(),
                vec![h, h],
                vec![0.01; h * h],
            ),
            (
                "model.layers.0.self_attn.v_proj.bias".into(),
                vec![h],
                vec![0.0; h],
            ),
            (
                "model.layers.0.self_attn.o_proj.weight".into(),
                vec![h, h],
                vec![0.01; h * h],
            ),
            (
                "model.layers.0.post_attention_layernorm.weight".into(),
                vec![h],
                vec![1.0; h],
            ),
            (
                "model.layers.0.mlp.gate_proj.weight".into(),
                vec![inter, h],
                vec![0.01; inter * h],
            ),
            (
                "model.layers.0.mlp.up_proj.weight".into(),
                vec![inter, h],
                vec![0.01; inter * h],
            ),
            (
                "model.layers.0.mlp.down_proj.weight".into(),
                vec![h, inter],
                vec![0.01; h * inter],
            ),
        ];
        let byte_entries: Vec<(String, Vec<usize>, Vec<u8>)> = raw
            .into_iter()
            .map(|(n, s, v)| (n, s, v.into_iter().flat_map(f32::to_le_bytes).collect()))
            .collect();
        let mut tensors = HashMap::new();
        for (n, s, b) in &byte_entries {
            tensors.insert(
                n.clone(),
                TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
            );
        }
        let st_bytes = serialize(&tensors, None).unwrap();
        let weights = ModernBertWeights::from_safetensors_bytes(&st_bytes, cfg).unwrap();
        let tok_json = serde_json::json!({
                "model": {
                    "type": "WordPiece",
                    "unk_token": "[UNK]",
                    "vocab": { "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "a": 4, "b": 5, "c": 6, "d": 7 }
                }
            })
            .to_string();
        let tokenizer = Arc::new(AnyTokenizer::from_tokenizer_json_str(&tok_json).unwrap());
        Arc::new(
            backend::BertEmbedder::from_model_weights(
                ModelWeights::ModernBert(Box::new(weights)),
                tokenizer,
                16,
                "dummy-repl",
                WeightPrecision::F32,
                true,
            )
            .unwrap(),
        )
    }

    struct ReplicaNode {
        base_url: String,
        store: Arc<RouteStore>,
        hot_router: HotRouter,
        runtime: ServerRuntime,
        handle: tokio::task::JoinHandle<()>,
    }

    impl Drop for ReplicaNode {
        fn drop(&mut self) {
            self.handle.abort();
        }
    }

    async fn spawn_replica(
        store: Option<Arc<RouteStore>>,
        api_key: Option<&str>,
        dummy_emb: Arc<backend::BertEmbedder>,
    ) -> ReplicaNode {
        let (hot_router, fallback_store) = if let Some(s) = &store {
            (
                HotRouter::with_generation(
                    s.current_router().unwrap(),
                    s.active_generation().unwrap().0,
                ),
                s.clone(),
            )
        } else {
            let s = Arc::new(RouteStore::new(
                Arc::new(KeywordEmbedder),
                RouterConfig::default(),
                None,
            ));
            (HotRouter::new(s.current_router().unwrap()), s)
        };
        let runtime = ServerRuntime {
            api_key: api_key.map(Arc::from),
            ..ServerRuntime::default()
        };
        let mut app_state =
            http::AppState::new(hot_router.clone(), dummy_emb).with_runtime(runtime.clone());
        if let Some(s) = store {
            app_state = app_state.with_route_store(s);
        }
        let app = http::build_http_router(app_state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        ReplicaNode {
            base_url: format!("http://{addr}"),
            store: fallback_store,
            hot_router,
            runtime,
            handle,
        }
    }

    fn temp_state_path(label: &str) -> (PathBuf, PathBuf) {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "embedroute_repl_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = dir.join("routes.state.json");
        (dir, state)
    }

    fn auth_header(token: &str) -> String {
        format!("Bearer {token}")
    }

    #[tokio::test]
    async fn replication_fences_out_of_order_writes_and_invalidates_l1_l15_caches() {
        let dummy_emb = dummy_bert_embedder();
        let (p_dir, p_state) = temp_state_path("primary_fence");
        let (r_dir, r_state) = temp_state_path("replica_fence");

        let primary_store = Arc::new(
            RouteStore::load_or_new(Arc::new(KeywordEmbedder), RouterConfig::default(), p_state)
                .unwrap()
                .with_semantic_cache(16, 0.95)
                .unwrap(),
        );
        let replica_store = Arc::new(
            RouteStore::load_or_new(Arc::new(KeywordEmbedder), RouterConfig::default(), r_state)
                .unwrap()
                .with_semantic_cache(16, 0.95)
                .unwrap(),
        );

        let token = "repl-secret";
        let primary = spawn_replica(Some(primary_store), Some(token), dummy_emb.clone()).await;
        let replica = spawn_replica(Some(replica_store), Some(token), dummy_emb).await;
        let client = build_replication_client().unwrap();

        // Auth check: unauthenticated requests to /v1/routes/log and /v1/routes/replicate fail with 401.
        let unauth_log = client
            .get(format!("{}/v1/routes/log?since_gen=0", primary.base_url))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth_log.status(), reqwest::StatusCode::UNAUTHORIZED);
        let unauth_repl = client
            .post(format!("{}/v1/routes/replicate", replica.base_url))
            .header(::http::header::CONTENT_TYPE, "application/json")
            .body(r#"{"mutations":[]}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(unauth_repl.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Push out-of-order batch directly to primary via POST /v1/routes/replicate: gen 2 then stale gen 1.
        let batch = http::ReplicateRoutesRequest {
            mutations: vec![
                RouteMutation::Upsert {
                    generation: Generation(2),
                    route: RouteDefinition {
                        name: "billing".to_string(),
                        utterances: vec!["compile wgsl shader".to_string()],
                        threshold: 0.8,
                    },
                },
                RouteMutation::Upsert {
                    generation: Generation(1),
                    route: RouteDefinition {
                        name: "billing".to_string(),
                        utterances: vec!["check my invoice".to_string()],
                        threshold: 0.8,
                    },
                },
            ],
        };
        let push_resp = client
            .post(format!("{}/v1/routes/replicate", primary.base_url))
            .header(::http::header::AUTHORIZATION, auth_header(token))
            .header(::http::header::CONTENT_TYPE, "application/json")
            .body(serde_json::to_vec(&batch).unwrap())
            .send()
            .await
            .unwrap();
        assert_eq!(push_resp.status(), reqwest::StatusCode::OK);
        let push_body: http::ReplicateRoutesResponse =
            serde_json::from_slice(&push_resp.bytes().await.unwrap()).unwrap();
        assert_eq!(push_body.active_generation, Generation(2));
        assert!(push_body.outcomes[0].applied);
        assert!(!push_body.outcomes[1].applied);

        // Pull into replica and warm L1 + L1.5 caches on replica.
        let repl_cfg = ReplicationConfig {
            control_plane_url: primary.base_url.clone(),
            interval: Duration::from_millis(50),
            bearer_token: Some(Arc::from(token)),
        };
        let synced = sync_replica_once(
            &client,
            &repl_cfg,
            &replica.store,
            &replica.hot_router,
            &replica.runtime.replication_lag_generations,
        )
        .await
        .unwrap();
        assert_eq!(
            synced,
            ReplicationSyncOutcome::AppliedDelta {
                applied_count: 1,
                active_generation: Generation(2),
            }
        );
        assert_eq!(replica.runtime.replication_lag_generations(), 0);

        let r_before = replica.hot_router.current().unwrap();
        let first = r_before.route("gpu shader task").unwrap();
        assert!(first.matched);
        assert_eq!(first.route, "billing");
        let l1_hit = r_before.route("gpu shader task").unwrap();
        assert!(l1_hit.cache_hit);
        let l1_5_hit = r_before.route("another gpu pipeline").unwrap();
        assert!(l1_5_hit.cache_hit);
        assert!(!r_before.route("check my invoice").unwrap().matched);

        // Delete route on primary at gen 3 via POST /v1/routes/mutate.
        let del = RouteMutation::Delete {
            generation: Generation(3),
            name: "billing".to_string(),
        };
        let del_resp = client
            .post(format!("{}/v1/routes/mutate", primary.base_url))
            .header(::http::header::AUTHORIZATION, auth_header(token))
            .header(::http::header::CONTENT_TYPE, "application/json")
            .body(serde_json::to_vec(&del).unwrap())
            .send()
            .await
            .unwrap();
        assert_eq!(del_resp.status(), reqwest::StatusCode::OK);

        // Sync tombstone delete to replica; L1 and L1.5 caches must be cleared.
        let synced_del = sync_replica_once(
            &client,
            &repl_cfg,
            &replica.store,
            &replica.hot_router,
            &replica.runtime.replication_lag_generations,
        )
        .await
        .unwrap();
        assert_eq!(
            synced_del,
            ReplicationSyncOutcome::AppliedDelta {
                applied_count: 1,
                active_generation: Generation(3),
            }
        );
        let r_after = replica.hot_router.current().unwrap();
        let stats_after = r_after.stats().unwrap();
        assert_eq!(stats_after.l1_entries, 0);
        assert_eq!(stats_after.l1_5_entries, 0);
        let after_exact = r_after.route("gpu shader task").unwrap();
        assert!(!after_exact.matched);
        assert!(!after_exact.cache_hit);
        assert_eq!(after_exact.route, "fallback");
        let after_sem = r_after.route("another gpu pipeline").unwrap();
        assert!(!after_sem.matched);
        assert_eq!(after_sem.route, "fallback");
        let stats_post = r_after.stats().unwrap();
        assert_eq!(stats_post.l1_hits, 0);
        assert_eq!(stats_post.l1_5_hits, 1);

        // Stale upsert pushed to replica must NOT resurrect tombstoned route.
        let stale_push = http::ReplicateRoutesRequest {
            mutations: vec![RouteMutation::Upsert {
                generation: Generation(2),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["compile wgsl shader".to_string()],
                    threshold: 0.8,
                },
            }],
        };
        let stale_resp = client
            .post(format!("{}/v1/routes/replicate", replica.base_url))
            .header(::http::header::AUTHORIZATION, auth_header(token))
            .header(::http::header::CONTENT_TYPE, "application/json")
            .body(serde_json::to_vec(&stale_push).unwrap())
            .send()
            .await
            .unwrap();
        let stale_body: http::ReplicateRoutesResponse =
            serde_json::from_slice(&stale_resp.bytes().await.unwrap()).unwrap();
        assert!(!stale_body.outcomes[0].applied);
        assert!(
            !replica
                .hot_router
                .current()
                .unwrap()
                .route("gpu shader task")
                .unwrap()
                .matched
        );

        // Verify /metrics exposes embedroute_replication_lag_generations.
        replica
            .runtime
            .replication_lag_generations
            .store(7, Ordering::Release);
        let metrics_text = client
            .get(format!("{}/metrics", replica.base_url))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(metrics_text.contains("embedroute_replication_lag_generations 7"));

        let _ = std::fs::remove_dir_all(&p_dir);
        let _ = std::fs::remove_dir_all(&r_dir);
    }

    #[tokio::test]
    async fn replication_410_gone_watermark_snapshot_sync_and_restart_catchup() {
        let dummy_emb = dummy_bert_embedder();
        let (p_dir, p_state) = temp_state_path("primary_gc");
        let (r_dir, r_state) = temp_state_path("replica_gc");

        let primary_store = Arc::new(
            RouteStore::load_or_new(Arc::new(KeywordEmbedder), RouterConfig::default(), p_state)
                .unwrap()
                .with_wal_compact_every(100),
        );
        let replica_store = Arc::new(
            RouteStore::load_or_new(
                Arc::new(KeywordEmbedder),
                RouterConfig::default(),
                r_state.clone(),
            )
            .unwrap(),
        );

        // Replica initially syncs gen 1 ("old_route").
        primary_store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "old_route".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();

        let primary = spawn_replica(Some(primary_store.clone()), None, dummy_emb.clone()).await;
        let replica = spawn_replica(Some(replica_store), None, dummy_emb.clone()).await;
        let client = build_replication_client().unwrap();
        let repl_cfg = ReplicationConfig {
            control_plane_url: primary.base_url.clone(),
            interval: Duration::from_millis(50),
            bearer_token: None,
        };

        sync_replica_once(
            &client,
            &repl_cfg,
            &replica.store,
            &replica.hot_router,
            &replica.runtime.replication_lag_generations,
        )
        .await
        .unwrap();
        assert_eq!(replica.store.active_generation().unwrap(), Generation(1));
        assert!(
            replica
                .hot_router
                .current()
                .unwrap()
                .route("check my invoice")
                .unwrap()
                .matched
        );

        // Simulate replica going offline (drop node + store), then restart from disk later.
        drop(replica);

        // Primary deletes "old_route" at gen 2, adds "gpu_route" at gen 3, compacts tombstones at watermark 2.
        primary_store
            .apply(RouteMutation::Delete {
                generation: Generation(2),
                name: "old_route".to_string(),
            })
            .unwrap();
        primary_store
            .apply(RouteMutation::Upsert {
                generation: Generation(3),
                route: RouteDefinition {
                    name: "gpu_route".to_string(),
                    utterances: vec!["compile wgsl shader".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        let removed = primary_store.compact_tombstones(Generation(2)).unwrap();
        assert_eq!(removed, 1);

        // Raw GET /v1/routes/log?since_gen=1 must return 410 Gone with snapshot.
        let gone_resp = client
            .get(format!("{}/v1/routes/log?since_gen=1", primary.base_url))
            .send()
            .await
            .unwrap();
        assert_eq!(gone_resp.status(), reqwest::StatusCode::GONE);
        let gone_body: http::RouteLogResponse =
            serde_json::from_slice(&gone_resp.bytes().await.unwrap()).unwrap();
        assert_eq!(gone_body.tombstone_gc_watermark, Generation(2));
        assert!(gone_body.entries.is_empty());
        assert!(gone_body.snapshot.is_some());

        // Restart replica from persisted disk state; it resumes from since_gen=1 -> 410 Gone snapshot sync.
        let restarted_store = Arc::new(
            RouteStore::load_or_new(Arc::new(KeywordEmbedder), RouterConfig::default(), r_state)
                .unwrap(),
        );
        assert_eq!(restarted_store.active_generation().unwrap(), Generation(1));
        let restarted = spawn_replica(Some(restarted_store), None, dummy_emb.clone()).await;

        let snap_outcome = sync_replica_once(
            &client,
            &repl_cfg,
            &restarted.store,
            &restarted.hot_router,
            &restarted.runtime.replication_lag_generations,
        )
        .await
        .unwrap();
        assert_eq!(
            snap_outcome,
            ReplicationSyncOutcome::AppliedSnapshot {
                active_generation: Generation(3),
                tombstone_gc_watermark: Generation(2),
            }
        );
        assert_eq!(
            restarted.store.tombstone_gc_watermark().unwrap(),
            Generation(2)
        );
        assert_eq!(restarted.store.wal().unwrap().len_bytes(), 0);
        assert_eq!(restarted.runtime.replication_lag_generations(), 0);
        let restarted_router = restarted.hot_router.current().unwrap();
        assert!(!restarted_router.route("check my invoice").unwrap().matched);
        assert_eq!(
            restarted_router.route("gpu shader").unwrap().route,
            "gpu_route"
        );

        // Subsequent delta after snapshot sync (gen 4) replicates via 200 OK delta log.
        primary_store
            .apply(RouteMutation::Upsert {
                generation: Generation(4),
                route: RouteDefinition {
                    name: "billing_v2".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        let delta_outcome = sync_replica_once(
            &client,
            &repl_cfg,
            &restarted.store,
            &restarted.hot_router,
            &restarted.runtime.replication_lag_generations,
        )
        .await
        .unwrap();
        assert_eq!(
            delta_outcome,
            ReplicationSyncOutcome::AppliedDelta {
                applied_count: 1,
                active_generation: Generation(4),
            }
        );
        assert_eq!(
            restarted
                .hot_router
                .current()
                .unwrap()
                .route("check my invoice")
                .unwrap()
                .route,
            "billing_v2"
        );

        // Primary with snapshot compaction but unchanged watermark still replays missing records.
        primary_store.compact_snapshot().unwrap();
        let (fresh_dir, fresh_state) = temp_state_path("fresh_replica");
        let fresh_store = Arc::new(
            RouteStore::load_or_new(
                Arc::new(KeywordEmbedder),
                RouterConfig::default(),
                fresh_state,
            )
            .unwrap(),
        );
        // Force a store with watermark 0 and compacted snapshot (gen 1..2 with no GC).
        let (c_dir, c_state) = temp_state_path("compacted_no_gc");
        let compacted_primary_store = Arc::new(
            RouteStore::load_or_new(Arc::new(KeywordEmbedder), RouterConfig::default(), c_state)
                .unwrap(),
        );
        compacted_primary_store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "alpha".to_string(),
                    utterances: vec!["check my invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        compacted_primary_store.compact_snapshot().unwrap();
        let compacted_entries = compacted_primary_store.replay_since(Generation(0)).unwrap();
        assert_eq!(compacted_entries.len(), 1);
        assert_eq!(compacted_entries[0].name(), "alpha");

        // Node without RouteStore returns 501 for /v1/routes/log and /v1/routes/replicate.
        let stateless = spawn_replica(None, None, dummy_emb).await;
        assert_eq!(
            client
                .get(format!("{}/v1/routes/log?since_gen=0", stateless.base_url))
                .send()
                .await
                .unwrap()
                .status(),
            reqwest::StatusCode::NOT_IMPLEMENTED
        );
        assert_eq!(
            client
                .post(format!("{}/v1/routes/replicate", stateless.base_url))
                .header(::http::header::CONTENT_TYPE, "application/json")
                .body(r#"{"mutations":[]}"#)
                .send()
                .await
                .unwrap()
                .status(),
            reqwest::StatusCode::NOT_IMPLEMENTED
        );

        // WAL-less store replay_since returns active & tombstone records > since_gen.
        let mem_store = RouteStore::new(Arc::new(KeywordEmbedder), RouterConfig::default(), None);
        mem_store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "m1".to_string(),
                    utterances: vec!["invoice".to_string()],
                    threshold: 0.8,
                },
            })
            .unwrap();
        mem_store
            .apply(RouteMutation::Delete {
                generation: Generation(2),
                name: "m1".to_string(),
            })
            .unwrap();
        let mem_entries = mem_store.replay_since(Generation(0)).unwrap();
        assert_eq!(mem_entries.len(), 1);
        assert!(matches!(
            mem_entries[0],
            RouteMutation::Delete {
                generation: Generation(2),
                ..
            }
        ));
        assert!(mem_store.replay_since(Generation(2)).unwrap().is_empty());

        // Snapshot replace must ignore older snapshots that do not advance watermark.
        let stale_snap = embedroute_router::RouteStateSnapshot {
            generation: Generation(2),
            tombstone_gc_watermark: Generation(1),
            records: std::collections::BTreeMap::new(),
        };
        restarted.store.replace_from_snapshot(stale_snap).unwrap();
        assert_eq!(restarted.store.active_generation().unwrap(), Generation(4));
        assert_eq!(fresh_store.active_generation().unwrap(), Generation(0));

        let _ = std::fs::remove_dir_all(&p_dir);
        let _ = std::fs::remove_dir_all(&r_dir);
        let _ = std::fs::remove_dir_all(&fresh_dir);
        let _ = std::fs::remove_dir_all(&c_dir);
    }
}

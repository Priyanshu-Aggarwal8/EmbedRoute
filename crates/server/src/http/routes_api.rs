use super::*;

pub(super) async fn reload_routes(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Json<ReloadRoutesResponse>, (StatusCode, Json<ErrorBody>)> {
    let accepted_at = std::time::Instant::now();
    let manifest: RoutesManifest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        let Some(path) = state.routes_path.clone() else {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: "no request body or configured routes_path to reload from".to_string(),
                }),
            ));
        };
        let bytes = std::fs::read(&path).map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?;
        serde_json::from_slice(&bytes).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
    } else {
        serde_json::from_slice(&body).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?
    };

    let req_generation = manifest.generation;
    let embedder = state.embedder.clone();
    let router_handle = state.router.clone();
    let (utterances, gpu_scorer, applied, active_generation, embed_ms) =
        tokio::task::spawn_blocking(move || {
            if let Some(req_gen) = req_generation
                && req_gen <= router_handle.current_generation()?
            {
                return Ok::<_, crate::ServerError>((
                    0,
                    false,
                    false,
                    router_handle.current_generation()?,
                    0.0,
                ));
            }
            let embed_start = std::time::Instant::now();
            let (next, uses_gpu) = build_router_from_manifest(&embedder, manifest)?;
            let embed_ms = embed_start.elapsed().as_secs_f64() * 1000.0;
            let num_utt = next.num_utterances();
            let (applied, active_gen) = match req_generation {
                Some(req_gen) => router_handle.swap_if_newer(req_gen, next)?,
                None => {
                    let g = router_handle.swap(next)?;
                    (true, g)
                }
            };
            Ok::<_, crate::ServerError>((num_utt, uses_gpu, applied, active_gen, embed_ms))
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
        })?;
    let accept_to_visible_ms = accepted_at.elapsed().as_secs_f64() * 1000.0;
    let status = if applied { "reloaded" } else { "ignored_stale" };

    tracing::info!(
        endpoint = "/v1/routes/reload",
        status,
        utterances,
        gpu_scorer,
        generation = active_generation,
        embed_ms,
        accept_to_visible_ms,
        "processed semantic route reload"
    );
    state.tasks.record(
        "routes_reload",
        state.embedder.model_name(),
        state.embedder.precision_kind(),
        200,
        accept_to_visible_ms,
        format!(
            "status={status}, gen={active_generation}, utterances={utterances}, embed_ms={embed_ms:.3}"
        ),
    );

    Ok(Json(ReloadRoutesResponse {
        status,
        utterances,
        gpu_scorer,
        applied,
        generation: active_generation,
        embed_ms,
        accept_to_visible_ms,
    }))
}

pub(super) async fn mutate_route(
    State(state): State<AppState>,
    ext: Option<axum::Extension<TenantId>>,
    Json(mutation): Json<RouteMutation>,
) -> Result<Json<crate::MutationOutcome>, (StatusCode, Json<ErrorBody>)> {
    let accepted_at = std::time::Instant::now();
    let actor = ext
        .and_then(|e| e.0.0)
        .unwrap_or_else(|| Arc::from("default"));
    if let Some(lease) = &state.runtime.ha_lease {
        let ha_status = lease.current_status();
        if ha_status.role != "leader" {
            return Err((
                StatusCode::CONFLICT,
                Json(ErrorBody {
                    error: format!(
                        "node '{}' is standby (leader={:?}, epoch={}); send mutations to leader",
                        ha_status.node_id, ha_status.lease_holder, ha_status.leader_epoch
                    ),
                }),
            ));
        }
    }
    if let Some(repl) = &state.runtime.replication {
        return Err((
            StatusCode::CONFLICT,
            Json(ErrorBody {
                error: format!(
                    "this replica follows control plane '{}'; send mutations to the primary node",
                    repl.control_plane_url
                ),
            }),
        ));
    }
    let mutation_op = match &mutation {
        RouteMutation::Upsert { .. } => "upsert",
        RouteMutation::Delete { .. } => "delete",
    };
    let mutation_route = mutation.name().to_string();
    let Some(store) = state.route_store.clone() else {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorBody {
                error: "incremental route mutations require a configured RouteStore".to_string(),
            }),
        ));
    };
    let router_handle = state.router.clone();
    let mut outcome = tokio::task::spawn_blocking(move || match store.apply(mutation) {
        Ok(outcome) => {
            if outcome.applied {
                let (swapped, active_gen) =
                    crate::sync_hot_router_from_store(&store, &router_handle)?;
                let mut adjusted = outcome;
                adjusted.applied = swapped;
                adjusted.active_generation = active_gen;
                Ok::<_, crate::ServerError>(adjusted)
            } else {
                Ok::<_, crate::ServerError>(outcome)
            }
        }
        Err(err) => {
            if let Err(sync_err) = crate::sync_hot_router_from_store(&store, &router_handle) {
                tracing::warn!(
                    error = %sync_err,
                    "failed to sync hot router after route mutation error"
                );
            }
            Err(err.into())
        }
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
    })?;
    outcome.accept_to_visible_ms = accepted_at.elapsed().as_secs_f64() * 1000.0;

    tracing::info!(
        endpoint = "/v1/routes/mutate",
        audit = true,
        actor = %actor,
        op = mutation_op,
        route = %mutation_route,
        applied = outcome.applied,
        accepted_generation = outcome.accepted_generation.0,
        active_generation = outcome.active_generation.0,
        embed_ms = outcome.embed_ms,
        accept_to_visible_ms = outcome.accept_to_visible_ms,
        "processed incremental route mutation"
    );
    state.tasks.record(
        "routes_mutate",
        state.embedder.model_name(),
        state.embedder.precision_kind(),
        200,
        outcome.accept_to_visible_ms,
        format!(
            "applied={}, accepted_gen={}, active_gen={}, embed_ms={:.3}",
            outcome.applied,
            outcome.accepted_generation.0,
            outcome.active_generation.0,
            outcome.embed_ms
        ),
    );

    Ok(Json(outcome))
}

fn route_state_from_store(
    store: Option<&RouteStore>,
) -> Result<Json<RouteStateSummary>, (StatusCode, Json<ErrorBody>)> {
    let Some(store) = store else {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorBody {
                error: "route state inspection requires a configured RouteStore".to_string(),
            }),
        ));
    };
    let summary = store.snapshot_summary().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    Ok(Json(summary))
}

pub(super) async fn route_state(
    State(state): State<AppState>,
) -> Result<Json<RouteStateSummary>, (StatusCode, Json<ErrorBody>)> {
    route_state_from_store(state.route_store.as_deref())
}

#[derive(Debug, Deserialize)]
pub struct RouteLogQuery {
    #[serde(default)]
    pub since_gen: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteLogResponse {
    pub active_generation: crate::Generation,
    pub tombstone_gc_watermark: crate::Generation,
    pub entries: Vec<RouteMutation>,
    pub snapshot: Option<RouteStateSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicateRoutesRequest {
    pub mutations: Vec<RouteMutation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicateRoutesResponse {
    pub outcomes: Vec<crate::MutationOutcome>,
    pub active_generation: crate::Generation,
}

pub(super) async fn route_log(
    State(state): State<AppState>,
    Query(query): Query<RouteLogQuery>,
) -> Response {
    let Some(store) = state.route_store.clone() else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorBody {
                error: "route replication log requires a configured RouteStore".to_string(),
            }),
        )
            .into_response();
    };
    let since = crate::Generation(query.since_gen);
    let result = tokio::task::spawn_blocking(move || {
        let watermark = store.tombstone_gc_watermark()?;
        if since < watermark {
            let snapshot = store.snapshot()?;
            return Ok::<_, crate::ServerError>((
                StatusCode::GONE,
                RouteLogResponse {
                    active_generation: snapshot.generation,
                    tombstone_gc_watermark: snapshot.tombstone_gc_watermark,
                    entries: Vec::new(),
                    snapshot: Some(snapshot),
                },
            ));
        }
        let entries = store.replay_since(since)?;
        let wm_after = store.tombstone_gc_watermark()?;
        if since < wm_after {
            let snapshot = store.snapshot()?;
            return Ok((
                StatusCode::GONE,
                RouteLogResponse {
                    active_generation: snapshot.generation,
                    tombstone_gc_watermark: snapshot.tombstone_gc_watermark,
                    entries: Vec::new(),
                    snapshot: Some(snapshot),
                },
            ));
        }
        let active_generation = store.active_generation()?;
        Ok((
            StatusCode::OK,
            RouteLogResponse {
                active_generation,
                tombstone_gc_watermark: wm_after,
                entries,
                snapshot: None,
            },
        ))
    })
    .await;

    match result {
        Ok(Ok((status, payload))) => (status, Json(payload)).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: err.to_string(),
            }),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: err.to_string(),
            }),
        )
            .into_response(),
    }
}

pub(super) async fn replicate_routes(
    State(state): State<AppState>,
    Json(req): Json<ReplicateRoutesRequest>,
) -> Result<Json<ReplicateRoutesResponse>, (StatusCode, Json<ErrorBody>)> {
    let accepted_at = std::time::Instant::now();
    let Some(store) = state.route_store.clone() else {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorBody {
                error: "route replication requires a configured RouteStore".to_string(),
            }),
        ));
    };
    let router_handle = state.router.clone();
    let (outcomes, active_generation) = tokio::task::spawn_blocking(move || {
        let outcomes = match store.apply_batch(req.mutations) {
            Ok(outcomes) => outcomes,
            Err(err) => {
                if let Err(sync_err) = crate::sync_hot_router_from_store(&store, &router_handle) {
                    tracing::warn!(
                        error = %sync_err,
                        "failed to sync hot router after replicated batch error"
                    );
                }
                return Err(err.into());
            }
        };
        let any_applied = outcomes.iter().any(|o| o.applied);
        let active_gen = if any_applied {
            crate::sync_hot_router_from_store(&store, &router_handle)?.1
        } else {
            store.active_generation()?
        };
        Ok::<_, crate::ServerError>((outcomes, active_gen))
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
    })?;

    let applied_count = outcomes.iter().filter(|o| o.applied).count();
    let latency_ms = accepted_at.elapsed().as_secs_f64() * 1000.0;
    tracing::info!(
        endpoint = "/v1/routes/replicate",
        received = outcomes.len(),
        applied = applied_count,
        active_generation = active_generation.0,
        latency_ms,
        "processed replicated route batch"
    );
    state.tasks.record(
        "routes_replicate",
        state.embedder.model_name(),
        state.embedder.precision_kind(),
        200,
        latency_ms,
        format!(
            "received={}, applied={}, active_gen={}",
            outcomes.len(),
            applied_count,
            active_generation.0
        ),
    );

    Ok(Json(ReplicateRoutesResponse {
        outcomes,
        active_generation,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use embedroute_router::{Generation, RouteDefinition, RouterConfig, RouterError};

    struct FixedDimEmbedder;

    impl TextEmbedder for FixedDimEmbedder {
        fn dim(&self) -> usize {
            2
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
            if text.contains("invoice") {
                Ok(vec![1.0, 0.0])
            } else {
                Ok(vec![0.0, 1.0])
            }
        }
    }

    #[test]
    fn route_state_returns_501_without_route_store() {
        let err = route_state_from_store(None).expect_err("expected 501 without RouteStore");
        assert_eq!(err.0, StatusCode::NOT_IMPLEMENTED);
        assert!(err.1.0.error.contains("RouteStore"));
    }

    #[test]
    fn route_state_reports_counts_tombstones_and_ignores_stale_mutations() {
        let store = RouteStore::new(Arc::new(FixedDimEmbedder), RouterConfig::default(), None);

        let applied_upsert = store
            .apply(RouteMutation::Upsert {
                generation: Generation(2),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["invoice".to_string(), "receipt".to_string()],
                    threshold: 0.75,
                },
            })
            .expect("upsert succeeds");
        assert!(applied_upsert.applied);

        let ignored_stale = store
            .apply(RouteMutation::Upsert {
                generation: Generation(1),
                route: RouteDefinition {
                    name: "billing".to_string(),
                    utterances: vec!["old".to_string()],
                    threshold: 0.5,
                },
            })
            .expect("stale upsert returns outcome");
        assert!(!ignored_stale.applied);
        assert_eq!(ignored_stale.active_generation, Generation(2));

        let applied_second = store
            .apply(RouteMutation::Upsert {
                generation: Generation(3),
                route: RouteDefinition {
                    name: "ops".to_string(),
                    utterances: vec!["deploy".to_string()],
                    threshold: 0.8,
                },
            })
            .expect("second upsert succeeds");
        assert!(applied_second.applied);

        let applied_delete = store
            .apply(RouteMutation::Delete {
                generation: Generation(4),
                name: "billing".to_string(),
            })
            .expect("delete succeeds");
        assert!(applied_delete.applied);

        let Json(summary) =
            route_state_from_store(Some(&store)).expect("route_state returns summary");
        assert_eq!(summary.active_generation, Generation(4));
        assert_eq!(summary.active_count, 1);
        assert_eq!(summary.tombstone_count, 1);
        assert_eq!(summary.routes.len(), 2);
        assert_eq!(summary.routes[0].name, "billing");
        assert_eq!(summary.routes[0].kind, "tombstone");
        assert_eq!(summary.routes[0].generation, Generation(4));
        assert_eq!(summary.routes[0].utterance_count, None);
        assert_eq!(summary.routes[1].name, "ops");
        assert_eq!(summary.routes[1].kind, "active");
        assert_eq!(summary.routes[1].generation, Generation(3));
        assert_eq!(summary.routes[1].utterance_count, Some(1));
    }
}

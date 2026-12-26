use super::*;

pub(super) async fn embeddings(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingsRequest>,
) -> Result<Json<EmbeddingsResponse>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    let inputs = req.input.into_vec();
    if inputs.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "input must contain at least one string".to_string(),
            }),
        ));
    }

    let as_base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!(
                        "unsupported encoding_format '{other}', expected 'float' or 'base64'"
                    ),
                }),
            ));
        }
    };
    let embedder = state
        .registry
        .resolve(req.model.as_deref())
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorBody {
                    error: format!("unknown model '{}'", req.model.as_deref().unwrap_or("")),
                }),
            )
        })?;
    let dimensions = req.dimensions;
    let model_dim = embedder.dim();
    if let Some(d) = dimensions
        && (d == 0 || d > model_dim)
    {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: format!("dimensions {d} must be between 1 and model dimension {model_dim}"),
            }),
        ));
    }

    let model = req
        .model
        .unwrap_or_else(|| embedder.model_name().to_string());

    let (data, total_tokens) = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            let tokens: usize = inputs.iter().map(|t| embedder.count_tokens(t)).sum();
            let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
            let raw_vectors = embedder.embed_batch(&refs).map_err(|err| {
                let msg = err.to_string();
                let status = if msg.contains("queue is full") {
                    StatusCode::TOO_MANY_REQUESTS
                } else if msg.contains("unhealthy") || msg.contains("panicked") {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                (status, Json(ErrorBody { error: msg }))
            })?;
            let vectors = apply_matryoshka(raw_vectors, dimensions, model_dim)
                .map_err(|error| (StatusCode::BAD_REQUEST, Json(ErrorBody { error })))?;
            let items = vectors
                .into_iter()
                .enumerate()
                .map(|(index, vec_vals)| {
                    let embedding = if as_base64 {
                        EmbeddingValue::Base64(encode_f32_base64(&vec_vals))
                    } else {
                        EmbeddingValue::Float(vec_vals)
                    };
                    EmbeddingItem {
                        object: "embedding".to_string(),
                        index,
                        embedding,
                    }
                })
                .collect::<Vec<_>>();
            Ok::<_, (StatusCode, Json<ErrorBody>)>((items, tokens))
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
    })
    .await?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let resolved_prec = state
        .registry
        .resolve(Some(&model))
        .map_or("unknown", |e| e.precision_kind());
    tracing::info!(
        endpoint = "/v1/embeddings",
        count = data.len(),
        total_tokens,
        latency_ms,
        "served embeddings"
    );
    state.tasks.record(
        "embeddings",
        &model,
        resolved_prec,
        200,
        latency_ms,
        format!(
            "items={}, tokens={}, format={}",
            data.len(),
            total_tokens,
            if as_base64 { "base64" } else { "float" }
        ),
    );

    Ok(Json(EmbeddingsResponse {
        object: "list".to_string(),
        model,
        data,
        usage: UsageStats {
            prompt_tokens: total_tokens,
            total_tokens,
        },
    }))
}

pub(super) async fn rerank(
    State(state): State<AppState>,
    Json(req): Json<RerankRequest>,
) -> Result<Json<RerankResponse>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    if req.query.trim().is_empty() || req.documents.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "query and documents must be non-empty".to_string(),
            }),
        ));
    }
    let embedder = state
        .registry
        .resolve(req.model.as_deref())
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorBody {
                    error: format!("unknown model '{}'", req.model.as_deref().unwrap_or("")),
                }),
            )
        })?;
    if let Some(s) = req.strategy.as_deref()
        && !s.eq_ignore_ascii_case("auto")
        && !s.eq_ignore_ascii_case("maxsim")
    {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: format!("unsupported rerank strategy '{s}', expected 'auto' or 'maxsim'"),
            }),
        ));
    }
    let model = req
        .model
        .unwrap_or_else(|| embedder.model_name().to_string());
    let return_documents = req.return_documents.unwrap_or(false);
    let top_n = req.top_n;
    let strategy = req.strategy;
    let query = req.query;
    let documents = req.documents;

    let strategy_label = strategy.as_deref().unwrap_or("auto").to_string();
    let (results, total_tokens) = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            let tokens: usize = documents
                .iter()
                .map(|d| embedder.count_pair_tokens(&query, d))
                .sum();
            let ranked = embedder
                .rerank_with_strategy(&query, &documents, top_n, strategy.as_deref())
                .map_err(|err| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: err.to_string(),
                        }),
                    )
                })?;
            let items = ranked
                .into_iter()
                .map(|(index, relevance_score)| RerankResultItem {
                    index,
                    relevance_score,
                    document: if return_documents {
                        Some(RerankDocument {
                            text: documents[index].clone(),
                        })
                    } else {
                        None
                    },
                })
                .collect::<Vec<_>>();
            Ok::<_, (StatusCode, Json<ErrorBody>)>((items, tokens))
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
    })
    .await?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let resolved_prec = state
        .registry
        .resolve(Some(&model))
        .map_or("unknown", |e| e.precision_kind());
    tracing::info!(
        endpoint = "/v1/rerank",
        results = results.len(),
        total_tokens,
        latency_ms,
        "served rerank"
    );
    state.tasks.record(
        "rerank",
        &model,
        resolved_prec,
        200,
        latency_ms,
        format!(
            "strategy={}, results={}, tokens={}",
            strategy_label,
            results.len(),
            total_tokens
        ),
    );

    Ok(Json(RerankResponse {
        model,
        results,
        usage: UsageStats {
            prompt_tokens: total_tokens,
            total_tokens,
        },
    }))
}

#[derive(Deserialize)]
pub(super) struct TeiEmbedRequest {
    inputs: EmbeddingInput,
    #[serde(default)]
    #[allow(dead_code)]
    normalize: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    truncate: Option<bool>,
}

/// TEI-compatible `POST /embed` alias returning bare `float[][]` vectors.
pub(super) async fn tei_embed(
    State(state): State<AppState>,
    Json(req): Json<TeiEmbedRequest>,
) -> Result<Json<Vec<Vec<f32>>>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    let inputs = req.inputs.into_vec();
    if inputs.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "inputs must contain at least one string".to_string(),
            }),
        ));
    }
    let embedder = state.registry.default_embedder();
    let model_name = embedder.model_name().to_string();
    let prec = embedder.precision_kind();
    let vectors = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
            embedder.embed_batch(&refs).map_err(|err| {
                let msg = err.to_string();
                let status = if msg.contains("queue is full") {
                    StatusCode::TOO_MANY_REQUESTS
                } else if msg.contains("unhealthy") || msg.contains("panicked") {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                (status, Json(ErrorBody { error: msg }))
            })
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
    })
    .await?;

    state.tasks.record(
        "tei_embed",
        &model_name,
        prec,
        200,
        start.elapsed().as_secs_f64() * 1000.0,
        format!("items={}", vectors.len()),
    );
    Ok(Json(vectors))
}

#[derive(Deserialize)]
pub(super) struct TeiRerankRequest {
    query: String,
    texts: Vec<String>,
    #[serde(default)]
    #[allow(dead_code)]
    truncate: Option<bool>,
}

#[derive(Serialize)]
pub(super) struct TeiRerankItem {
    index: usize,
    score: f32,
}

/// TEI-compatible `POST /rerank` alias returning `[{ index, score }]`.
pub(super) async fn tei_rerank(
    State(state): State<AppState>,
    Json(req): Json<TeiRerankRequest>,
) -> Result<Json<Vec<TeiRerankItem>>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    if req.query.trim().is_empty() || req.texts.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "query and texts must be non-empty".to_string(),
            }),
        ));
    }
    let embedder = state.registry.default_embedder();
    let model_name = embedder.model_name().to_string();
    let prec = embedder.precision_kind();
    let query = req.query;
    let texts = req.texts;
    let items = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            let ranked = embedder
                .rerank_with_strategy(&query, &texts, None, None)
                .map_err(|err| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: err.to_string(),
                        }),
                    )
                })?;
            Ok::<_, (StatusCode, Json<ErrorBody>)>(
                ranked
                    .into_iter()
                    .map(|(index, score)| TeiRerankItem { index, score })
                    .collect::<Vec<_>>(),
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
    })
    .await?;

    state.tasks.record(
        "tei_rerank",
        &model_name,
        prec,
        200,
        start.elapsed().as_secs_f64() * 1000.0,
        format!("results={}", items.len()),
    );
    Ok(Json(items))
}

#[derive(Deserialize)]
pub(super) struct DecisionRequest {
    input: String,
}

#[derive(Serialize)]
pub(super) struct DecisionResponse {
    name: Option<String>,
    matched: bool,
    score: f32,
    cache_hit: bool,
    latency_ms: f64,
}

/// Aurelio `semantic-router`-compatible `POST /v1/decisions` adapter over `/v1/route`.
pub(super) async fn decisions(
    State(state): State<AppState>,
    ext: Option<axum::Extension<TenantId>>,
    Json(req): Json<DecisionRequest>,
) -> Result<Json<DecisionResponse>, (StatusCode, Json<ErrorBody>)> {
    let tenant_id = ext.and_then(|e| e.0.0);
    let router = state.router.current().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    let input = req.input;
    let decision = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            router.route_with_tenant_top_k(tenant_id.as_deref(), &input, 0)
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
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })
    })
    .await?;
    Ok(Json(DecisionResponse {
        name: decision.matched.then_some(decision.route),
        matched: decision.matched,
        score: decision.score,
        cache_hit: decision.cache_hit,
        latency_ms: decision.latency_ms,
    }))
}

pub(super) async fn route(
    State(state): State<AppState>,
    ext: Option<axum::Extension<TenantId>>,
    Json(req): Json<RouteRequest>,
) -> Result<Json<RouteResponse>, (StatusCode, Json<ErrorBody>)> {
    let tenant_id = ext.and_then(|e| e.0.0);
    let router = state.router.current().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    let top_k = req.top_k;
    match req.input {
        EmbeddingInput::Single(input) => {
            let tenant_clone = tenant_id.clone();
            let decision = run_guarded(&state, async move {
                tokio::task::spawn_blocking(move || {
                    router.route_with_tenant_top_k(
                        tenant_clone.as_deref(),
                        &input,
                        top_k.unwrap_or(0),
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
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: e.to_string(),
                        }),
                    )
                })
            })
            .await?;

            tracing::info!(
                endpoint = "/v1/route",
                route = %decision.route,
                matched = decision.matched,
                score = decision.score,
                cache_hit = decision.cache_hit,
                latency_ms = decision.latency_ms,
                "routed query"
            );
            state.tasks.record(
                "route",
                state.embedder.model_name(),
                state.embedder.precision_kind(),
                200,
                decision.latency_ms,
                format!(
                    "route={}, score={:.3}, cache_hit={}",
                    decision.route, decision.score, decision.cache_hit
                ),
            );

            Ok(Json(RouteResponse::Single(decision)))
        }
        EmbeddingInput::Batch(inputs) => {
            if inputs.is_empty() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(ErrorBody {
                        error: "input must contain at least one string".to_string(),
                    }),
                ));
            }
            let tenant_clone = tenant_id.clone();
            let decisions = run_guarded(&state, async move {
                tokio::task::spawn_blocking(move || {
                    let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
                    router.route_batch_with_tenant_top_k(
                        tenant_clone.as_deref(),
                        &refs,
                        top_k.unwrap_or(0),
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
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: e.to_string(),
                        }),
                    )
                })
            })
            .await?;

            tracing::info!(
                endpoint = "/v1/route",
                count = decisions.len(),
                "routed batch"
            );
            state.tasks.record(
                "route_batch",
                state.embedder.model_name(),
                state.embedder.precision_kind(),
                200,
                0.0,
                format!("count={}", decisions.len()),
            );

            Ok(Json(RouteResponse::Batch {
                object: "list".to_string(),
                data: decisions,
            }))
        }
    }
}

async fn proxy_chat_via_gateway(
    state: &AppState,
    gw: Arc<crate::gateway::UpstreamGateway>,
    tenant: Option<Arc<str>>,
    req: &ChatCompletionsRequest,
) -> Result<Option<Response>, (StatusCode, Json<ErrorBody>)> {
    use std::sync::atomic::Ordering;

    let raw_query = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or_else(|| req.messages.last().map_or("", |m| m.content.as_str()));
    let (clean_query, _) = if state.runtime.redact_pii {
        crate::redact::redact_sensitive_text(raw_query)
    } else {
        (raw_query.to_string(), 0)
    };

    let router = state.router.current().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
    })?;
    let decision = router
        .route_with_tenant_top_k(tenant.as_deref(), &clean_query, 1)
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: e.to_string(),
                }),
            )
        })?;
    let chain = gw.resolve_chain(&decision.route);
    if chain.is_empty() {
        return Ok(None);
    }

    state
        .runtime
        .metrics
        .gateway_requests_total
        .fetch_add(1, Ordering::Relaxed);

    let want_stream = req.stream.unwrap_or(false);
    let query_key = format!(
        "{}\0{}",
        req.model.as_deref().unwrap_or(""),
        clean_query.trim().to_ascii_lowercase()
    );
    let query_vec = if !want_stream {
        if let Some((cached, est_tokens)) = gw.lookup_exact(tenant.as_deref(), &query_key) {
            state
                .runtime
                .metrics
                .gateway_cache_hits_total
                .fetch_add(1, Ordering::Relaxed);
            state
                .runtime
                .metrics
                .gateway_saved_tokens_est_total
                .fetch_add(est_tokens, Ordering::Relaxed);
            let mut res = (
                StatusCode::OK,
                [(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                )],
                cached,
            )
                .into_response();
            res.headers_mut().insert(
                HeaderName::from_static("x-embedroute-cache"),
                HeaderValue::from_static("exact_hit"),
            );
            if let Ok(v) = HeaderValue::from_str(&decision.route) {
                res.headers_mut()
                    .insert(HeaderName::from_static("x-embedroute-route"), v);
            }
            return Ok(Some(res));
        }
        router.embedder().embed(&clean_query).ok()
    } else {
        None
    };

    if !want_stream
        && let Some(ref vec) = query_vec
        && let Some((cached, est_tokens)) = gw.lookup_semantic(tenant.as_deref(), vec)
    {
        state
            .runtime
            .metrics
            .gateway_cache_hits_total
            .fetch_add(1, Ordering::Relaxed);
        state
            .runtime
            .metrics
            .gateway_saved_tokens_est_total
            .fetch_add(est_tokens, Ordering::Relaxed);
        let mut res = (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )],
            cached,
        )
            .into_response();
        res.headers_mut().insert(
            HeaderName::from_static("x-embedroute-cache"),
            HeaderValue::from_static("semantic_hit"),
        );
        if let Ok(v) = HeaderValue::from_str(&decision.route) {
            res.headers_mut()
                .insert(HeaderName::from_static("x-embedroute-route"), v);
        }
        return Ok(Some(res));
    }

    let mut last_err = "no healthy upstream available".to_string();
    for (upstream_name, spec) in chain {
        if !gw.allow_upstream(&upstream_name) {
            last_err = format!("upstream '{upstream_name}' circuit open");
            continue;
        }
        let target_url = format!(
            "{}/v1/chat/completions",
            spec.base_url.trim_end_matches('/')
        );
        let mut upstream_body = serde_json::json!({
            "model": spec.model.as_deref().or(req.model.as_deref()).unwrap_or("default"),
            "messages": req.messages.iter().map(|m| serde_json::json!({
                "role": m.role,
                "content": m.content,
            })).collect::<Vec<_>>(),
            "stream": want_stream,
        });
        if let Some(mt) = req.max_tokens {
            upstream_body["max_tokens"] = serde_json::json!(mt);
        }
        if let Some(t) = req.temperature {
            upstream_body["temperature"] = serde_json::json!(t);
        }
        let body_bytes = serde_json::to_vec(&upstream_body).unwrap_or_default();
        let mut builder = gw
            .client()
            .post(&target_url)
            .timeout(std::time::Duration::from_millis(spec.timeout_ms.max(100)))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body_bytes);
        if let Some(env_name) = &spec.api_key_env
            && let Ok(key) = std::env::var(env_name)
        {
            builder = builder.bearer_auth(key);
        }
        match builder.send().await {
            Ok(resp) if resp.status().is_success() => {
                gw.record_success(&upstream_name);
                if want_stream {
                    let bytes = resp.bytes().await.map_err(|e| {
                        (
                            StatusCode::BAD_GATEWAY,
                            Json(ErrorBody {
                                error: e.to_string(),
                            }),
                        )
                    })?;
                    let mut out = (
                        StatusCode::OK,
                        [(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static("text/event-stream"),
                        )],
                        bytes,
                    )
                        .into_response();
                    out.headers_mut().insert(
                        HeaderName::from_static("x-embedroute-cache"),
                        HeaderValue::from_static("miss"),
                    );
                    if let Ok(v) = HeaderValue::from_str(&upstream_name) {
                        out.headers_mut()
                            .insert(HeaderName::from_static("x-embedroute-upstream"), v);
                    }
                    if let Ok(v) = HeaderValue::from_str(&decision.route) {
                        out.headers_mut()
                            .insert(HeaderName::from_static("x-embedroute-route"), v);
                    }
                    return Ok(Some(out));
                }
                let text = resp.text().await.map_err(|e| {
                    (
                        StatusCode::BAD_GATEWAY,
                        Json(ErrorBody {
                            error: e.to_string(),
                        }),
                    )
                })?;
                if let Some(vec) = query_vec {
                    let est_tokens = crate::gateway::estimate_tokens(&clean_query)
                        + crate::gateway::estimate_tokens(&text);
                    gw.store_response(
                        tenant.as_deref().map(str::to_string),
                        query_key,
                        vec,
                        text.clone(),
                        est_tokens,
                    );
                }
                let mut out = (
                    StatusCode::OK,
                    [(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("application/json"),
                    )],
                    text,
                )
                    .into_response();
                out.headers_mut().insert(
                    HeaderName::from_static("x-embedroute-cache"),
                    HeaderValue::from_static("miss"),
                );
                if let Ok(v) = HeaderValue::from_str(&upstream_name) {
                    out.headers_mut()
                        .insert(HeaderName::from_static("x-embedroute-upstream"), v);
                }
                if let Ok(v) = HeaderValue::from_str(&decision.route) {
                    out.headers_mut()
                        .insert(HeaderName::from_static("x-embedroute-route"), v);
                }
                return Ok(Some(out));
            }
            Ok(resp) => {
                gw.record_failure(&upstream_name);
                state
                    .runtime
                    .metrics
                    .gateway_upstream_errors_total
                    .fetch_add(1, Ordering::Relaxed);
                last_err = format!("upstream '{upstream_name}' returned {}", resp.status());
            }
            Err(err) => {
                gw.record_failure(&upstream_name);
                state
                    .runtime
                    .metrics
                    .gateway_upstream_errors_total
                    .fetch_add(1, Ordering::Relaxed);
                last_err = format!("upstream '{upstream_name}' failed: {err}");
            }
        }
    }

    Err((StatusCode::BAD_GATEWAY, Json(ErrorBody { error: last_err })))
}

pub(super) async fn chat_completions(
    State(state): State<AppState>,
    ext: Option<axum::Extension<TenantId>>,
    Json(req): Json<ChatCompletionsRequest>,
) -> Result<Response, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    if req.messages.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "messages must contain at least one message".to_string(),
            }),
        ));
    }
    if let Some(gw) = state.runtime.gateway.clone() {
        let tenant = ext.and_then(|e| e.0.0);
        if let Some(proxied) = proxy_chat_via_gateway(&state, gw, tenant, &req).await? {
            return Ok(proxied);
        }
    }
    let embedder = state
        .registry
        .resolve(req.model.as_deref())
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorBody {
                    error: format!(
                        "model '{}' is not registered",
                        req.model.as_deref().unwrap_or_default()
                    ),
                }),
            )
        })?;
    if !embedder.supports_chat() {
        let msg = format!(
            "model '{}' is an encoder and does not support /v1/chat/completions",
            embedder.model_name()
        );
        state.tasks.record(
            "chat_completions",
            embedder.model_name(),
            embedder.precision_kind(),
            400,
            start.elapsed().as_secs_f64() * 1000.0,
            msg.clone(),
        );
        return Err((StatusCode::BAD_REQUEST, Json(ErrorBody { error: msg })));
    }

    let force_json = match req.response_format.as_ref().map(|r| r.kind.as_str()) {
        None | Some("text") => false,
        Some("json_object" | "json_schema") => true,
        Some(other) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!("unsupported response_format.type '{other}'"),
                }),
            ));
        }
    };

    let model = req
        .model
        .unwrap_or_else(|| embedder.model_name().to_string());
    let prompt = req
        .messages
        .iter()
        .map(|m| format!("{}: {}", m.role, m.content))
        .collect::<Vec<_>>()
        .join("\n");
    let sampling = SamplingParams {
        max_tokens: req.max_tokens.unwrap_or(64).clamp(1, 512),
        temperature: req.temperature.unwrap_or(0.0),
        top_k: req.top_k.unwrap_or(0),
        top_p: req.top_p.unwrap_or(1.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed.unwrap_or(42),
    };
    let stops = req.stop.map(StopSequences::into_vec).unwrap_or_default();
    let chat_id = format!("chatcmpl-{}", NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed));

    if req.stream.unwrap_or(false) {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let model_stream = model.clone();
        let id_stream = chat_id.clone();
        let max_stop_bytes = stops.iter().map(String::len).max().unwrap_or(0);
        tokio::task::spawn_blocking(move || {
            let send_sse_delta = |tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
                                  delta: &str|
             -> bool {
                let chunk = serde_json::json!({
                    "id": id_stream,
                    "object": "chat.completion.chunk",
                    "model": model_stream,
                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": serde_json::Value::Null}],
                });
                tx.blocking_send(Ok(Bytes::from(format!("data: {chunk}\n\n"))))
                    .is_ok()
            };
            let mut acc = String::new();
            let mut emitted_bytes = 0_usize;
            let mut hit_stop = false;
            let res = embedder.generate_chat_streaming_with_format(
                &prompt,
                sampling,
                None,
                force_json,
                |delta| {
                    if hit_stop {
                        return false;
                    }
                    acc.push_str(delta);
                    if let Some(pos) = stops
                        .iter()
                        .filter_map(|s| {
                            acc[emitted_bytes..]
                                .find(s.as_str())
                                .map(|p| emitted_bytes + p)
                        })
                        .min()
                    {
                        let tail = &acc[emitted_bytes..pos];
                        if !tail.is_empty() {
                            let _ = send_sse_delta(&tx, tail);
                        }
                        emitted_bytes = pos;
                        hit_stop = true;
                        return false;
                    }
                    let safe_end = if max_stop_bytes == 0 {
                        acc.len()
                    } else {
                        let raw = acc.len().saturating_sub(max_stop_bytes.saturating_sub(1));
                        let mut b = raw;
                        while b > emitted_bytes && !acc.is_char_boundary(b) {
                            b -= 1;
                        }
                        b
                    };
                    if safe_end > emitted_bytes {
                        let out_slice = &acc[emitted_bytes..safe_end];
                        emitted_bytes = safe_end;
                        return send_sse_delta(&tx, out_slice);
                    }
                    true
                },
            );
            if !hit_stop && res.is_ok() && emitted_bytes < acc.len() {
                let _ = send_sse_delta(&tx, &acc[emitted_bytes..]);
            }
            match res {
                Ok(_) => {
                    let done_chunk = serde_json::json!({
                        "id": id_stream,
                        "object": "chat.completion.chunk",
                        "model": model_stream,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    });
                    let _ = tx.blocking_send(Ok(Bytes::from(format!(
                        "data: {done_chunk}\n\ndata: [DONE]\n\n"
                    ))));
                }
                Err(err) => {
                    let err_chunk = serde_json::json!({"error": err.to_string()});
                    let _ = tx.blocking_send(Ok(Bytes::from(format!(
                        "data: {err_chunk}\n\ndata: [DONE]\n\n"
                    ))));
                }
            }
        });
        let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        return Ok(resp);
    }

    let (text, prompt_tokens, completion_tokens) = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            embedder
                .generate_chat_streaming_with_format(&prompt, sampling, None, force_json, |_| true)
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: e.to_string(),
                        }),
                    )
                })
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
    })
    .await?;

    let text = if stops.is_empty() {
        text
    } else {
        trim_at_stop(&text, &stops)
    };
    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let resolved_prec = state
        .registry
        .resolve(Some(&model))
        .map_or("unknown", |e| e.precision_kind());
    tracing::info!(
        endpoint = "/v1/chat/completions",
        %model,
        prompt_tokens,
        completion_tokens,
        latency_ms,
        "served chat completion"
    );
    state.tasks.record(
        "chat_completions",
        &model,
        resolved_prec,
        200,
        latency_ms,
        format!("prompt={prompt_tokens}, completion={completion_tokens}"),
    );

    Ok(Json(ChatCompletionsResponse {
        id: chat_id,
        object: "chat.completion".to_string(),
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: text,
            },
            finish_reason: "stop".to_string(),
        }],
        usage: ChatUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    })
    .into_response())
}

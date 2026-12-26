use super::*;

#[derive(Deserialize)]
pub(super) struct ImageEmbeddingRequest {
    #[serde(default)]
    model: Option<String>,
    pixels: Vec<f32>,
    #[serde(default)]
    encoding_format: Option<String>,
}

pub(super) async fn vision_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": state.vision_registry.details(),
    }))
}

pub(super) async fn load_vision_model(
    State(state): State<AppState>,
    Json(spec): Json<VisionEntrySpec>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
    if spec.id.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "vision model id must be non-empty".to_string(),
            }),
        ));
    }
    state
        .runtime
        .validate_model_path(&spec.model_path)
        .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    if let Some(cp) = &spec.config_path {
        state
            .runtime
            .validate_model_path(cp)
            .map_err(|error| (StatusCode::FORBIDDEN, Json(ErrorBody { error })))?;
    }
    let registry = state.vision_registry.clone();
    let id = spec.id.clone();
    let (arch, prec, img_size, patch_size, dim) = tokio::task::spawn_blocking(move || {
        let emb = build_vision_embedder_from_spec(&spec)?;
        let meta = (
            emb.arch_kind(),
            emb.precision_kind(),
            emb.image_size(),
            emb.patch_size(),
            emb.output_dim(),
        );
        registry.register(spec.id, emb)?;
        Ok::<_, crate::ServerError>(meta)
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

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    state.tasks.record(
        "vision_load",
        &id,
        prec,
        200,
        latency_ms,
        format!("arch={arch}, {img_size}x{img_size}, patch={patch_size}, dim={dim}"),
    );

    Ok(Json(serde_json::json!({
        "status": "loaded",
        "id": id,
        "arch": arch,
        "precision": prec,
        "image_size": img_size,
        "patch_size": patch_size,
        "output_dim": dim,
    })))
}

pub(super) async fn image_embeddings(
    State(state): State<AppState>,
    Json(req): Json<ImageEmbeddingRequest>,
) -> Result<Json<EmbeddingsResponse>, (StatusCode, Json<ErrorBody>)> {
    let start = Instant::now();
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
        .vision_registry
        .resolve(req.model.as_deref())
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorBody {
                    error: "no vision model loaded; load one via POST /v1/vision/load".to_string(),
                }),
            )
        })?;
    let model = req
        .model
        .unwrap_or_else(|| embedder.model_name().to_string());
    let prec = embedder.precision_kind();
    let seq_tokens = embedder.seq_len();
    let pixels = req.pixels;

    let vec_vals = run_guarded(&state, async move {
        tokio::task::spawn_blocking(move || {
            embedder.embed_image(&pixels).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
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

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let dim = vec_vals.len();
    let embedding = if as_base64 {
        EmbeddingValue::Base64(encode_f32_base64(&vec_vals))
    } else {
        EmbeddingValue::Float(vec_vals)
    };
    state.tasks.record(
        "image_embeddings",
        &model,
        prec,
        200,
        latency_ms,
        format!("patches={seq_tokens}, dim={dim}"),
    );

    Ok(Json(EmbeddingsResponse {
        object: "list".to_string(),
        model,
        data: vec![EmbeddingItem {
            object: "embedding".to_string(),
            index: 0,
            embedding,
        }],
        usage: UsageStats {
            prompt_tokens: seq_tokens,
            total_tokens: seq_tokens,
        },
    }))
}

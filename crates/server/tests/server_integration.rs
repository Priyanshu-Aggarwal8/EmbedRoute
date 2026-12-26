use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use embedroute_core::{
    BertConfig, BertWeights, ModernBertConfig, ModernBertWeights, NomicConfig, NomicWeights,
    PoolingStrategy, RerankHead, Tokenizer, VitConfig, VitWeights, WordPieceTokenizer,
    max_abs_diff,
};
use embedroute_gpu::WeightPrecision;
use embedroute_router::{
    RouteDecision, RouteDefinition, RouterConfig, SemanticRouter, TextEmbedder,
};
use embedroute_server::backend::BertEmbedder;
use embedroute_server::grpc::{
    EmbedRouteGrpcService, GrpcEmbedRequest, GrpcEmbedResponse, GrpcHealthRequest,
    GrpcHealthResponse, GrpcHealthService, GrpcRouteBatchRequest, GrpcRouteBatchResponse,
    GrpcRouteRequest, JsonCodec, pb,
};
use embedroute_server::hf_hub::{DownloadManager, resolve_repo_input};
use embedroute_server::http::{
    AppState, ChatCompletionsResponse, EmbeddingsResponse, RerankResponse, build_http_router,
};
use embedroute_server::{ModelRegistry, ServerRuntime, TokenBucketLimiter, encode_f32_base64};
use http::uri::PathAndQuery;
use safetensors::tensor::{Dtype, TensorView, serialize};
use tonic::transport::{Endpoint, Server as TonicServer, server::TcpIncoming};
use tonic_prost::ProstCodec;
use tower::ServiceExt;

fn serialize_tensors(raw: Vec<(String, Vec<usize>, Vec<f32>)>) -> Vec<u8> {
    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = raw
        .into_iter()
        .map(|(n, s, v)| (n, s, v.into_iter().flat_map(|f| f.to_le_bytes()).collect()))
        .collect();
    let mut map = HashMap::new();
    for (n, s, b) in &bytes {
        map.insert(
            n.clone(),
            TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
        );
    }
    serialize(&map, None).unwrap()
}

fn synthetic_nomic_bytes(config: &NomicConfig) -> Vec<u8> {
    let mut raw: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let gen_w = |name: String, shape: Vec<usize>, seed: f32| {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i % 13) as f32) - 6.0) * 0.03 + seed)
            .collect();
        (name, shape, vals)
    };
    let h = config.hidden_size;
    let inter = config.intermediate_size;
    raw.push(gen_w(
        "embeddings.word_embeddings.weight".to_string(),
        vec![config.vocab_size, h],
        0.01,
    ));
    raw.push(gen_w(
        "embeddings.token_type_embeddings.weight".to_string(),
        vec![config.type_vocab_size, h],
        0.0,
    ));
    raw.push(("emb_ln.weight".to_string(), vec![h], vec![1.0; h]));
    raw.push(("emb_ln.bias".to_string(), vec![h], vec![0.0; h]));

    for i in 0..config.num_hidden_layers {
        let s = (i as f32) * 0.005;
        for (proj, seed) in [
            ("attn.q_proj", s),
            ("attn.k_proj", -s),
            ("attn.v_proj", s * 0.5),
            ("attn.out_proj", 0.01),
        ] {
            raw.push(gen_w(
                format!("encoder.layers.{i}.{proj}.weight"),
                vec![h, h],
                seed,
            ));
            raw.push((
                format!("encoder.layers.{i}.{proj}.bias"),
                vec![h],
                vec![0.0; h],
            ));
        }
        raw.push((
            format!("encoder.layers.{i}.norm1.weight"),
            vec![h],
            vec![1.0; h],
        ));
        raw.push((
            format!("encoder.layers.{i}.norm1.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push(gen_w(
            format!("encoder.layers.{i}.mlp.fc11.weight"),
            vec![inter, h],
            0.02,
        ));
        raw.push((
            format!("encoder.layers.{i}.mlp.fc11.bias"),
            vec![inter],
            vec![0.0; inter],
        ));
        raw.push(gen_w(
            format!("encoder.layers.{i}.mlp.fc12.weight"),
            vec![inter, h],
            0.01,
        ));
        raw.push((
            format!("encoder.layers.{i}.mlp.fc12.bias"),
            vec![inter],
            vec![0.0; inter],
        ));
        raw.push(gen_w(
            format!("encoder.layers.{i}.mlp.fc2.weight"),
            vec![h, inter],
            -0.02,
        ));
        raw.push((
            format!("encoder.layers.{i}.mlp.fc2.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push((
            format!("encoder.layers.{i}.norm2.weight"),
            vec![h],
            vec![1.0; h],
        ));
        raw.push((
            format!("encoder.layers.{i}.norm2.bias"),
            vec![h],
            vec![0.0; h],
        ));
    }
    serialize_tensors(raw)
}

fn synthetic_bert_bytes(config: &BertConfig) -> Vec<u8> {
    let mut raw: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let gen_w = |name: String, shape: Vec<usize>, seed: f32| {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i % 13) as f32) - 6.0) * 0.03 + seed)
            .collect();
        (name, shape, vals)
    };
    let h = config.hidden_size;
    let inter = config.intermediate_size;
    raw.push(gen_w(
        "embeddings.word_embeddings.weight".to_string(),
        vec![config.vocab_size, h],
        0.01,
    ));
    raw.push(gen_w(
        "embeddings.position_embeddings.weight".to_string(),
        vec![config.max_position_embeddings, h],
        -0.01,
    ));
    raw.push(gen_w(
        "embeddings.token_type_embeddings.weight".to_string(),
        vec![config.type_vocab_size, h],
        0.0,
    ));
    raw.push((
        "embeddings.LayerNorm.weight".to_string(),
        vec![h],
        vec![1.0; h],
    ));
    raw.push((
        "embeddings.LayerNorm.bias".to_string(),
        vec![h],
        vec![0.0; h],
    ));

    for i in 0..config.num_hidden_layers {
        let s = (i as f32) * 0.005;
        raw.push(gen_w(
            format!("encoder.layer.{i}.attention.self.query.weight"),
            vec![h, h],
            s,
        ));
        raw.push((
            format!("encoder.layer.{i}.attention.self.query.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push(gen_w(
            format!("encoder.layer.{i}.attention.self.key.weight"),
            vec![h, h],
            -s,
        ));
        raw.push((
            format!("encoder.layer.{i}.attention.self.key.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push(gen_w(
            format!("encoder.layer.{i}.attention.self.value.weight"),
            vec![h, h],
            s * 0.5,
        ));
        raw.push((
            format!("encoder.layer.{i}.attention.self.value.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push(gen_w(
            format!("encoder.layer.{i}.attention.output.dense.weight"),
            vec![h, h],
            0.01,
        ));
        raw.push((
            format!("encoder.layer.{i}.attention.output.dense.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push((
            format!("encoder.layer.{i}.attention.output.LayerNorm.weight"),
            vec![h],
            vec![1.0; h],
        ));
        raw.push((
            format!("encoder.layer.{i}.attention.output.LayerNorm.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push(gen_w(
            format!("encoder.layer.{i}.intermediate.dense.weight"),
            vec![inter, h],
            0.02,
        ));
        raw.push((
            format!("encoder.layer.{i}.intermediate.dense.bias"),
            vec![inter],
            vec![0.0; inter],
        ));
        raw.push(gen_w(
            format!("encoder.layer.{i}.output.dense.weight"),
            vec![h, inter],
            -0.02,
        ));
        raw.push((
            format!("encoder.layer.{i}.output.dense.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push((
            format!("encoder.layer.{i}.output.LayerNorm.weight"),
            vec![h],
            vec![1.0; h],
        ));
        raw.push((
            format!("encoder.layer.{i}.output.LayerNorm.bias"),
            vec![h],
            vec![0.0; h],
        ));
    }

    serialize_tensors(raw)
}

fn test_components() -> (Arc<SemanticRouter>, Arc<BertEmbedder>) {
    let cfg = BertConfig {
        vocab_size: 16,
        hidden_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        intermediate_size: 32,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Cls,
        position_offset: 0,
    };
    let weights = BertWeights::from_safetensors_bytes(&synthetic_bert_bytes(&cfg), cfg).unwrap();
    let vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nbilling\ninvoice\ngpu\nshader\n";
    let tokenizer = Arc::new(WordPieceTokenizer::from_vocab_str(vocab).unwrap());
    let embedder = Arc::new(
        BertEmbedder::from_weights(weights, tokenizer, 16, "synthetic-bert", false).unwrap(),
    );

    let routes = vec![
        RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["billing invoice".to_string()],
            threshold: 0.9,
        },
        RouteDefinition {
            name: "compute".to_string(),
            utterances: vec!["gpu shader".to_string()],
            threshold: 0.9,
        },
    ];
    let router =
        Arc::new(SemanticRouter::new(embedder.clone(), routes, RouterConfig::default()).unwrap());
    (router, embedder)
}

#[tokio::test]
async fn http_endpoints_serve_health_embeddings_and_routes() {
    let (router, embedder) = test_components();
    let app = build_http_router(AppState::new(router, embedder));

    let health_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_res.status(), StatusCode::OK);

    let emb_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":["billing invoice","gpu shader"]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(emb_res.status(), StatusCode::OK);
    let emb_bytes = axum::body::to_bytes(emb_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let emb_json: EmbeddingsResponse = serde_json::from_slice(&emb_bytes).unwrap();
    assert_eq!(emb_json.data.len(), 2);
    assert_eq!(emb_json.data[0].embedding.len(), 16);

    let route_req = || {
        Request::builder()
            .method("POST")
            .uri("/v1/route")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"input":"billing invoice"}"#))
            .unwrap()
    };

    let first = app.clone().oneshot(route_req()).await.unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    let first_bytes = axum::body::to_bytes(first.into_body(), usize::MAX)
        .await
        .unwrap();
    let first_decision: RouteDecision = serde_json::from_slice(&first_bytes).unwrap();
    assert!(first_decision.matched);
    assert_eq!(first_decision.route, "billing");
    assert!(!first_decision.cache_hit);

    let second = app.clone().oneshot(route_req()).await.unwrap();
    let second_bytes = axum::body::to_bytes(second.into_body(), usize::MAX)
        .await
        .unwrap();
    let second_decision: RouteDecision = serde_json::from_slice(&second_bytes).unwrap();
    assert!(second_decision.cache_hit);
    assert_eq!(second_decision.route, "billing");

    let batch_route_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":["billing invoice","gpu shader"]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(batch_route_res.status(), StatusCode::OK);
    let batch_route_bytes = axum::body::to_bytes(batch_route_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let batch_json: serde_json::Value = serde_json::from_slice(&batch_route_bytes).unwrap();
    assert_eq!(batch_json["object"], "list");
    assert_eq!(batch_json["data"].as_array().unwrap().len(), 2);

    let models_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_res.status(), StatusCode::OK);
    let models_bytes = axum::body::to_bytes(models_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let models_json: serde_json::Value = serde_json::from_slice(&models_bytes).unwrap();
    assert_eq!(models_json["data"][0]["id"], "synthetic-bert");

    let metrics_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(metrics_res.status(), StatusCode::OK);
    let metrics_text = String::from_utf8(
        axum::body::to_bytes(metrics_res.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_text.contains("embedroute_router_requests_total"));
    assert!(metrics_text.contains("embedroute_batches_total"));

    let reload_body = r#"{
        "fallback_route": "general",
        "routes": [
            {"name": "renamed_compute", "utterances": ["gpu shader"], "threshold": 0.8}
        ]
    }"#;
    let reload_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/reload")
                .header("content-type", "application/json")
                .body(Body::from(reload_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reload_res.status(), StatusCode::OK);

    let after_reload = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"gpu shader"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let after_bytes = axum::body::to_bytes(after_reload.into_body(), usize::MAX)
        .await
        .unwrap();
    let after_decision: RouteDecision = serde_json::from_slice(&after_bytes).unwrap();
    assert_eq!(after_decision.route, "renamed_compute");
}

#[tokio::test]
async fn grpc_service_handles_embed_and_route_rpcs() {
    let (router, embedder) = test_components();
    let svc = EmbedRouteGrpcService::new(router, embedder);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server_handle = tokio::spawn(async move {
        TonicServer::builder()
            .add_service(svc)
            .serve_with_incoming(TcpIncoming::from(listener))
            .await
            .unwrap();
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = tonic::client::Grpc::new(channel);
    client.ready().await.unwrap();

    let embed_resp: GrpcEmbedResponse = client
        .unary(
            tonic::Request::new(GrpcEmbedRequest {
                input: vec!["gpu shader".to_string()],
                model: None,
                dimensions: None,
            }),
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/Embed"),
            JsonCodec::<GrpcEmbedRequest, GrpcEmbedResponse>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert_eq!(embed_resp.embeddings.len(), 1);
    assert_eq!(embed_resp.embeddings[0].len(), 16);

    client.ready().await.unwrap();
    let route_resp: RouteDecision = client
        .unary(
            tonic::Request::new(GrpcRouteRequest {
                input: "gpu shader".to_string(),
                top_k: Some(2),
            }),
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/Route"),
            JsonCodec::<GrpcRouteRequest, RouteDecision>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert!(route_resp.matched);
    assert_eq!(route_resp.route, "compute");
    assert_eq!(route_resp.top_k.len(), 2);

    client.ready().await.unwrap();
    let batch_resp: GrpcRouteBatchResponse = client
        .unary(
            tonic::Request::new(GrpcRouteBatchRequest {
                input: vec!["billing invoice".to_string(), "gpu shader".to_string()],
                top_k: Some(2),
            }),
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/RouteBatch"),
            JsonCodec::<GrpcRouteBatchRequest, GrpcRouteBatchResponse>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert_eq!(batch_resp.decisions.len(), 2);
    assert_eq!(batch_resp.decisions[0].route, "billing");
    assert_eq!(batch_resp.decisions[1].route, "compute");

    client.ready().await.unwrap();
    let stream_inputs: Vec<String> = (0..10).map(|i| format!("gpu shader {i}")).collect();
    let mut stream = client
        .server_streaming(
            tonic::Request::new(GrpcEmbedRequest {
                input: stream_inputs,
                model: None,
                dimensions: Some(8),
            }),
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/EmbedStream"),
            JsonCodec::<GrpcEmbedRequest, GrpcEmbedResponse>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    let mut streamed_vectors = Vec::new();
    while let Some(chunk) = stream.message().await.unwrap() {
        streamed_vectors.extend(chunk.embeddings);
    }
    assert_eq!(streamed_vectors.len(), 10);
    assert!(streamed_vectors.iter().all(|v| v.len() == 8));

    server_handle.abort();
}

#[tokio::test]
async fn http_endpoints_support_nomic_and_f16_packed_backends() {
    let cfg = NomicConfig {
        vocab_size: 16,
        hidden_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        intermediate_size: 32,
        max_seq_len: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::Mean,
    };
    let weights = NomicWeights::from_safetensors_bytes(&synthetic_nomic_bytes(&cfg), cfg).unwrap();
    let vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nbilling\ninvoice\ngpu\nshader\n";
    let tokenizer = Arc::new(WordPieceTokenizer::from_vocab_str(vocab).unwrap());
    let embedder = Arc::new(
        BertEmbedder::from_nomic_weights(
            weights,
            tokenizer,
            16,
            "synthetic-nomic",
            WeightPrecision::F16Packed,
            false,
        )
        .unwrap()
        .with_continuous_batching(16, 4096, 1),
    );
    let routes = vec![
        RouteDefinition {
            name: "billing".to_string(),
            utterances: vec!["billing invoice".to_string()],
            threshold: 0.9,
        },
        RouteDefinition {
            name: "compute".to_string(),
            utterances: vec!["gpu shader".to_string()],
            threshold: 0.9,
        },
    ];
    let mut router =
        SemanticRouter::new(embedder.clone(), routes, RouterConfig::default()).unwrap();
    if let Some(scorer) =
        embedder.create_cosine_scorer(router.utterance_matrix(), router.num_utterances())
    {
        router = router.with_matrix_scorer(scorer);
    }
    let router = Arc::new(router);
    let app = build_http_router(AppState::new(router, embedder));

    let health_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_res.status(), StatusCode::OK);
    let health_bytes = axum::body::to_bytes(health_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let health: serde_json::Value = serde_json::from_slice(&health_bytes).unwrap();
    assert_eq!(health["arch"], "nomic_bert");
    assert_eq!(health["precision"], "f16_packed");

    let emb_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":["billing invoice","gpu"]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(emb_res.status(), StatusCode::OK);
    let emb_bytes = axum::body::to_bytes(emb_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let emb_json: EmbeddingsResponse = serde_json::from_slice(&emb_bytes).unwrap();
    assert_eq!(emb_json.data.len(), 2);
    assert_eq!(emb_json.data[0].embedding.len(), 16);

    let route_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"billing invoice","top_k":2}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(route_res.status(), StatusCode::OK);
    let route_bytes = axum::body::to_bytes(route_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let decision: RouteDecision = serde_json::from_slice(&route_bytes).unwrap();
    assert!(decision.matched);
    assert_eq!(decision.route, "billing");
    assert_eq!(decision.top_k.len(), 2);
}

#[tokio::test]
async fn matryoshka_dimensions_and_router_metrics_work_over_http_and_grpc() {
    let (router, embedder) = test_components();
    let app = build_http_router(AppState::new(router.clone(), embedder.clone()));

    let mrl_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"billing invoice","dimensions":8}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mrl_res.status(), StatusCode::OK);
    let mrl_bytes = axum::body::to_bytes(mrl_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let mrl: EmbeddingsResponse = serde_json::from_slice(&mrl_bytes).unwrap();
    assert_eq!(mrl.data[0].embedding.len(), 8);
    let norm: f32 = mrl.data[0]
        .embedding
        .as_floats()
        .unwrap()
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

    let bad_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"billing","dimensions":0}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_res.status(), StatusCode::BAD_REQUEST);

    let route_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"billing invoice"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(route_res.status(), StatusCode::OK);

    let metrics_res = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let metrics_text = String::from_utf8(
        axum::body::to_bytes(metrics_res.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_text.contains("embedroute_router_utterances 2"));
    assert!(metrics_text.contains("embedroute_router_cache_hit_ratio"));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let grpc_svc = EmbedRouteGrpcService::new(router, embedder);
    let server_handle = tokio::spawn(async move {
        TonicServer::builder()
            .add_service(grpc_svc)
            .serve_with_incoming(TcpIncoming::from(listener))
            .await
            .unwrap();
    });
    let uri = format!("http://{addr}");
    let channel = Endpoint::from_shared(uri).unwrap().connect().await.unwrap();
    let mut client = tonic::client::Grpc::new(channel);
    client.ready().await.unwrap();
    let grpc_mrl = client
        .unary(
            tonic::Request::new(GrpcEmbedRequest {
                input: vec!["gpu shader".to_string()],
                model: None,
                dimensions: Some(8),
            }),
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/Embed"),
            JsonCodec::<GrpcEmbedRequest, GrpcEmbedResponse>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert_eq!(grpc_mrl.embeddings[0].len(), 8);
    let g_norm: f32 = grpc_mrl.embeddings[0]
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();
    assert!((g_norm - 1.0).abs() < 1e-4);
    server_handle.abort();
}

#[tokio::test]
async fn readyz_base64_request_id_bearer_auth_backpressure_and_grpc_health_work() {
    let (router, embedder) = test_components();
    let runtime = ServerRuntime {
        api_key: Some(Arc::from("test-secret")),
        inflight: Some(Arc::new(tokio::sync::Semaphore::new(1))),
        ..Default::default()
    };
    let app = build_http_router(
        AppState::new(router.clone(), embedder.clone()).with_runtime(runtime.clone()),
    );

    let ready_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/readyz")
                .header("x-request-id", "trace-42")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ready_res.status(), StatusCode::OK);
    assert_eq!(ready_res.headers().get("x-request-id").unwrap(), "trace-42");

    let unauth_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"billing"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unauth_res.status(), StatusCode::UNAUTHORIZED);
    assert!(unauth_res.headers().get("x-request-id").is_some());

    let b64_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .header("authorization", "Bearer test-secret")
                .body(Body::from(
                    r#"{"input":"billing invoice","encoding_format":"base64"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(b64_res.status(), StatusCode::OK);
    let b64_bytes = axum::body::to_bytes(b64_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let b64_json: EmbeddingsResponse = serde_json::from_slice(&b64_bytes).unwrap();
    let expected_vec = embedder.embed("billing invoice").unwrap();
    assert_eq!(
        b64_json.data[0].embedding.as_base64().unwrap(),
        encode_f32_base64(&expected_vec)
    );

    let saturated_runtime = ServerRuntime {
        inflight: Some(Arc::new(tokio::sync::Semaphore::new(0))),
        ..Default::default()
    };
    let saturated_app = build_http_router(
        AppState::new(router.clone(), embedder.clone()).with_runtime(saturated_runtime),
    );
    let full_res = saturated_app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"billing"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(full_res.status(), StatusCode::TOO_MANY_REQUESTS);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let grpc_svc = EmbedRouteGrpcService::new(router.clone(), embedder).with_runtime(runtime);
    let grpc_health = GrpcHealthService::new(router);
    let server_handle = tokio::spawn(async move {
        TonicServer::builder()
            .add_service(grpc_svc)
            .add_service(grpc_health)
            .serve_with_incoming(TcpIncoming::from(listener))
            .await
            .unwrap();
    });
    let uri = format!("http://{addr}");
    let channel = Endpoint::from_shared(uri).unwrap().connect().await.unwrap();
    let mut client = tonic::client::Grpc::new(channel);
    client.ready().await.unwrap();

    let health_resp: GrpcHealthResponse = client
        .unary(
            tonic::Request::new(GrpcHealthRequest::default()),
            PathAndQuery::from_static("/grpc.health.v1.Health/Check"),
            JsonCodec::<GrpcHealthRequest, GrpcHealthResponse>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert_eq!(health_resp.status, "SERVING");

    client.ready().await.unwrap();
    let denied = client
        .unary(
            tonic::Request::new(GrpcRouteRequest {
                input: "billing invoice".to_string(),
                top_k: None,
            }),
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/Route"),
            JsonCodec::<GrpcRouteRequest, RouteDecision>::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(denied.code(), tonic::Code::Unauthenticated);

    client.ready().await.unwrap();
    let mut authed_req = tonic::Request::new(GrpcRouteRequest {
        input: "billing invoice".to_string(),
        top_k: None,
    });
    authed_req
        .metadata_mut()
        .insert("authorization", "Bearer test-secret".parse().unwrap());
    let authed_resp: RouteDecision = client
        .unary(
            authed_req,
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/Route"),
            JsonCodec::<GrpcRouteRequest, RouteDecision>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert_eq!(authed_resp.route, "billing");

    client.ready().await.unwrap();
    let pb_health: pb::HealthCheckResponse = client
        .unary(
            tonic::Request::new(pb::HealthCheckRequest::default()),
            PathAndQuery::from_static("/grpc.health.v1.Health/Check"),
            ProstCodec::<pb::HealthCheckRequest, pb::HealthCheckResponse>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert_eq!(pb_health.status, 1);

    client.ready().await.unwrap();
    let mut pb_embed_req = tonic::Request::new(pb::EmbedRequest {
        input: vec!["billing invoice".to_string()],
        model: String::new(),
        dimensions: Some(8),
    });
    pb_embed_req
        .metadata_mut()
        .insert("authorization", "Bearer test-secret".parse().unwrap());
    let pb_embed: pb::EmbedResponse = client
        .unary(
            pb_embed_req,
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/Embed"),
            ProstCodec::<pb::EmbedRequest, pb::EmbedResponse>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert_eq!(pb_embed.embeddings.len(), 1);
    assert_eq!(pb_embed.embeddings[0].values.len(), 8);

    client.ready().await.unwrap();
    let mut pb_route_req = tonic::Request::new(pb::RouteRequest {
        input: "billing invoice".to_string(),
        top_k: 2,
    });
    pb_route_req
        .metadata_mut()
        .insert("authorization", "Bearer test-secret".parse().unwrap());
    let pb_route: pb::RouteResponse = client
        .unary(
            pb_route_req,
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/Route"),
            ProstCodec::<pb::RouteRequest, pb::RouteResponse>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert_eq!(pb_route.route, "billing");
    assert_eq!(pb_route.top_k.len(), 2);

    client.ready().await.unwrap();
    let mut pb_batch_req = tonic::Request::new(pb::RouteBatchRequest {
        input: vec!["billing invoice".to_string(), "gpu shader".to_string()],
        top_k: 2,
    });
    pb_batch_req
        .metadata_mut()
        .insert("authorization", "Bearer test-secret".parse().unwrap());
    let pb_batch: pb::RouteBatchResponse = client
        .unary(
            pb_batch_req,
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/RouteBatch"),
            ProstCodec::<pb::RouteBatchRequest, pb::RouteBatchResponse>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert_eq!(pb_batch.decisions.len(), 2);
    assert_eq!(pb_batch.decisions[0].route, "billing");
    assert_eq!(pb_batch.decisions[1].route, "compute");

    client.ready().await.unwrap();
    let mut pb_rerank_req = tonic::Request::new(pb::RerankRequest {
        query: "gpu shader".to_string(),
        documents: vec![
            "billing invoice".to_string(),
            "gpu shader".to_string(),
            "billing".to_string(),
        ],
        top_n: 2,
        return_documents: true,
        model: String::new(),
    });
    pb_rerank_req
        .metadata_mut()
        .insert("authorization", "Bearer test-secret".parse().unwrap());
    let pb_rerank: pb::RerankResponse = client
        .unary(
            pb_rerank_req,
            PathAndQuery::from_static("/embedroute.v1.EmbedRouteService/Rerank"),
            ProstCodec::<pb::RerankRequest, pb::RerankResponse>::default(),
        )
        .await
        .unwrap()
        .into_inner();
    assert_eq!(pb_rerank.results.len(), 2);
    assert_eq!(pb_rerank.results[0].index, 1);
    assert_eq!(pb_rerank.results[0].document.as_deref(), Some("gpu shader"));
    assert!(pb_rerank.results[0].relevance_score >= pb_rerank.results[1].relevance_score);

    server_handle.abort();
}

#[tokio::test]
async fn http_rerank_endpoint_supports_cross_encoder_head_and_biencoder_fallback() {
    let cfg = BertConfig {
        vocab_size: 16,
        hidden_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        intermediate_size: 32,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Cls,
        position_offset: 0,
    };
    let bytes = synthetic_bert_bytes(&cfg);
    let weights = BertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
    let vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nbilling\ninvoice\ngpu\nshader\n";
    let tokenizer = Arc::new(WordPieceTokenizer::from_vocab_str(vocab).unwrap());

    let bi_embedder = Arc::new(
        BertEmbedder::from_weights(weights.clone(), tokenizer.clone(), 16, "rerank-bi", true)
            .unwrap(),
    );
    let head_w: Vec<f32> = (0..16)
        .map(|i| if i % 2 == 0 { 1.5 } else { -1.5 })
        .collect();
    let head = RerankHead::from_linear(head_w, 0.1).unwrap();
    let cross_embedder = Arc::new(
        BertEmbedder::from_weights(weights.clone(), tokenizer.clone(), 16, "rerank-cross", true)
            .unwrap()
            .with_rerank_head(head.clone()),
    );
    assert!(cross_embedder.has_rerank_head());

    let gpu_cross = Arc::new(
        BertEmbedder::from_weights(weights.clone(), tokenizer.clone(), 16, "rerank-gpu", false)
            .unwrap()
            .with_rerank_head(head.clone()),
    );
    let pair = tokenizer.encode_pair("gpu shader", "gpu shader", 16);
    let expected_raw = weights
        .forward_cpu_with_norm(&pair.input_ids, &pair.attention_mask, false)
        .unwrap();
    let expected_normed = weights
        .forward_cpu_with_norm(&pair.input_ids, &pair.attention_mask, true)
        .unwrap();
    let expected_score = head.score_embedding(&expected_raw).unwrap();
    let normed_score = head.score_embedding(&expected_normed).unwrap();
    assert!((expected_score - normed_score).abs() > 0.05);

    let cpu_scores = cross_embedder
        .rerank("gpu shader", &["gpu shader".to_string()], None)
        .unwrap();
    let gpu_scores = gpu_cross
        .rerank("gpu shader", &["gpu shader".to_string()], None)
        .unwrap();
    assert!((cpu_scores[0].1 - expected_score).abs() <= 1e-4);
    assert!((gpu_scores[0].1 - expected_score).abs() <= 1e-4);

    let routes = vec![RouteDefinition {
        name: "billing".to_string(),
        utterances: vec!["billing invoice".to_string()],
        threshold: 0.5,
    }];
    let router = Arc::new(
        SemanticRouter::new(cross_embedder.clone(), routes, RouterConfig::default()).unwrap(),
    );
    let app = build_http_router(AppState::new(router, cross_embedder));

    let req = Request::builder()
        .method("POST")
        .uri("/v1/rerank")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({
                "query": "gpu shader",
                "documents": ["billing invoice", "gpu shader"],
                "top_n": 2,
                "return_documents": true
            })
            .to_string(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    let parsed: RerankResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.model, "rerank-cross");
    assert_eq!(parsed.results.len(), 2);
    assert!(parsed.results[0].relevance_score >= parsed.results[1].relevance_score);
    assert!(parsed.results[0].document.is_some());

    let bi_ranked = bi_embedder
        .rerank(
            "gpu shader",
            &["billing invoice".to_string(), "gpu shader".to_string()],
            Some(1),
        )
        .unwrap();
    assert_eq!(bi_ranked.len(), 1);
    assert_eq!(bi_ranked[0].0, 1);
}

#[tokio::test]
async fn multi_model_registry_and_ivf_routing_work_end_to_end() {
    let (router, default_embedder) = test_components();
    let cfg32 = BertConfig {
        vocab_size: 16,
        hidden_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        intermediate_size: 64,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Mean,
        position_offset: 0,
    };
    let weights32 =
        BertWeights::from_safetensors_bytes(&synthetic_bert_bytes(&cfg32), cfg32).unwrap();
    let vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nbilling\ninvoice\ngpu\nshader\n";
    let tok = Arc::new(WordPieceTokenizer::from_vocab_str(vocab).unwrap());
    let alt_embedder = Arc::new(
        BertEmbedder::from_weights(weights32, tok, 16, "alt-bert-32", true)
            .unwrap()
            .with_continuous_batching(8, 4096, 2),
    );

    let registry = ModelRegistry::new(default_embedder.clone());
    registry.register("alt-bert-32", alt_embedder).unwrap();
    let app = build_http_router(AppState::new(router, default_embedder).with_registry(registry));

    let models_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_res.status(), StatusCode::OK);
    let models_body = axum::body::to_bytes(models_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let models_json: serde_json::Value = serde_json::from_slice(&models_body).unwrap();
    let ids: Vec<&str> = models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["alt-bert-32", "synthetic-bert"]);

    let alt_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"alt-bert-32","input":["billing invoice"]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(alt_res.status(), StatusCode::OK);
    let alt_body = axum::body::to_bytes(alt_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let alt_parsed: EmbeddingsResponse = serde_json::from_slice(&alt_body).unwrap();
    assert_eq!(alt_parsed.model, "alt-bert-32");
    assert_eq!(alt_parsed.data[0].embedding.len(), 32);

    let missing_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"does-not-exist","input":["billing"]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_res.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn http_chat_completions_supports_paged_decode_streaming_and_rejects_encoders() {
    let (router, enc_embedder) = test_components();
    let cfg = ModernBertConfig {
        vocab_size: 16,
        hidden_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 64,
        max_seq_len: 32,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::LastToken,
        is_causal: true,
    };
    let mut raw_data: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let make = |name: String, shape: Vec<usize>, seed: f32| {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i % 13) as f32) - 6.0) * 0.02 + seed)
            .collect();
        (name, shape, vals)
    };
    let h = cfg.hidden_size;
    let kv_h = cfg.effective_kv_heads() * (h / cfg.num_attention_heads);
    let inter = cfg.intermediate_size;
    raw_data.push(make(
        "model.embed_tokens.weight".into(),
        vec![cfg.vocab_size, h],
        0.01,
    ));
    raw_data.push(("model.norm.weight".into(), vec![h], vec![1.0; h]));
    raw_data.push((
        "model.layers.0.input_layernorm.weight".into(),
        vec![h],
        vec![1.0; h],
    ));
    raw_data.push(make(
        "model.layers.0.self_attn.q_proj.weight".into(),
        vec![h, h],
        0.01,
    ));
    raw_data.push(make(
        "model.layers.0.self_attn.k_proj.weight".into(),
        vec![kv_h, h],
        -0.01,
    ));
    raw_data.push(make(
        "model.layers.0.self_attn.v_proj.weight".into(),
        vec![kv_h, h],
        0.005,
    ));
    raw_data.push(make(
        "model.layers.0.self_attn.o_proj.weight".into(),
        vec![h, h],
        0.01,
    ));
    raw_data.push((
        "model.layers.0.post_attention_layernorm.weight".into(),
        vec![h],
        vec![1.0; h],
    ));
    raw_data.push(make(
        "model.layers.0.mlp.gate_proj.weight".into(),
        vec![inter, h],
        0.015,
    ));
    raw_data.push(make(
        "model.layers.0.mlp.up_proj.weight".into(),
        vec![inter, h],
        -0.015,
    ));
    raw_data.push(make(
        "model.layers.0.mlp.down_proj.weight".into(),
        vec![h, inter],
        0.01,
    ));
    let byte_vecs: Vec<(String, Vec<usize>, Vec<u8>)> = raw_data
        .into_iter()
        .map(|(n, s, v)| (n, s, v.into_iter().flat_map(|f| f.to_le_bytes()).collect()))
        .collect();
    let mut map = HashMap::new();
    for (n, s, b) in &byte_vecs {
        map.insert(
            n.clone(),
            TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
        );
    }
    let bytes = serialize(&map, None).unwrap();
    let weights = ModernBertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
    let vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nuser\nhello\ngpu\nshader\nroute\n";
    let tok = Arc::new(WordPieceTokenizer::from_vocab_str(vocab).unwrap());
    let chat_embedder = Arc::new(
        BertEmbedder::from_modernbert_weights(
            weights,
            tok,
            32,
            "tiny-causal",
            WeightPrecision::F32,
            false,
        )
        .unwrap(),
    );

    let registry = ModelRegistry::new(enc_embedder.clone());
    registry.register("tiny-causal", chat_embedder).unwrap();
    let app = build_http_router(AppState::new(router, enc_embedder).with_registry(registry));

    let rejected = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"messages":[{"role":"user","content":"hello"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);

    let ok_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "tiny-causal",
                        "messages": [{"role": "user", "content": "hello gpu"}],
                        "max_tokens": 4,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_res.status(), StatusCode::OK);
    let ok_body = axum::body::to_bytes(ok_res.into_body(), usize::MAX)
        .await
        .unwrap();
    let parsed: ChatCompletionsResponse = serde_json::from_slice(&ok_body).unwrap();
    assert_eq!(parsed.object, "chat.completion");
    assert_eq!(parsed.choices.len(), 1);
    assert_eq!(parsed.usage.completion_tokens, 4);

    let sse_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "tiny-causal",
                        "messages": [{"role": "user", "content": "hello gpu"}],
                        "max_tokens": 3,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_res.status(), StatusCode::OK);
    let sse_text = String::from_utf8(
        axum::body::to_bytes(sse_res.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(sse_text.contains("chat.completion.chunk"));
    assert!(sse_text.contains("data: [DONE]"));
}

#[tokio::test]
async fn runtime_model_load_unload_lru_eviction_and_otlp_span_export_work() {
    use tokio::io::AsyncReadExt;
    use tracing_subscriber::layer::SubscriberExt;

    let (router, default_embedder) = test_components();
    let tmp_dir = std::env::temp_dir().join(format!("embedroute_ops_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let cfg = BertConfig {
        vocab_size: 16,
        hidden_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        intermediate_size: 32,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Mean,
        position_offset: 0,
    };
    let model_a = tmp_dir.join("model_a.safetensors");
    let model_b = tmp_dir.join("model_b.safetensors");
    let vocab_path = tmp_dir.join("vocab.txt");
    let cfg_path = tmp_dir.join("config.json");
    std::fs::write(&model_a, synthetic_bert_bytes(&cfg)).unwrap();
    std::fs::write(&model_b, synthetic_bert_bytes(&cfg)).unwrap();
    std::fs::write(&vocab_path, "[PAD]\n[UNK]\n[CLS]\n[SEP]\ngpu\nshader\n").unwrap();
    std::fs::write(
        &cfg_path,
        r#"{"model_type":"bert","vocab_size":16,"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":4,"intermediate_size":32,"max_position_embeddings":16}"#,
    )
    .unwrap();

    let registry = ModelRegistry::with_capacity(default_embedder.clone(), Some(2));
    let runtime = ServerRuntime {
        api_key: Some(Arc::from("ops-secret")),
        ..Default::default()
    };
    let app = build_http_router(
        AppState::new(router, default_embedder)
            .with_registry(registry.clone())
            .with_runtime(runtime),
    );

    let unauth = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/models/load")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "id": "hot-a",
                        "model_path": model_a,
                        "vocab_path": vocab_path,
                        "config_path": cfg_path,
                        "force_cpu": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    let load_a = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/models/load")
                .header("authorization", "Bearer ops-secret")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "id": "hot-a",
                        "model_path": model_a,
                        "vocab_path": vocab_path,
                        "config_path": cfg_path,
                        "force_cpu": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(load_a.status(), StatusCode::OK);
    assert_eq!(registry.list(), vec!["hot-a", "synthetic-bert"]);

    let load_b = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/models/load")
                .header("authorization", "Bearer ops-secret")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "id": "hot-b",
                        "model_path": model_b,
                        "vocab_path": vocab_path,
                        "config_path": cfg_path,
                        "force_cpu": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(load_b.status(), StatusCode::OK);
    assert_eq!(registry.list(), vec!["hot-b", "synthetic-bert"]);

    let del_default = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/models/synthetic-bert")
                .header("authorization", "Bearer ops-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_default.status(), StatusCode::BAD_REQUEST);

    let del_b = app
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/models/hot-b")
                .header("authorization", "Bearer ops-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_b.status(), StatusCode::OK);
    assert_eq!(registry.list(), vec!["synthetic-bert"]);

    let otel_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let otel_addr = otel_listener.local_addr().unwrap();
    let recv_task = tokio::spawn(async move {
        let (mut socket, _) = otel_listener.accept().await.unwrap();
        let mut buf = vec![0_u8; 4096];
        let n = socket.read(&mut buf).await.unwrap();
        String::from_utf8_lossy(&buf[..n]).into_owned()
    });
    let layer = embedroute_server::otel::spawn_otlp_layer(&format!("http://{otel_addr}")).unwrap();
    let subscriber = tracing_subscriber::registry().with(layer);
    tracing::subscriber::with_default(subscriber, || {
        let span = tracing::info_span!("embedroute_test_span");
        let _enter = span.enter();
    });
    let raw_http = tokio::time::timeout(std::time::Duration::from_secs(3), recv_task)
        .await
        .unwrap()
        .unwrap();
    assert!(raw_http.contains("POST /v1/traces HTTP/1.1"));
    assert!(raw_http.contains("resourceSpans"));
    assert!(raw_http.contains("embedroute_test_span"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn studio_ui_catalog_verify_and_task_stream_work() {
    let (router, default_embedder) = test_components();
    let app = build_http_router(AppState::new(router, default_embedder));

    let ui_res = app
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(ui_res.status(), StatusCode::OK);
    let ui_html = String::from_utf8(
        axum::body::to_bytes(ui_res.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(ui_html.contains("EmbedRoute Studio"));

    for spa_route in [
        "/hub",
        "/models",
        "/playground/chat",
        "/router",
        "/vision",
        "/benchmarks",
        "/activity",
    ] {
        let route_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(spa_route)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(route_res.status(), StatusCode::OK, "route {spa_route}");
    }

    let asset_path = ui_html
        .split("src=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .expect("embedded script src asset");
    assert!(asset_path.starts_with("/assets/"));
    let asset_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(asset_path)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(asset_res.status(), StatusCode::OK);
    assert!(
        asset_res
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("javascript")
    );

    let miss_api = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/nonexistent")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(miss_api.status(), StatusCode::NOT_FOUND);

    let emb_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"studio task log check"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(emb_res.status(), StatusCode::OK);

    let cat_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/studio/catalog")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cat_res.status(), StatusCode::OK);
    let cat_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(cat_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(cat_json["loaded_models"].as_array().unwrap().len(), 1);

    let tasks_res = app
        .oneshot(
            Request::builder()
                .uri("/v1/studio/tasks")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(tasks_res.status(), StatusCode::OK);
    let tasks_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(tasks_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    let tasks = tasks_json["tasks"].as_array().unwrap();
    assert_eq!(tasks[0]["kind"], "embeddings");
}

#[tokio::test]
async fn studio_bench_matrix_reports_throughput_and_records_task() {
    let (router, default_embedder) = test_components();
    let tmp_dir = std::env::temp_dir().join(format!("embedroute_bench_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let cfg = BertConfig {
        vocab_size: 16,
        hidden_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        intermediate_size: 32,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Mean,
        position_offset: 0,
    };
    let model_path = tmp_dir.join("model.safetensors");
    let vocab_path = tmp_dir.join("vocab.txt");
    let cfg_path = tmp_dir.join("config.json");
    std::fs::write(&model_path, synthetic_bert_bytes(&cfg)).unwrap();
    std::fs::write(&vocab_path, "[PAD]\n[UNK]\n[CLS]\n[SEP]\ngpu\nshader\n").unwrap();
    std::fs::write(
        &cfg_path,
        r#"{"model_type":"bert","vocab_size":16,"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":4,"intermediate_size":32,"max_position_embeddings":16}"#,
    )
    .unwrap();

    let app = build_http_router(AppState::new(router, default_embedder));
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/studio/bench")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model_path": model_path,
                        "vocab_path": vocab_path,
                        "config_path": cfg_path,
                        "precisions": ["f32", "i8"],
                        "batch_sizes": [1, 4],
                        "iters": 2,
                        "include_cpu": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    let rows = body["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 6);
    assert!(body["markdown"].as_str().unwrap().contains("| Precision |"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn vision_encoder_load_and_image_embeddings_work() {
    let (router, default_embedder) = test_components();
    let tmp_dir = std::env::temp_dir().join(format!("embedroute_vit_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let h = 16_usize;
    let inter = 32_usize;
    let patch = 4_usize;
    let img_size = 8_usize;
    let seq = 5_usize;
    let make_tensor = |shape: Vec<usize>, seed: f32| -> (Vec<usize>, Vec<f32>) {
        let len: usize = shape.iter().product();
        let vals = (0..len)
            .map(|i| (((i % 13) as f32) - 6.0) * 0.025 + seed)
            .collect();
        (shape, vals)
    };
    let mut raw: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let (s, d) = make_tensor(vec![h, 3, patch, patch], 0.02);
    raw.push((
        "vision_model.embeddings.patch_embedding.weight".into(),
        s,
        d,
    ));
    raw.push((
        "vision_model.embeddings.patch_embedding.bias".into(),
        vec![h],
        vec![0.01; h],
    ));
    raw.push((
        "vision_model.embeddings.class_embedding".into(),
        vec![h],
        vec![0.03; h],
    ));
    let (s, d) = make_tensor(vec![seq, h], -0.01);
    raw.push((
        "vision_model.embeddings.position_embedding.weight".into(),
        s,
        d,
    ));
    raw.push((
        "vision_model.encoder.layers.0.layer_norm1.weight".into(),
        vec![h],
        vec![1.0; h],
    ));
    raw.push((
        "vision_model.encoder.layers.0.layer_norm1.bias".into(),
        vec![h],
        vec![0.0; h],
    ));
    for (proj, seed) in [
        ("self_attn.q_proj", 0.01),
        ("self_attn.k_proj", -0.01),
        ("self_attn.v_proj", 0.015),
        ("self_attn.out_proj", 0.02),
    ] {
        let (s, d) = make_tensor(vec![h, h], seed);
        raw.push((format!("vision_model.encoder.layers.0.{proj}.weight"), s, d));
        raw.push((
            format!("vision_model.encoder.layers.0.{proj}.bias"),
            vec![h],
            vec![0.0; h],
        ));
    }
    raw.push((
        "vision_model.encoder.layers.0.layer_norm2.weight".into(),
        vec![h],
        vec![1.0; h],
    ));
    raw.push((
        "vision_model.encoder.layers.0.layer_norm2.bias".into(),
        vec![h],
        vec![0.0; h],
    ));
    let (s1, d1) = make_tensor(vec![inter, h], 0.01);
    raw.push((
        "vision_model.encoder.layers.0.mlp.fc1.weight".into(),
        s1,
        d1,
    ));
    raw.push((
        "vision_model.encoder.layers.0.mlp.fc1.bias".into(),
        vec![inter],
        vec![0.0; inter],
    ));
    let (s2, d2) = make_tensor(vec![h, inter], -0.01);
    raw.push((
        "vision_model.encoder.layers.0.mlp.fc2.weight".into(),
        s2,
        d2,
    ));
    raw.push((
        "vision_model.encoder.layers.0.mlp.fc2.bias".into(),
        vec![h],
        vec![0.0; h],
    ));
    raw.push((
        "vision_model.post_layernorm.weight".into(),
        vec![h],
        vec![1.0; h],
    ));
    raw.push((
        "vision_model.post_layernorm.bias".into(),
        vec![h],
        vec![0.0; h],
    ));
    let st_bytes = serialize_tensors(raw);

    let model_path = tmp_dir.join("vision.safetensors");
    let cfg_path = tmp_dir.join("config.json");
    let cfg_json = serde_json::json!({
        "model_type": "clip",
        "vision_config": {
            "image_size": img_size,
            "patch_size": patch,
            "num_channels": 3,
            "hidden_size": h,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "intermediate_size": inter
        }
    })
    .to_string();
    std::fs::write(&model_path, &st_bytes).unwrap();
    std::fs::write(&cfg_path, &cfg_json).unwrap();

    let vit_cfg = VitConfig::from_hf_config_str(&cfg_json).unwrap();
    let cpu_vit = VitWeights::from_safetensors_bytes(&st_bytes, vit_cfg).unwrap();
    let pixels: Vec<f32> = (0..3 * img_size * img_size)
        .map(|i| ((i % 19) as f32) * 0.05 - 0.4)
        .collect();
    let expected = cpu_vit.forward_image_cpu(&pixels).unwrap();

    let app = build_http_router(AppState::new(router, default_embedder));
    let load_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/vision/load")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "id": "mini-clip",
                        "model_path": model_path,
                        "config_path": cfg_path,
                        "precision": "f32"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(load_res.status(), StatusCode::OK);

    let list_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/vision/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(list_res.status(), StatusCode::OK);

    let emb_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings/image")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "mini-clip",
                        "pixels": pixels
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(emb_res.status(), StatusCode::OK);
    let parsed: EmbeddingsResponse = serde_json::from_slice(
        &axum::body::to_bytes(emb_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    let gpu_vec = parsed.data[0].embedding.as_floats().unwrap();
    assert!(max_abs_diff(&expected, gpu_vec).unwrap() <= 1e-4);

    // Ensure /v1/embeddings/image accepts >2 MiB JSON bodies (e.g. 224x224 ViT RGB payloads)
    // rather than failing with 413 PAYLOAD_TOO_LARGE from Axum's default 2 MiB extractor limit.
    let large_body = serde_json::json!({
        "model": "mini-clip",
        "pixels": vec![0.123_456_7_f32; 3 * 224 * 224]
    })
    .to_string();
    assert!(large_body.len() > 2 * 1024 * 1024);
    let large_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings/image")
                .header("content-type", "application/json")
                .body(Body::from(large_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(large_res.status(), StatusCode::BAD_REQUEST);

    let tasks_res = app
        .oneshot(
            Request::builder()
                .uri("/v1/studio/tasks")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let tasks_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(tasks_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(tasks_json["tasks"][0]["kind"], "error");
    assert_eq!(tasks_json["tasks"][0]["status"], 400);
    assert_eq!(tasks_json["tasks"][1]["kind"], "image_embeddings");

    // Re-create a fresh router instance with same ViT files to verify studio bench/verify/text-load rejection
    let (router2, default_embedder2) = test_components();
    let app2 = build_http_router(AppState::new(router2, default_embedder2));

    let verify_res = app2
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/studio/verify")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model_path": model_path,
                        "config_path": cfg_path,
                        "precision": "f16"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(verify_res.status(), StatusCode::OK);
    let verify_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(verify_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(verify_json["arch"], "vit");
    assert_eq!(verify_json["passed"], true);

    let bench_res = app2
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/studio/bench")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model_path": model_path,
                        "config_path": cfg_path,
                        "precisions": ["f32", "f16"],
                        "batch_sizes": [1],
                        "iters": 1,
                        "include_cpu": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bench_res.status(), StatusCode::OK);
    let bench_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(bench_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    let bench_rows = bench_json["rows"].as_array().unwrap();
    assert_eq!(bench_rows.len(), 3);
    assert!(
        bench_rows
            .iter()
            .all(|r| r["cosine_similarity"].as_f64().unwrap() > 0.999)
    );

    let text_load_res = app2
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/models/load")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "id": "wrong-lane",
                        "model_path": model_path,
                        "config_path": cfg_path
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(text_load_res.status(), StatusCode::BAD_REQUEST);
    let text_load_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(text_load_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(
        text_load_json["error"]
            .as_str()
            .unwrap()
            .contains("vision architecture")
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn enterprise_rate_limit_cors_and_audit_headers_work() {
    let (router, default_embedder) = test_components();
    let runtime = ServerRuntime {
        rate_limiter: Some(TokenBucketLimiter::new(1.0)),
        cors_origins: Some(Arc::from("https://app.example.com")),
        ..Default::default()
    };
    let app = build_http_router(AppState::new(router, default_embedder).with_runtime(runtime));

    let preflight = app
        .clone()
        .oneshot(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/embeddings")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(preflight.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        preflight
            .headers()
            .get("access-control-allow-origin")
            .unwrap(),
        "https://app.example.com"
    );

    let ok_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"audit header check"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_res.status(), StatusCode::OK);
    assert!(ok_res.headers().get("x-embedroute-version").is_some());
    assert!(ok_res.headers().get("x-embedroute-adapter").is_some());
    assert!(ok_res.headers().get("x-embedroute-precision").is_some());
    assert_eq!(
        ok_res.headers().get("access-control-allow-origin").unwrap(),
        "https://app.example.com"
    );

    let limited = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"exceeds rate limit"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(limited.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(limited.headers().get("retry-after").unwrap(), "1");

    let metrics_res = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let metrics_txt = String::from_utf8(
        axum::body::to_bytes(metrics_res.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_txt.contains("embedroute_models_loaded 1"));
    assert!(metrics_txt.contains("embedroute_vision_models_loaded 0"));
    assert!(metrics_txt.contains("embedroute_rate_limit_enabled 1"));
}

#[test]
fn hf_repo_validation_rejects_traversal_and_accepts_presets() {
    let (repo, preset) = resolve_repo_input("minilm").unwrap();
    assert_eq!(repo, "sentence-transformers/all-MiniLM-L6-v2");
    assert_eq!(preset.unwrap().id, "minilm");

    let (custom, custom_preset) = resolve_repo_input("intfloat/e5-small-v2").unwrap();
    assert_eq!(custom, "intfloat/e5-small-v2");
    assert!(custom_preset.is_none());

    for bad in [
        "",
        "single",
        "../escape",
        "org/..",
        ".dot/repo",
        "a/b/c",
        "org/bad repo",
    ] {
        assert!(resolve_repo_input(bad).is_err(), "should reject {bad:?}");
    }
}

#[tokio::test]
async fn studio_hf_download_manager_fetches_and_exposes_catalog_presets() {
    use axum::routing::get;

    let tmp_dir = std::env::temp_dir().join(format!(
        "embedroute_hf_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let mock_hub = axum::Router::new().route(
        "/{owner}/{repo}/resolve/main/{file}",
        get(
            |axum::extract::Path((_owner, repo, file)): axum::extract::Path<(
                String,
                String,
                String,
            )>| async move {
                match (repo.as_str(), file.as_str()) {
                    ("all-MiniLM-L6-v2", "config.json") => (
                        StatusCode::OK,
                        br#"{"model_type":"bert","hidden_size":384}"#.to_vec(),
                    ),
                    ("all-MiniLM-L6-v2", "vocab.txt") => {
                        (StatusCode::OK, b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n".to_vec())
                    }
                    ("all-MiniLM-L6-v2", "model.safetensors") => {
                        (StatusCode::OK, b"FAKE_SAFETENSORS_MINILM".to_vec())
                    }
                    ("tiny-vit", "config.json") => (
                        StatusCode::OK,
                        br#"{"model_type":"vit","vision_config":{"image_size":224}}"#.to_vec(),
                    ),
                    ("tiny-vit", "model.safetensors") => {
                        (StatusCode::OK, b"FAKE_SAFETENSORS_VIT".to_vec())
                    }
                    _ => (StatusCode::NOT_FOUND, Vec::new()),
                }
            },
        ),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_hub).await;
    });

    let (router, default_embedder) = test_components();
    let downloads =
        DownloadManager::new(tmp_dir.clone()).with_hub_base_url(format!("http://{addr}"));
    let app = build_http_router(AppState::new(router, default_embedder).with_downloads(downloads));

    // Bad repo should be rejected immediately with 400
    let bad_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/studio/downloads")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"repo":"../bad"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_res.status(), StatusCode::BAD_REQUEST);

    // Nonexistent job cancel returns 404
    let miss_cancel = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/studio/downloads/hf-999")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(miss_cancel.status(), StatusCode::NOT_FOUND);

    // Trigger preset download ("minilm") and custom vision repo ("acme/tiny-vit")
    for payload in [r#"{"repo":"minilm"}"#, r#"{"repo":"acme/tiny-vit"}"#] {
        let dl_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/studio/downloads")
                    .header("content-type", "application/json")
                    .body(Body::from(payload))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dl_res.status(), StatusCode::ACCEPTED);
    }

    // Poll until both downloads finish
    let mut both_done = false;
    for _ in 0..40 {
        let jobs_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/studio/downloads")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let jobs_json: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(jobs_res.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        let arr = jobs_json["downloads"].as_array().unwrap();
        if arr.len() == 2 && arr.iter().all(|j| j["status"] == "completed") {
            both_done = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert!(both_done, "mock HF downloads did not finish in time");

    assert!(tmp_dir.join("all-MiniLM-L6-v2/vocab.txt").is_file());
    assert!(tmp_dir.join("all-MiniLM-L6-v2/model.safetensors").is_file());
    assert!(tmp_dir.join("tiny-vit/model.safetensors").is_file());

    // Studio catalog should now show minilm as downloaded and both models_on_disk
    let cat_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/studio/catalog")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let cat_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(cat_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    let minilm = cat_json["presets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "minilm")
        .unwrap();
    assert_eq!(minilm["downloaded"], true);
    assert_eq!(cat_json["models_on_disk"].as_array().unwrap().len(), 2);

    server_handle.abort();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn failing_v1_request_preserves_body_and_records_task_audit() {
    let (router, embedder) = test_components();
    let state = AppState::new(router, embedder);
    let app = build_http_router(state);

    let err_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/models/load")
                .header("content-type", "application/json")
                .header("x-request-id", "err-audit-check")
                .body(Body::from(
                    r#"{"id":"bad","model_path":"D:/does/not/exist/model.safetensors"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(err_res.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        err_res.headers().get("x-request-id").unwrap(),
        "err-audit-check"
    );
    let err_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(err_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(err_json["error"].as_str().is_some_and(|s| !s.is_empty()));

    let tasks_res = app
        .oneshot(
            Request::builder()
                .uri("/v1/studio/tasks")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let tasks_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(tasks_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    let recorded = tasks_json["tasks"].as_array().unwrap();
    assert!(recorded.iter().any(|t| {
        t["kind"] == "error"
            && t["status"] == 400
            && t["summary"]
                .as_str()
                .is_some_and(|s| s.contains("POST /v1/models/load"))
    }));
}

#[tokio::test]
async fn stale_generation_reload_cannot_overwrite_newer_reload() {
    let (router, embedder) = test_components();
    let app = build_http_router(AppState::new(router, embedder));

    let gen5_body = r#"{
        "generation": 5,
        "fallback_route": "general",
        "routes": [
            {"name": "gen5_route", "utterances": ["gpu shader"], "threshold": 0.5}
        ]
    }"#;
    let res5 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/reload")
                .header("content-type", "application/json")
                .body(Body::from(gen5_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res5.status(), StatusCode::OK);
    let json5: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(res5.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(json5["applied"], true);
    assert_eq!(json5["status"], "reloaded");
    assert_eq!(json5["generation"], 5);
    assert!(json5["embed_ms"].as_f64().unwrap() >= 0.0);
    assert!(json5["accept_to_visible_ms"].as_f64().unwrap() >= json5["embed_ms"].as_f64().unwrap());

    let gen3_body = r#"{
        "generation": 3,
        "fallback_route": "general",
        "routes": [
            {"name": "stale_gen3", "utterances": ["gpu shader"], "threshold": 0.5}
        ]
    }"#;
    let res3 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/reload")
                .header("content-type", "application/json")
                .body(Body::from(gen3_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res3.status(), StatusCode::OK);
    let json3: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(res3.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(json3["applied"], false);
    assert_eq!(json3["status"], "ignored_stale");
    assert_eq!(json3["generation"], 5);

    let route_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"gpu shader"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let route_decision: RouteDecision = serde_json::from_slice(
        &axum::body::to_bytes(route_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(route_decision.route, "gen5_route");
}

#[tokio::test]
async fn route_mutate_handles_stale_upsert_delete_cache_purge_and_restart() {
    let dir = std::env::temp_dir().join(format!("embedroute_http_mutate_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let state_path = dir.join("routes.state.json");

    let (initial_router, embedder) = test_components();
    let unconfigured = build_http_router(AppState::new(initial_router, embedder.clone()));
    let unconfigured_res = unconfigured
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/mutate")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"op":"delete","generation":1,"name":"billing"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unconfigured_res.status(), StatusCode::NOT_IMPLEMENTED);

    let router_cfg = RouterConfig {
        fallback_route: "general".to_string(),
        exact_cache_capacity: 64,
        normalize_cache_keys: true,
        ..RouterConfig::default()
    };
    let store = Arc::new(embedroute_server::RouteStore::new(
        embedder.clone(),
        router_cfg.clone(),
        Some(state_path.clone()),
    ));
    let app = build_http_router(
        AppState::new(store.current_router().unwrap(), embedder.clone()).with_route_store(store),
    );

    let upsert1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/mutate")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"op":"upsert","generation":1,"route":{"name":"gpu_ops","utterances":["gpu shader"],"threshold":0.5}}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(upsert1.status(), StatusCode::OK);
    let upsert1_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(upsert1.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(upsert1_json["applied"], true);
    assert!(upsert1_json["embed_ms"].as_f64().unwrap() >= 0.0);
    assert!(
        upsert1_json["accept_to_visible_ms"].as_f64().unwrap()
            >= upsert1_json["embed_ms"].as_f64().unwrap()
    );

    let _ = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"gpu shader"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let warm_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"gpu shader"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let warm_dec: RouteDecision = serde_json::from_slice(
        &axum::body::to_bytes(warm_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(warm_dec.route, "gpu_ops");
    assert!(warm_dec.cache_hit);

    let del2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/mutate")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"op":"delete","generation":2,"name":"gpu_ops"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let del2_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(del2.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(del2_json["applied"], true);
    assert_eq!(del2_json["active_generation"], 2);

    let after_del = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"gpu shader"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let after_del_dec: RouteDecision = serde_json::from_slice(
        &axum::body::to_bytes(after_del.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(!after_del_dec.matched);
    assert!(!after_del_dec.cache_hit);
    assert_eq!(after_del_dec.route, "general");

    let stale = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/mutate")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"op":"upsert","generation":1,"route":{"name":"gpu_ops","utterances":["gpu shader"],"threshold":0.5}}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let stale_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(stale.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(stale_json["applied"], false);
    assert_eq!(stale_json["active_generation"], 2);

    let recovered = Arc::new(
        embedroute_server::RouteStore::load_or_new(embedder.clone(), router_cfg, state_path)
            .unwrap(),
    );
    let recovered_app = build_http_router(
        AppState::new(recovered.current_router().unwrap(), embedder).with_route_store(recovered),
    );
    let retry_del = recovered_app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/mutate")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"op":"delete","generation":2,"name":"gpu_ops"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let retry_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(retry_del.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(retry_json["applied"], false);
    assert_eq!(retry_json["active_generation"], 2);

    let post_restart = recovered_app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"gpu shader"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let post_restart_dec: RouteDecision = serde_json::from_slice(
        &axum::body::to_bytes(post_restart.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(!post_restart_dec.matched);
    assert_eq!(post_restart_dec.route, "general");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn studio_bench_retrieval_reports_recall_ndcg_and_memory() {
    let (_router, embedder) = test_components();
    let dir =
        std::env::temp_dir().join(format!("embedroute_bench_retrieval_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = BertConfig {
        vocab_size: 16,
        hidden_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        intermediate_size: 32,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Mean,
        position_offset: 0,
    };
    let model_path = dir.join("model.safetensors");
    let vocab_path = dir.join("vocab.txt");
    let config_path = dir.join("config.json");
    std::fs::write(&model_path, synthetic_bert_bytes(&cfg)).unwrap();
    std::fs::write(&vocab_path, "[PAD]\n[UNK]\n[CLS]\n[SEP]\ngpu\nshader\n").unwrap();
    std::fs::write(
        &config_path,
        r#"{"model_type":"bert","vocab_size":16,"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":4,"intermediate_size":32,"max_position_embeddings":16}"#,
    )
    .unwrap();

    let app = build_http_router(AppState::new(_router, embedder));
    let body = serde_json::json!({
        "model_path": model_path,
        "vocab_path": vocab_path,
        "config_path": config_path,
        "precisions": ["f32"],
        "modes": [{"kind": "dense"}, {"kind": "hybrid", "alpha": 0.35}],
        "iters": 2,
        "max_seq_len": 16,
        "include_cpu": true
    });
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/studio/bench-retrieval")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    let rows = json["rows"].as_array().unwrap();
    assert!(rows.len() >= 2);
    for row in rows {
        let r1 = row["recall_at_1"].as_f64().unwrap();
        let r10 = row["recall_at_10"].as_f64().unwrap();
        let ndcg10 = row["ndcg_at_10"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&r1));
        assert!((0.0..=1.0).contains(&r10));
        assert!((0.0..=1.0).contains(&ndcg10));
        assert!(row["index_bytes"].as_u64().unwrap() > 0);
        assert!(row["queries_per_sec"].as_f64().unwrap() >= 0.0);
    }
    let md = json["markdown"].as_str().unwrap();
    assert!(md.contains("Recall@1"));
    assert!(md.contains("NDCG@10"));
    assert!(md.contains("Index (KB)"));

    let tasks_res = app
        .oneshot(
            Request::builder()
                .uri("/v1/studio/tasks")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let tasks_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(tasks_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(
        tasks_json["tasks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| { t["kind"] == "bench_retrieval" && t["status"] == 200 })
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn build_route_store_from_manifest_seeds_and_recovers_tombstones() {
    let (_router, embedder) = test_components();
    let dir =
        std::env::temp_dir().join(format!("embedroute_manifest_store_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let state_path = dir.join("routes.state.json");

    let manifest: embedroute_server::RoutesManifest = serde_json::from_str(
        r#"{
            "generation": 1,
            "fallback_route": "general",
            "routes": [
                {"name": "gpu_ops", "utterances": ["gpu shader"], "threshold": 0.5}
            ]
        }"#,
    )
    .unwrap();
    let store = embedroute_server::build_route_store_from_manifest(
        &embedder,
        manifest,
        Some(state_path.clone()),
    )
    .unwrap();
    assert_eq!(
        store.active_generation().unwrap(),
        embedroute_server::Generation(1)
    );
    assert!(
        store
            .current_router()
            .unwrap()
            .route("gpu shader")
            .unwrap()
            .matched
    );

    let del = store
        .apply(embedroute_server::RouteMutation::Delete {
            generation: embedroute_server::Generation(2),
            name: "gpu_ops".to_string(),
        })
        .unwrap();
    assert!(del.applied);
    drop(store);

    let manifest2: embedroute_server::RoutesManifest = serde_json::from_str(
        r#"{
            "generation": 1,
            "fallback_route": "general",
            "routes": [
                {"name": "gpu_ops", "utterances": ["gpu shader"], "threshold": 0.5}
            ]
        }"#,
    )
    .unwrap();
    let restarted =
        embedroute_server::build_route_store_from_manifest(&embedder, manifest2, Some(state_path))
            .unwrap();
    assert_eq!(
        restarted.active_generation().unwrap(),
        embedroute_server::Generation(2)
    );
    assert!(
        !restarted
            .current_router()
            .unwrap()
            .route("gpu shader")
            .unwrap()
            .matched
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn mutate_route_rejects_direct_writes_on_follower_replica() {
    let (router, embedder) = test_components();
    let runtime = ServerRuntime {
        replication: Some(embedroute_server::ReplicationConfig {
            control_plane_url: "http://primary.internal:8080".to_string(),
            interval: std::time::Duration::from_secs(30),
            bearer_token: None,
        }),
        ..ServerRuntime::default()
    };
    let app = build_http_router(AppState::new(router, embedder).with_runtime(runtime));

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/mutate")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"op":"delete","generation":1,"name":"billing"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::CONFLICT);
    let body: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(
        body["error"]
            .as_str()
            .is_some_and(|s| s.contains("http://primary.internal:8080"))
    );
}

#[tokio::test]
async fn admin_key_scopes_control_plane_separately_from_api_key() {
    let (router, embedder) = test_components();
    let runtime = ServerRuntime {
        api_key: Some(Arc::from("data-secret")),
        admin_key: Some(Arc::from("admin-secret")),
        ..Default::default()
    };
    let app = build_http_router(AppState::new(router, embedder).with_runtime(runtime));

    let embed_ok = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .header("authorization", "Bearer data-secret")
                .body(Body::from(r#"{"input":"gpu shader"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(embed_ok.status(), StatusCode::OK);

    let mutate_with_data_key = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/mutate")
                .header("content-type", "application/json")
                .header("authorization", "Bearer data-secret")
                .body(Body::from(
                    r#"{"op":"delete","generation":1,"name":"billing"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mutate_with_data_key.status(), StatusCode::UNAUTHORIZED);

    let log_with_data_key = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/routes/log?since_gen=0")
                .header("authorization", "Bearer data-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(log_with_data_key.status(), StatusCode::UNAUTHORIZED);

    let mutate_with_admin_key = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/mutate")
                .header("content-type", "application/json")
                .header("authorization", "Bearer admin-secret")
                .body(Body::from(
                    r#"{"op":"delete","generation":1,"name":"billing"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mutate_with_admin_key.status(), StatusCode::NOT_IMPLEMENTED);
}

#[tokio::test]
async fn vllm_gateway_proxies_caches_per_tenant_and_exposes_metrics() {
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hits_srv = hits.clone();
    let mock_app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let hits = hits_srv.clone();
            async move {
                let n = hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                axum::Json(serde_json::json!({
                    "id": format!("mock-{n}"),
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": format!("reply-{n}")}, "finish_reason": "stop"}]
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = listener.local_addr().unwrap();
    let mock_task = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_app).await;
    });

    let mut upstreams = std::collections::HashMap::new();
    upstreams.insert(
        "vllm".to_string(),
        embedroute_server::gateway::UpstreamSpec {
            base_url: format!("http://{mock_addr}"),
            model: Some("mock-vllm".to_string()),
            api_key_env: None,
            timeout_ms: 5_000,
            failure_threshold: 2,
            cooldown_ms: 1_000,
            fallback_upstream: None,
        },
    );
    let gw = Arc::new(
        embedroute_server::gateway::UpstreamGateway::new(
            embedroute_server::gateway::UpstreamsConfig {
                default_upstream: Some("vllm".to_string()),
                response_cache_capacity: 16,
                response_cache_threshold: 0.95,
                upstreams,
                routes: std::collections::HashMap::new(),
            },
        )
        .unwrap(),
    );

    let (router, embedder) = test_components();
    let runtime = ServerRuntime {
        gateway: Some(gw),
        ..Default::default()
    };
    let app = build_http_router(AppState::new(router, embedder).with_runtime(runtime));

    let body = r#"{"messages":[{"role":"user","content":"gpu shader question"}]}"#;
    let r1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-tenant-id", "tenant-a")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(r1.headers().get("x-embedroute-cache").unwrap(), "miss");
    assert_eq!(r1.headers().get("x-embedroute-upstream").unwrap(), "vllm");

    let r2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-tenant-id", "tenant-a")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(r2.headers().get("x-embedroute-cache").unwrap(), "exact_hit");
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);

    let r3 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-tenant-id", "tenant-b")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    assert_eq!(r3.headers().get("x-embedroute-cache").unwrap(), "miss");
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 2);

    let up_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/gateway/upstreams")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(up_res.status(), StatusCode::OK);

    let metrics_res = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let metrics_text = String::from_utf8(
        axum::body::to_bytes(metrics_res.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_text.contains("embedroute_http_request_duration_ms_bucket"));
    assert!(metrics_text.contains("embedroute_gateway_requests_total 3"));
    assert!(metrics_text.contains("embedroute_gateway_cache_hits_total 1"));

    mock_task.abort();
}

#[tokio::test]
async fn multi_tenant_registry_and_ha_lease_guard_work() {
    let dir = std::env::temp_dir().join(format!("embedroute_ha_http_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let lease_path = dir.join("lease.json");
    let leader = embedroute_server::ha::FileLeaseElector::new(
        lease_path.clone(),
        "node-leader".to_string(),
        10_000,
    );
    assert_eq!(leader.refresh().unwrap().role, "leader");
    let standby = Arc::new(embedroute_server::ha::LeaseElector::File(
        embedroute_server::ha::FileLeaseElector::new(
            lease_path,
            "node-standby".to_string(),
            10_000,
        ),
    ));

    let tenants = Arc::new(
        embedroute_server::tenant::TenantRegistry::from_specs(vec![
            embedroute_server::tenant::TenantSpec {
                id: "acme".to_string(),
                key_sha256: embedroute_server::tenant::sha256_hex(b"acme-secret"),
                rps: Some(1.0),
                admin: false,
            },
            embedroute_server::tenant::TenantSpec {
                id: "ops".to_string(),
                key_sha256: embedroute_server::tenant::sha256_hex(b"ops-secret"),
                rps: None,
                admin: true,
            },
        ])
        .unwrap(),
    );

    let (router, embedder) = test_components();
    let runtime = ServerRuntime {
        tenants: Some(tenants),
        ha_lease: Some(standby),
        ..Default::default()
    };
    let app = build_http_router(AppState::new(router, embedder).with_runtime(runtime));

    let ok_req = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .header("authorization", "Bearer acme-secret")
                .body(Body::from(r#"{"input":"gpu shader"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_req.status(), StatusCode::OK);

    let limited = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/route")
                .header("content-type", "application/json")
                .header("authorization", "Bearer acme-secret")
                .body(Body::from(r#"{"input":"gpu shader"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(limited.status(), StatusCode::TOO_MANY_REQUESTS);

    let forbidden = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/mutate")
                .header("content-type", "application/json")
                .header("authorization", "Bearer acme-secret")
                .body(Body::from(
                    r#"{"op":"delete","generation":1,"name":"billing"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);

    let standby_blocked = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/routes/mutate")
                .header("content-type", "application/json")
                .header("authorization", "Bearer ops-secret")
                .body(Body::from(
                    r#"{"op":"delete","generation":1,"name":"billing"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(standby_blocked.status(), StatusCode::CONFLICT);

    let ha_res = app
        .oneshot(
            Request::builder()
                .uri("/v1/ha/status")
                .header("authorization", "Bearer ops-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let ha_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(ha_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(ha_json["role"], "standby");
    assert_eq!(ha_json["lease_holder"], "node-leader");
    assert_eq!(ha_json["leader_epoch"], 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn phase1_security_guards_studio_metrics_body_limit_and_path_traversal() {
    let dir = std::env::temp_dir().join(format!("embedroute_phase1_guards_{}", std::process::id()));
    let models_dir = dir.join("models");
    let outside_dir = dir.join("outside");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&models_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();
    let outside_model = outside_dir.join("evil.safetensors");
    std::fs::write(&outside_model, b"dummy").unwrap();

    let (router, embedder) = test_components();
    let runtime = ServerRuntime {
        api_key: Some(Arc::from("client-key")),
        admin_key: Some(Arc::from("admin-key")),
        enable_studio: false,
        metrics_protect: true,
        max_body_bytes: 1024,
        allowed_model_roots: Arc::new(vec![std::fs::canonicalize(&models_dir).unwrap()]),
        ..Default::default()
    };
    let app = build_http_router(AppState::new(router, embedder).with_runtime(runtime));

    // Studio routes return 403 when enable_studio is false.
    let studio_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/studio/catalog")
                .header("authorization", "Bearer admin-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(studio_res.status(), StatusCode::FORBIDDEN);

    // /metrics requires bearer auth when metrics_protect is true.
    let metrics_unauth = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(metrics_unauth.status(), StatusCode::UNAUTHORIZED);

    let metrics_auth = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header("authorization", "Bearer admin-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(metrics_auth.status(), StatusCode::OK);
    let metrics_body = String::from_utf8(
        axum::body::to_bytes(metrics_auth.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_body.contains("embedroute_gpu_healthy 1"));
    assert!(metrics_body.contains("embedroute_gpu_errors_total 0"));
    assert!(metrics_body.contains("embedroute_batcher_queue_depth 0"));
    assert!(metrics_body.contains("embedroute_batcher_rejected_total 0"));

    // /v1/models/load rejects paths outside allowed_model_roots.
    let traversal = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/models/load")
                .header("content-type", "application/json")
                .header("authorization", "Bearer admin-key")
                .body(Body::from(
                    serde_json::json!({
                        "id": "escape",
                        "model_path": outside_model
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(traversal.status(), StatusCode::FORBIDDEN);

    // /v1/embeddings enforces max_body_bytes.
    let big_input = "a".repeat(2048);
    let too_large = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .header("authorization", "Bearer client-key")
                .body(Body::from(
                    serde_json::json!({ "input": big_input }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(too_large.status(), StatusCode::PAYLOAD_TOO_LARGE);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn tei_aliases_and_decisions_adapter_work_and_respect_auth() {
    let (router, embedder) = test_components();
    let runtime = ServerRuntime {
        api_key: Some(Arc::from("client-key")),
        ..Default::default()
    };
    let app = build_http_router(AppState::new(router, embedder).with_runtime(runtime));

    // /embed requires auth when api_key is set.
    let unauth = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/embed")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"inputs":["hello"]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // /embed returns bare float[][]
    let embed_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/embed")
                .header("content-type", "application/json")
                .header("authorization", "Bearer client-key")
                .body(Body::from(r#"{"inputs":["gpu shader","billing"]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(embed_res.status(), StatusCode::OK);
    let embed_json: Vec<Vec<f32>> = serde_json::from_slice(
        &axum::body::to_bytes(embed_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(embed_json.len(), 2);
    assert!(!embed_json[0].is_empty());

    // /rerank returns [{index, score}]
    let rerank_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/rerank")
                .header("content-type", "application/json")
                .header("authorization", "Bearer client-key")
                .body(Body::from(
                    r#"{"query":"gpu shader","texts":["reset billing","vulkan shader"]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rerank_res.status(), StatusCode::OK);
    let rerank_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(rerank_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(rerank_json.as_array().unwrap().len(), 2);
    assert!(rerank_json[0].get("score").is_some());

    // /v1/decisions returns {name, matched, score, cache_hit, latency_ms}
    let dec_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/decisions")
                .header("content-type", "application/json")
                .header("authorization", "Bearer client-key")
                .body(Body::from(r#"{"input":"reset billing"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(dec_res.status(), StatusCode::OK);
    let dec_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(dec_res.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(dec_json.get("matched").is_some());
    assert!(dec_json.get("score").is_some());
}

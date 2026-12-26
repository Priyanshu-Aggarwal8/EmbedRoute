use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use embedroute_core::{
    AnyTokenizer, ModelConfig, ModelWeights, ModernBertConfig, ModernBertWeights, PoolingStrategy,
    SamplingParams, Tokenizer, max_abs_diff,
};
use embedroute_gpu::{GpuCausalDecoder, GpuContext, WeightPrecision};
use embedroute_router::{RouteDefinition, RouterConfig, SemanticRouter};
use embedroute_server::ModelRegistry;
use embedroute_server::backend::BertEmbedder;
use embedroute_server::http::{
    AppState, ChatCompletionsResponse, RerankResponse, build_http_router,
};
use safetensors::tensor::{Dtype, TensorView, serialize};
use tower::ServiceExt;

fn serialize_f32_map(raw: Vec<(String, Vec<usize>, Vec<f32>)>) -> Vec<u8> {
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

fn synthetic_qwen2_gqa_bytes(cfg: &ModernBertConfig) -> Vec<u8> {
    let h = cfg.hidden_size;
    let kv_h = cfg.effective_kv_heads() * (h / cfg.num_attention_heads);
    let inter = cfg.intermediate_size;
    let make = |name: String, shape: Vec<usize>, bias: f32| {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i % 19) as f32) - 9.0) * 0.015 + bias)
            .collect();
        (name, shape, vals)
    };

    let mut raw = vec![
        make(
            "model.embed_tokens.weight".to_string(),
            vec![cfg.vocab_size, h],
            0.01,
        ),
        ("model.norm.weight".to_string(), vec![h], vec![1.0; h]),
    ];

    for i in 0..cfg.num_hidden_layers {
        raw.push((
            format!("model.layers.{i}.input_layernorm.weight"),
            vec![h],
            vec![1.0; h],
        ));
        raw.push(make(
            format!("model.layers.{i}.self_attn.q_proj.weight"),
            vec![h, h],
            0.01,
        ));
        raw.push((
            format!("model.layers.{i}.self_attn.q_proj.bias"),
            vec![h],
            vec![0.01; h],
        ));
        raw.push(make(
            format!("model.layers.{i}.self_attn.k_proj.weight"),
            vec![kv_h, h],
            -0.01,
        ));
        raw.push((
            format!("model.layers.{i}.self_attn.k_proj.bias"),
            vec![kv_h],
            vec![0.0; kv_h],
        ));
        raw.push(make(
            format!("model.layers.{i}.self_attn.v_proj.weight"),
            vec![kv_h, h],
            0.02,
        ));
        raw.push((
            format!("model.layers.{i}.self_attn.v_proj.bias"),
            vec![kv_h],
            vec![0.0; kv_h],
        ));
        raw.push(make(
            format!("model.layers.{i}.self_attn.o_proj.weight"),
            vec![h, h],
            0.01,
        ));
        raw.push((
            format!("model.layers.{i}.post_attention_layernorm.weight"),
            vec![h],
            vec![1.0; h],
        ));
        raw.push(make(
            format!("model.layers.{i}.mlp.gate_proj.weight"),
            vec![inter, h],
            0.02,
        ));
        raw.push(make(
            format!("model.layers.{i}.mlp.up_proj.weight"),
            vec![inter, h],
            -0.01,
        ));
        raw.push(make(
            format!("model.layers.{i}.mlp.down_proj.weight"),
            vec![h, inter],
            0.01,
        ));
    }

    serialize_f32_map(raw)
}

#[tokio::test]
async fn qwen2_gqa_i4_tied_embeddings_and_chat_completions_sse_e2e() {
    let hf_cfg_json = r#"{
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "vocab_size": 32,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 128,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": true
    }"#;
    let parsed_cfg = ModelConfig::from_hf_config_str(hf_cfg_json, None).unwrap();
    let cfg = match parsed_cfg {
        ModelConfig::ModernBert(c) => {
            assert!(c.is_causal);
            assert_eq!(c.num_kv_heads, 2);
            assert_eq!(c.pooling, PoolingStrategy::LastToken);
            c
        }
        _ => panic!("expected causal ModernBertConfig for qwen2"),
    };

    let safetensors_bytes = synthetic_qwen2_gqa_bytes(&cfg);
    let weights =
        ModernBertWeights::from_safetensors_bytes(&safetensors_bytes, cfg.clone()).unwrap();
    assert!(weights.lm_head_w.is_none());

    let tok_json = serde_json::json!({
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "vocab": {
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 2,
                "[SEP]": 3,
                "system": 4,
                "user": 5,
                "route": 6,
                "gpu": 7,
                "vulkan": 8,
                "metal": 9,
                "shader": 10,
                "kernel": 11,
                "paged": 12,
                "cache": 13,
                "hello": 14,
                "world": 15,
                "billing": 16,
                "support": 17,
                "help": 18,
                "me": 19,
                "optimize": 20,
                "latency": 21,
                "batch": 22,
                "tokens": 23,
                "rust": 24,
                "wgpu": 25,
                "alpha": 26,
                "beta": 27,
                "gamma": 28,
                "delta": 29,
                "end": 30,
                "stop": 31
            }
        }
    })
    .to_string();
    let tokenizer = Arc::new(AnyTokenizer::from_tokenizer_json_str(&tok_json).unwrap());

    let chat_embedder = Arc::new(
        BertEmbedder::from_model_weights(
            ModelWeights::ModernBert(Box::new(weights)),
            tokenizer,
            128,
            "qwen2-0.5b-synthetic-i4",
            WeightPrecision::I4Packed,
            false,
        )
        .unwrap(),
    );
    assert!(chat_embedder.supports_chat());

    let routes = vec![RouteDefinition {
        name: "gpu_compute".to_string(),
        utterances: vec!["vulkan metal shader".to_string()],
        threshold: 0.5,
    }];
    let router = Arc::new(
        SemanticRouter::new(chat_embedder.clone(), routes, RouterConfig::default()).unwrap(),
    );
    let registry = ModelRegistry::new(chat_embedder.clone());
    let app = build_http_router(AppState::new(router, chat_embedder).with_registry(registry));

    for prompt in [
        "system user route gpu vulkan metal shader kernel paged cache hello world billing support help me",
        "system user optimize latency batch tokens rust wgpu alpha beta gamma delta end stop gpu kernel",
        "system user route gpu vulkan metal shader kernel paged cache hello world optimize latency rust wgpu",
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "qwen2-0.5b-synthetic-i4",
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 4,
                            "temperature": 0.0
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let parsed: ChatCompletionsResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(parsed.object, "chat.completion");
        assert_eq!(parsed.usage.completion_tokens, 4);
    }

    let sse_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "qwen2-0.5b-synthetic-i4",
                        "messages": [{"role": "user", "content": "route gpu vulkan shader"}],
                        "max_tokens": 3,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_text = String::from_utf8(
        axum::body::to_bytes(sse_resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(sse_text.contains("chat.completion.chunk"));
    assert!(sse_text.contains("data: [DONE]"));
}

#[tokio::test]
async fn continuous_scheduler_concurrent_chat_and_json_response_format_work() {
    let cfg = ModernBertConfig {
        vocab_size: 32,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 128,
        max_seq_len: 128,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::LastToken,
        is_causal: true,
    };
    let safetensors_bytes = synthetic_qwen2_gqa_bytes(&cfg);
    let weights = ModernBertWeights::from_safetensors_bytes(&safetensors_bytes, cfg).unwrap();

    let tok_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": {
                "<|endoftext|>": 0,
                "user": 1,
                "hello": 2,
                "gpu": 3,
                "vulkan": 4,
                "{": 5,
                "\"k\"": 6,
                ":true}": 7,
                "bad": 8,
                "alpha": 9
            },
            "merges": []
        }
    })
    .to_string();
    let tokenizer = Arc::new(AnyTokenizer::from_tokenizer_json_str(&tok_json).unwrap());

    let chat_embedder = Arc::new(
        BertEmbedder::from_model_weights(
            ModelWeights::ModernBert(Box::new(weights)),
            tokenizer,
            64,
            "qwen2-json-test",
            WeightPrecision::F32,
            false,
        )
        .unwrap(),
    );

    let batch_out = chat_embedder
        .generate_chat_batch(
            &["hello gpu", "vulkan hello"],
            SamplingParams {
                max_tokens: 3,
                seed: 1,
                ..SamplingParams::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(batch_out.len(), 2);

    let routes = vec![RouteDefinition {
        name: "gpu".to_string(),
        utterances: vec!["vulkan".to_string()],
        threshold: 0.5,
    }];
    let router = Arc::new(
        SemanticRouter::new(chat_embedder.clone(), routes, RouterConfig::default()).unwrap(),
    );
    let registry = ModelRegistry::new(chat_embedder.clone());
    let app = build_http_router(AppState::new(router, chat_embedder).with_registry(registry));

    let (r1, r2, r_json) = tokio::join!(
        app.clone().oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "qwen2-json-test",
                        "messages": [{"role": "user", "content": "hello gpu"}],
                        "max_tokens": 3,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        ),
        app.clone().oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "qwen2-json-test",
                        "messages": [{"role": "user", "content": "vulkan hello"}],
                        "max_tokens": 3,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        ),
        app.oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "qwen2-json-test",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 6,
                        "temperature": 0.0,
                        "response_format": {"type": "json_object"}
                    })
                    .to_string(),
                ))
                .unwrap(),
        ),
    );
    assert_eq!(r1.as_ref().unwrap().status(), StatusCode::OK);
    assert_eq!(r2.as_ref().unwrap().status(), StatusCode::OK);
    let json_resp = r_json.unwrap();
    assert_eq!(json_resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(json_resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let parsed: ChatCompletionsResponse = serde_json::from_slice(&body).unwrap();
    let content = &parsed.choices[0].message.content;
    assert!(
        content.starts_with('{'),
        "expected JSON start, got {content}"
    );
    let _: serde_json::Value =
        serde_json::from_str(content).expect("json_object response should parse as valid JSON");
}

#[tokio::test]
async fn colbert_maxsim_rerank_speculative_and_pipeline_e2e() {
    let cfg = ModernBertConfig {
        vocab_size: 32,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 128,
        max_seq_len: 64,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::LastToken,
        is_causal: true,
    };
    let weights =
        ModernBertWeights::from_safetensors_bytes(&synthetic_qwen2_gqa_bytes(&cfg), cfg).unwrap();
    let tok_json = serde_json::json!({
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "vocab": {
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 2,
                "[SEP]": 3,
                "vulkan": 4,
                "shader": 5,
                "baking": 6,
                "cake": 7,
                "compute": 8,
                "gpu": 9
            }
        }
    })
    .to_string();
    let tok = Arc::new(AnyTokenizer::from_tokenizer_json_str(&tok_json).unwrap());

    let spec_embedder = Arc::new(
        BertEmbedder::from_model_weights(
            ModelWeights::ModernBert(Box::new(weights.clone())),
            tok.clone(),
            64,
            "qwen2-spec",
            WeightPrecision::F32,
            false,
        )
        .unwrap()
        .with_draft_weights(&weights, 3, WeightPrecision::F32)
        .unwrap(),
    );

    let pipe_embedder = Arc::new(
        BertEmbedder::from_model_weights(
            ModelWeights::ModernBert(Box::new(weights.clone())),
            tok,
            64,
            "qwen2-pipe",
            WeightPrecision::F32,
            false,
        )
        .unwrap()
        .with_pipeline_adapters(&weights, WeightPrecision::F32, &["0", "0"])
        .unwrap(),
    );

    let routes = vec![RouteDefinition {
        name: "gpu".to_string(),
        utterances: vec!["vulkan shader".to_string()],
        threshold: 0.5,
    }];
    let router = Arc::new(
        SemanticRouter::new(spec_embedder.clone(), routes, RouterConfig::default()).unwrap(),
    );
    let registry = ModelRegistry::new(spec_embedder.clone());
    registry.register("qwen2-pipe", pipe_embedder).unwrap();
    let app = build_http_router(AppState::new(router, spec_embedder).with_registry(registry));

    let maxsim_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "qwen2-spec",
                        "query": "vulkan shader",
                        "documents": ["baking cake", "vulkan compute gpu"],
                        "strategy": "maxsim"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(maxsim_resp.status(), StatusCode::OK);
    let maxsim_body: RerankResponse = serde_json::from_slice(
        &axum::body::to_bytes(maxsim_resp.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(maxsim_body.results.len(), 2);
    assert_eq!(maxsim_body.results[0].index, 1);

    let bad_strategy = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "qwen2-spec",
                        "query": "vulkan shader",
                        "documents": ["vulkan compute gpu"],
                        "strategy": "unknown"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_strategy.status(), StatusCode::BAD_REQUEST);

    let spec_chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "qwen2-spec",
                        "messages": [{"role": "user", "content": "vulkan gpu"}],
                        "max_tokens": 4,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(spec_chat.status(), StatusCode::OK);

    let pipe_chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "qwen2-pipe",
                        "messages": [{"role": "user", "content": "vulkan gpu"}],
                        "max_tokens": 4,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(pipe_chat.status(), StatusCode::OK);
    let spec_parsed: ChatCompletionsResponse = serde_json::from_slice(
        &axum::body::to_bytes(spec_chat.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    let pipe_parsed: ChatCompletionsResponse = serde_json::from_slice(
        &axum::body::to_bytes(pipe_chat.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        spec_parsed.choices[0].message.content,
        pipe_parsed.choices[0].message.content
    );

    let sampled_chat = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "qwen2-pipe",
                        "messages": [{"role": "user", "content": "vulkan gpu"}],
                        "max_tokens": 5,
                        "temperature": 0.8,
                        "top_k": 4,
                        "top_p": 0.9,
                        "repetition_penalty": 1.2,
                        "seed": 123,
                        "stop": [" "]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sampled_chat.status(), StatusCode::OK);
    let sampled_parsed: ChatCompletionsResponse = serde_json::from_slice(
        &axum::body::to_bytes(sampled_chat.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(!sampled_parsed.choices[0].message.content.contains(' '));
}

#[test]
#[ignore = "requires downloaded models/Qwen2.5-0.5B-Instruct checkpoint"]
fn real_qwen2_gqa_causal_decode_matches_cpu_golden() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("models/Qwen2.5-0.5B-Instruct");
    let model_path = dir.join("model.safetensors");
    let config_path = dir.join("config.json");
    let tok_path = dir.join("tokenizer.json");

    let cfg = match ModelConfig::from_hf_config_file(&config_path, Some(PoolingStrategy::LastToken))
        .expect("parse qwen2 config.json")
    {
        ModelConfig::ModernBert(c) => c,
        other => panic!("expected ModernBert causal config, got {:?}", other),
    };
    let weights = ModernBertWeights::from_safetensors_file(&model_path, cfg).expect("load weights");
    let tokenizer = AnyTokenizer::from_file(&tok_path).expect("load tokenizer");

    let precision = match std::env::var("EMBEDROUTE_PRECISION")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "" | "f32" => WeightPrecision::F32,
        "f16" | "f16_packed" => WeightPrecision::F16Packed,
        "f16_hw" | "hw_f16" | "f16_auto" => WeightPrecision::F16Auto,
        "i8" | "i8_packed" => WeightPrecision::I8Packed,
        "i4" | "i4_packed" => WeightPrecision::I4Packed,
        "q4_k" | "q4k" => WeightPrecision::Q4K,
        other => panic!("unsupported EMBEDROUTE_PRECISION='{other}'"),
    };
    let tol = match precision {
        WeightPrecision::F32 => 1e-2,
        WeightPrecision::F16Packed | WeightPrecision::F16Auto => 0.15,
        WeightPrecision::I8Packed => 4.0,
        WeightPrecision::I4Packed | WeightPrecision::Q4K => 15.0,
    };

    let ctx = GpuContext::new().expect("gpu adapter");
    let decoder = GpuCausalDecoder::from_weights_with_context(&ctx, &weights, precision, 512)
        .expect("gpu causal decoder");

    let batch = tokenizer.encode("The capital of France is", 128);
    let cpu_logits = weights.next_token_logits_cpu(&batch.input_ids).unwrap();
    let gpu_logits = decoder
        .next_token_logits_gpu(&ctx, &batch.input_ids)
        .unwrap();
    let diff = max_abs_diff(&cpu_logits, &gpu_logits).unwrap();
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (a, b) in cpu_logits.iter().zip(gpu_logits.iter()) {
        let (af, bf) = (*a as f64, *b as f64);
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    let cosine = dot / (na.sqrt() * nb.sqrt());
    let argmax = |xs: &[f32]| {
        xs.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, v)| (i, *v))
            .unwrap()
    };
    let cpu_top = argmax(&cpu_logits);
    let gpu_top = argmax(&gpu_logits);
    eprintln!(
        "qwen2 precision={precision:?} logits max_abs_diff={diff:.6} cosine={cosine:.6} cpu_top={cpu_top:?} gpu_top={gpu_top:?}"
    );
    assert!(diff <= tol, "qwen2 logits max_abs_diff={diff} > tol={tol}");

    let sampling = SamplingParams {
        max_tokens: 4,
        seed: 1,
        ..SamplingParams::default()
    };
    let gpu_ids = decoder
        .generate(&ctx, &batch.input_ids, sampling, None)
        .unwrap();
    let cpu_ids = weights
        .generate_cpu(&batch.input_ids, sampling, None)
        .unwrap();
    eprintln!(
        "qwen2 precision={precision:?} cpu_ids={cpu_ids:?} cpu_text={:?} gpu_ids={gpu_ids:?} gpu_text={:?}",
        tokenizer.decode(&cpu_ids),
        tokenizer.decode(&gpu_ids)
    );
    if matches!(
        precision,
        WeightPrecision::F32 | WeightPrecision::F16Packed | WeightPrecision::F16Auto
    ) {
        assert_eq!(cpu_ids, gpu_ids);
    } else {
        assert_eq!(gpu_ids.len(), cpu_ids.len());
    }
}

use std::path::PathBuf;
use std::sync::Arc;

use embedroute_core::{BertConfig, BertWeights, Tokenizer, WordPieceTokenizer, max_abs_diff};
use embedroute_gpu::{GpuBertModel, GpuContext, WeightPrecision};
use embedroute_router::{RouterConfig, SemanticRouter};
use embedroute_server::RoutesManifest;
use embedroute_server::backend::BertEmbedder;

#[test]
#[ignore = "requires downloaded models/bge-small-en-v1.5 checkpoint"]
fn real_bge_small_en_v1_5_matches_cpu_golden_and_routes_accurately() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_path = root.join("models/bge-small-en-v1.5/model.safetensors");
    let vocab_path = root.join("models/bge-small-en-v1.5/vocab.txt");
    let routes_path = root.join("examples/routes.json");

    let cfg = BertConfig::bge_small_en_v1_5();
    let weights =
        BertWeights::from_safetensors_file(&model_path, cfg).expect("load model.safetensors");
    let tokenizer =
        Arc::new(WordPieceTokenizer::from_vocab_file(&vocab_path).expect("load vocab.txt"));

    let ctx = GpuContext::new().expect("gpu adapter");
    let gpu_model = GpuBertModel::from_weights(&ctx, &weights).expect("upload weights");

    let queries = [
        "How do I update my credit card payment method?",
        "Optimize WGSL workgroup shared memory in Vulkan",
        "Rotate my API token and reset two-factor login",
    ];

    for query in queries {
        let batch = tokenizer.encode(query, 128);
        let cpu_emb = weights
            .forward_cpu(&batch.input_ids, &batch.attention_mask)
            .expect("cpu forward");
        let gpu_emb = gpu_model
            .forward(&ctx, &batch.input_ids, &batch.attention_mask)
            .expect("gpu forward");

        let diff = max_abs_diff(&cpu_emb, &gpu_emb).expect("same dim");
        assert!(
            diff <= 1e-4,
            "query={query:?}: max_abs_diff={diff} exceeded 1e-4"
        );
    }

    let manifest_bytes = std::fs::read(&routes_path).expect("read routes.json");
    let manifest: RoutesManifest = serde_json::from_slice(&manifest_bytes).expect("parse routes");
    let embedder = Arc::new(
        BertEmbedder::from_weights(
            weights.clone(),
            tokenizer.clone(),
            128,
            "BAAI/bge-small-en-v1.5",
            false,
        )
        .expect("init backend"),
    );
    let router = SemanticRouter::new(
        embedder,
        manifest.routes,
        RouterConfig {
            fallback_route: manifest
                .fallback_route
                .unwrap_or_else(|| "general".to_string()),
            exact_cache_capacity: 64,
            normalize_cache_keys: true,
            ..Default::default()
        },
    )
    .expect("build router");

    let billing = router
        .route("Where can I download my monthly invoice receipt?")
        .unwrap();
    assert!(billing.matched);
    assert_eq!(billing.route, "billing");

    let gpu = router
        .route("How does Naga validate WGSL compute shaders?")
        .unwrap();
    assert!(gpu.matched);
    assert_eq!(gpu.route, "gpu_compute");

    let auth = router
        .route("My password reset link expired and 2FA failed")
        .unwrap();
    assert!(auth.matched);
    assert_eq!(auth.route, "auth_security");

    let unrelated = router
        .route("Bake chocolate chip cookies at 350 degrees")
        .unwrap();
    assert!(!unrelated.matched);
    assert_eq!(unrelated.route, "general");

    let f32_model = GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F32)
        .expect("upload f32 weights");
    let f16_model =
        GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F16Packed)
            .expect("upload f16 packed weights");
    assert!(f16_model.weight_bytes() < f32_model.weight_bytes());

    let batch = tokenizer.encode("Compile WGSL compute shaders for Vulkan", 128);
    let f32_emb = f32_model
        .forward(&ctx, &batch.input_ids, &batch.attention_mask)
        .unwrap();
    let f16_emb = f16_model
        .forward(&ctx, &batch.input_ids, &batch.attention_mask)
        .unwrap();
    let cos_sim: f32 = f32_emb.iter().zip(f16_emb.iter()).map(|(a, b)| a * b).sum();
    assert!(
        cos_sim > 0.999,
        "real bge-small F16Packed cosine similarity {cos_sim} fell below 0.999"
    );
}

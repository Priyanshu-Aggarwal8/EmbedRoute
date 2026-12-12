use std::path::PathBuf;
use std::sync::Arc;

use embedroute_core::{
    AnyTokenizer, ModelConfig, NomicConfig, NomicWeights, PoolingStrategy, Tokenizer, max_abs_diff,
};
use embedroute_gpu::{GpuContext, GpuNomicModel, WeightPrecision};
use embedroute_router::{RouterConfig, SemanticRouter};
use embedroute_server::RoutesManifest;
use embedroute_server::backend::BertEmbedder;

#[test]
#[ignore = "requires downloaded models/nomic-embed-text-v1.5 checkpoint"]
fn real_nomic_embed_text_v1_5_matches_cpu_golden_and_routes_accurately() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_dir = root.join("models/nomic-embed-text-v1.5");
    let model_path = model_dir.join("model.safetensors");
    let routes_path = root.join("examples/routes.json");

    let cfg = if model_dir.join("config.json").is_file() {
        match ModelConfig::from_hf_config_file(
            model_dir.join("config.json"),
            Some(PoolingStrategy::Mean),
        )
        .expect("parse nomic config.json")
        {
            ModelConfig::Nomic(nc) => nc,
            ModelConfig::Bert(_) | ModelConfig::ModernBert(_) => {
                panic!("expected nomic_bert config")
            }
        }
    } else {
        NomicConfig::nomic_embed_text_v1_5()
    };

    let tok_path = if model_dir.join("tokenizer.json").is_file() {
        model_dir.join("tokenizer.json")
    } else {
        model_dir.join("vocab.txt")
    };
    let tokenizer = Arc::new(AnyTokenizer::from_file(&tok_path).expect("load tokenizer"));
    let weights =
        NomicWeights::from_safetensors_file(&model_path, cfg).expect("load model.safetensors");

    let ctx = GpuContext::new().expect("gpu adapter");
    let f32_model = GpuNomicModel::from_weights(&ctx, &weights).expect("upload f32 weights");
    let f16_model =
        GpuNomicModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F16Packed)
            .expect("upload f16 weights");
    let i8_model =
        GpuNomicModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::I8Packed)
            .expect("upload i8 weights");

    let batch = tokenizer.encode("search_query: optimize Vulkan compute shaders", 128);
    let cpu_emb = weights
        .forward_cpu(&batch.input_ids, &batch.attention_mask)
        .expect("cpu nomic");
    let f32_emb = f32_model
        .forward(&ctx, &batch.input_ids, &batch.attention_mask)
        .expect("gpu f32 nomic");
    let diff = max_abs_diff(&cpu_emb, &f32_emb).unwrap();
    assert!(diff <= 1e-4, "nomic cpu-vs-gpu diff={diff}");

    let f16_emb = f16_model
        .forward(&ctx, &batch.input_ids, &batch.attention_mask)
        .expect("gpu f16 nomic");
    let cos: f32 = cpu_emb.iter().zip(f16_emb.iter()).map(|(a, b)| a * b).sum();
    assert!(cos > 0.999, "nomic f16 cos={cos}");

    let i8_emb = i8_model
        .forward(&ctx, &batch.input_ids, &batch.attention_mask)
        .expect("gpu i8 nomic");
    let i8_cos: f32 = cpu_emb.iter().zip(i8_emb.iter()).map(|(a, b)| a * b).sum();
    assert!(i8_cos > 0.99, "nomic i8 cos={i8_cos}");

    let manifest_bytes = std::fs::read(&routes_path).expect("read routes.json");
    let manifest: RoutesManifest = serde_json::from_slice(&manifest_bytes).expect("parse routes");
    let embedder = Arc::new(
        BertEmbedder::from_nomic_weights(
            weights,
            tokenizer,
            128,
            "nomic-embed-text-v1.5",
            WeightPrecision::F16Packed,
            false,
        )
        .expect("init nomic backend"),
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

    let gpu = router
        .route_with_top_k("Compile WGSL compute shaders for Vulkan", 3)
        .unwrap();
    assert!(gpu.matched);
    assert_eq!(gpu.route, "gpu_compute");
    assert_eq!(gpu.top_k.len(), 3);
}

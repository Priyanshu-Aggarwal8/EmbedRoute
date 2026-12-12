use std::path::PathBuf;
use std::sync::Arc;

use embedroute_core::{
    AnyTokenizer, ModelConfig, ModelWeights, PoolingStrategy, RerankHead, Tokenizer,
};
use embedroute_server::backend::BertEmbedder;

#[test]
#[ignore = "requires downloaded models/bge-reranker-base checkpoint"]
fn real_bge_reranker_ranks_relevant_document_highest_and_matches_cpu_golden() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("models/bge-reranker-base");
    let model_path = dir.join("model.safetensors");
    let config_path = dir.join("config.json");
    let tok_path = if dir.join("tokenizer.json").is_file() {
        dir.join("tokenizer.json")
    } else {
        dir.join("vocab.txt")
    };

    let cfg =
        ModelConfig::from_hf_config_file(&config_path, Some(PoolingStrategy::Cls)).expect("config");
    let (hidden_size, max_pos) = match &cfg {
        ModelConfig::Bert(b) => (b.hidden_size, b.max_position_embeddings),
        _ => panic!("expected bert/roberta config for bge-reranker-base"),
    };
    let head = RerankHead::from_safetensors_file(&model_path, hidden_size)
        .expect("read head")
        .expect("classifier head present");
    let weights = ModelWeights::from_safetensors_file(&model_path, cfg).expect("load weights");
    let tokenizer = Arc::new(AnyTokenizer::from_file(&tok_path).expect("load tokenizer"));

    let cpu = BertEmbedder::from_model_weights(
        weights.clone(),
        tokenizer.clone(),
        max_pos.min(512),
        "BAAI/bge-reranker-base",
        embedroute_gpu::WeightPrecision::F32,
        true,
    )
    .expect("cpu reranker")
    .with_rerank_head(head.clone());

    let gpu = BertEmbedder::from_model_weights(
        weights,
        tokenizer.clone(),
        max_pos.min(512),
        "BAAI/bge-reranker-base",
        embedroute_gpu::WeightPrecision::F32,
        false,
    )
    .expect("gpu reranker")
    .with_rerank_head(head);

    let query = "What is PagedAttention in LLM serving?";
    let docs = vec![
        "Chocolate cake recipes require preheating the oven to 350 degrees.".to_string(),
        "PagedAttention manages attention key and value tensors in non-contiguous memory pages."
            .to_string(),
    ];

    let cpu_ranked = cpu.rerank(query, &docs, None).expect("cpu rerank");
    let gpu_ranked = gpu.rerank(query, &docs, None).expect("gpu rerank");
    assert_eq!(cpu_ranked[0].0, 1);
    assert_eq!(gpu_ranked[0].0, 1);
    assert!(gpu_ranked[0].1 > gpu_ranked[1].1);
    assert!((cpu_ranked[0].1 - gpu_ranked[0].1).abs() <= 1e-4);

    let pair = tokenizer.encode_pair(query, &docs[1], 128);
    assert!(!pair.input_ids.is_empty());
}

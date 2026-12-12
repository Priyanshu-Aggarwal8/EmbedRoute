use std::collections::HashMap;
use std::hint::black_box;
use std::sync::Arc;

use criterion::{Criterion, criterion_group, criterion_main};
use embedroute_core::{
    BertConfig, BertWeights, PoolingStrategy, Tensor, matmul_cpu, multi_head_attention_cpu,
    vec_add_cpu,
};
use embedroute_gpu::{
    GpuBertModel, GpuContext, GpuCosineScorer, WeightPrecision, attention_gpu, matmul_gpu,
};
use embedroute_router::{RouteDefinition, RouterConfig, RouterError, SemanticRouter, TextEmbedder};
use safetensors::tensor::{Dtype, TensorView, serialize};

struct BenchEmbedder {
    dim: usize,
}

impl TextEmbedder for BenchEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
        let mut out = vec![0.0_f32; self.dim];
        for (i, b) in text.bytes().enumerate() {
            out[i % self.dim] += f32::from(b);
        }
        Ok(out)
    }
}

fn bench_safetensors(config: &BertConfig) -> Vec<u8> {
    let mut raw: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let make = |name: String, shape: Vec<usize>| {
        let len: usize = shape.iter().product();
        (name, shape, vec![0.01_f32; len])
    };
    let h = config.hidden_size;
    let inter = config.intermediate_size;
    raw.push(make(
        "embeddings.word_embeddings.weight".to_string(),
        vec![config.vocab_size, h],
    ));
    raw.push(make(
        "embeddings.position_embeddings.weight".to_string(),
        vec![config.max_position_embeddings, h],
    ));
    raw.push(make(
        "embeddings.token_type_embeddings.weight".to_string(),
        vec![config.type_vocab_size, h],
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
        for suffix in [
            "attention.self.query.weight",
            "attention.self.key.weight",
            "attention.self.value.weight",
            "attention.output.dense.weight",
        ] {
            raw.push(make(format!("encoder.layer.{i}.{suffix}"), vec![h, h]));
        }
        for suffix in [
            "attention.self.query.bias",
            "attention.self.key.bias",
            "attention.self.value.bias",
            "attention.output.dense.bias",
            "attention.output.LayerNorm.bias",
            "output.dense.bias",
            "output.LayerNorm.bias",
        ] {
            raw.push((format!("encoder.layer.{i}.{suffix}"), vec![h], vec![0.0; h]));
        }
        for suffix in [
            "attention.output.LayerNorm.weight",
            "output.LayerNorm.weight",
        ] {
            raw.push((format!("encoder.layer.{i}.{suffix}"), vec![h], vec![1.0; h]));
        }
        raw.push(make(
            format!("encoder.layer.{i}.intermediate.dense.weight"),
            vec![inter, h],
        ));
        raw.push((
            format!("encoder.layer.{i}.intermediate.dense.bias"),
            vec![inter],
            vec![0.0; inter],
        ));
        raw.push(make(
            format!("encoder.layer.{i}.output.dense.weight"),
            vec![h, inter],
        ));
    }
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

fn bench_kernels(c: &mut Criterion) {
    let a_vec = vec![1.0_f32; 4096];
    let b_vec = vec![2.0_f32; 4096];
    c.bench_function("vec_add_cpu_4096", |bencher| {
        bencher.iter(|| vec_add_cpu(black_box(&a_vec), black_box(&b_vec)).unwrap());
    });

    let dim = 256_usize;
    let a = Tensor::from_slice(&vec![0.5_f32; dim * dim], vec![dim, dim]).unwrap();
    let b = Tensor::from_slice(&vec![0.25_f32; dim * dim], vec![dim, dim]).unwrap();

    c.bench_function("matmul_cpu_256x256", |bencher| {
        bencher.iter(|| matmul_cpu(black_box(&a), black_box(&b)).unwrap());
    });

    if let Ok(ctx) = GpuContext::new() {
        c.bench_function("matmul_gpu_256x256", |bencher| {
            bencher.iter(|| matmul_gpu(black_box(&ctx), black_box(&a), black_box(&b)).unwrap());
        });

        let cfg = BertConfig {
            vocab_size: 256,
            hidden_size: 384,
            num_hidden_layers: 6,
            num_attention_heads: 12,
            intermediate_size: 1536,
            max_position_embeddings: 128,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            pooling: PoolingStrategy::Cls,
            position_offset: 0,
        };
        let bytes = bench_safetensors(&cfg);
        let weights = BertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
        let gpu_model = GpuBertModel::from_weights(&ctx, &weights).unwrap();
        let gpu_f16 =
            GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F16Packed)
                .unwrap();
        let gpu_f16_auto =
            GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F16Auto)
                .unwrap();
        let ids = vec![2_u32; 64];
        let mask = vec![1_u32; 64];
        let batch8: Vec<(&[u32], &[u32])> =
            (0..8).map(|_| (ids.as_slice(), mask.as_slice())).collect();

        let mut group = c.benchmark_group("bert_6L_384d");
        group.sample_size(20);
        group.bench_function("seq64_cpu", |bencher| {
            bencher.iter(|| {
                weights
                    .forward_cpu(black_box(&ids), black_box(&mask))
                    .unwrap()
            });
        });
        group.bench_function("seq64_gpu_f32", |bencher| {
            bencher.iter(|| {
                gpu_model
                    .forward(&ctx, black_box(&ids), black_box(&mask))
                    .unwrap()
            });
        });
        group.bench_function("seq64_gpu_f16_packed", |bencher| {
            bencher.iter(|| {
                gpu_f16
                    .forward(&ctx, black_box(&ids), black_box(&mask))
                    .unwrap()
            });
        });
        group.bench_function("seq64_gpu_f16_auto", |bencher| {
            bencher.iter(|| {
                gpu_f16_auto
                    .forward(&ctx, black_box(&ids), black_box(&mask))
                    .unwrap()
            });
        });
        group.bench_function("batch8_seq64_cpu", |bencher| {
            bencher.iter(|| weights.forward_batch_cpu(black_box(&batch8)).unwrap());
        });
        group.bench_function("batch8_seq64_gpu_f16_packed", |bencher| {
            bencher.iter(|| gpu_f16.forward_batch(&ctx, black_box(&batch8)).unwrap());
        });
        let short_ids = vec![3_u32; 8];
        let short_mask = vec![1_u32; 8];
        let long_ids = vec![2_u32; 128];
        let long_mask = vec![1_u32; 128];
        let mut skewed: Vec<(&[u32], &[u32])> = vec![(long_ids.as_slice(), long_mask.as_slice())];
        for _ in 0..7 {
            skewed.push((short_ids.as_slice(), short_mask.as_slice()));
        }
        group.bench_function("skewed_varlen_batch8_gpu_f16", |bencher| {
            bencher.iter(|| gpu_f16.forward_batch(&ctx, black_box(&skewed)).unwrap());
        });
        group.finish();

        let cfg_768 = BertConfig {
            vocab_size: 256,
            hidden_size: 768,
            num_hidden_layers: 6,
            num_attention_heads: 12,
            intermediate_size: 3072,
            max_position_embeddings: 128,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            pooling: PoolingStrategy::Mean,
            position_offset: 0,
        };
        let bytes_768 = bench_safetensors(&cfg_768);
        let weights_768 = BertWeights::from_safetensors_bytes(&bytes_768, cfg_768).unwrap();
        let gpu_768_f32 = GpuBertModel::from_weights(&ctx, &weights_768).unwrap();
        let gpu_768_f16 = GpuBertModel::from_weights_with_precision(
            &ctx,
            &weights_768,
            WeightPrecision::F16Packed,
        )
        .unwrap();
        let gpu_768_hw =
            GpuBertModel::from_weights_with_precision(&ctx, &weights_768, WeightPrecision::F16Auto)
                .unwrap();
        let gpu_768_i8 = GpuBertModel::from_weights_with_precision(
            &ctx,
            &weights_768,
            WeightPrecision::I8Packed,
        )
        .unwrap();

        let mut g768 = c.benchmark_group("bert_6L_768d");
        g768.sample_size(10);
        g768.bench_function("seq64_cpu", |bencher| {
            bencher.iter(|| {
                weights_768
                    .forward_cpu(black_box(&ids), black_box(&mask))
                    .unwrap()
            });
        });
        g768.bench_function("seq64_gpu_f32", |bencher| {
            bencher.iter(|| {
                gpu_768_f32
                    .forward(&ctx, black_box(&ids), black_box(&mask))
                    .unwrap()
            });
        });
        g768.bench_function("seq64_gpu_f16_packed", |bencher| {
            bencher.iter(|| {
                gpu_768_f16
                    .forward(&ctx, black_box(&ids), black_box(&mask))
                    .unwrap()
            });
        });
        g768.bench_function("seq64_gpu_f16_auto", |bencher| {
            bencher.iter(|| {
                gpu_768_hw
                    .forward(&ctx, black_box(&ids), black_box(&mask))
                    .unwrap()
            });
        });
        g768.bench_function("seq64_gpu_i8_packed", |bencher| {
            bencher.iter(|| {
                gpu_768_i8
                    .forward(&ctx, black_box(&ids), black_box(&mask))
                    .unwrap()
            });
        });
        g768.finish();

        let attn_seq = 512_usize;
        let attn_h = 768_usize;
        let attn_heads = 12_usize;
        let attn_q =
            Tensor::from_slice(&vec![0.02_f32; attn_seq * attn_h], vec![attn_seq, attn_h]).unwrap();
        let attn_k =
            Tensor::from_slice(&vec![0.01_f32; attn_seq * attn_h], vec![attn_seq, attn_h]).unwrap();
        let attn_v =
            Tensor::from_slice(&vec![0.03_f32; attn_seq * attn_h], vec![attn_seq, attn_h]).unwrap();
        let attn_mask = vec![1_u32; attn_seq];
        let mut g_attn = c.benchmark_group("attention_seq512_768d");
        g_attn.sample_size(10);
        g_attn.bench_function("cpu", |bencher| {
            bencher.iter(|| {
                multi_head_attention_cpu(
                    black_box(&attn_q),
                    black_box(&attn_k),
                    black_box(&attn_v),
                    black_box(&attn_mask),
                    attn_heads,
                )
                .unwrap()
            });
        });
        g_attn.bench_function("gpu_tiled_kv", |bencher| {
            bencher.iter(|| {
                attention_gpu(
                    &ctx,
                    black_box(&attn_q),
                    black_box(&attn_k),
                    black_box(&attn_v),
                    black_box(&attn_mask),
                    attn_heads,
                )
                .unwrap()
            });
        });
        g_attn.finish();
    }

    let routes: Vec<RouteDefinition> = (0..64)
        .map(|i| RouteDefinition {
            name: format!("route_{i}"),
            utterances: vec![format!("sample utterance for route {i}")],
            threshold: 0.5,
        })
        .collect();

    let l1_router = SemanticRouter::new(
        Arc::new(BenchEmbedder { dim: 384 }),
        routes.clone(),
        RouterConfig::default(),
    )
    .unwrap();
    let _ = l1_router.route("sample utterance for route 0").unwrap();
    c.bench_function("router_l1_exact_cache_hit", |bencher| {
        bencher.iter(|| {
            l1_router
                .route(black_box("sample utterance for route 0"))
                .unwrap()
        });
    });

    let l2_router = SemanticRouter::new(
        Arc::new(BenchEmbedder { dim: 384 }),
        routes,
        RouterConfig {
            exact_cache_capacity: 0,
            ..Default::default()
        },
    )
    .unwrap();
    c.bench_function("router_l2_lookup_64routes", |bencher| {
        bencher.iter(|| l2_router.route(black_box("route 42 query")).unwrap());
    });

    if let Ok(ctx) = GpuContext::new() {
        let dim = 384_usize;
        let num_utt = 4096_usize;
        let utterances = vec![0.01_f32; num_utt * dim];
        let query = vec![0.02_f32; dim];

        c.bench_function("cosine_cpu_4096u_384d", |bencher| {
            bencher.iter(|| {
                let best = utterances
                    .chunks(dim)
                    .map(|row| {
                        row.iter()
                            .zip(query.iter())
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                    })
                    .fold(f32::NEG_INFINITY, f32::max);
                black_box(best)
            });
        });

        let gpu_scorer = GpuCosineScorer::new(Arc::new(ctx), &utterances, num_utt, dim).unwrap();
        c.bench_function("cosine_gpu_4096u_384d", |bencher| {
            bencher.iter(|| gpu_scorer.score_queries(black_box(&query), 1).unwrap());
        });
    }

    let large_routes: Vec<RouteDefinition> = (0..64)
        .map(|r| RouteDefinition {
            name: format!("r_{r}"),
            utterances: (0..64).map(|u| format!("route {r} phrase {u}")).collect(),
            threshold: 0.5,
        })
        .collect();
    let flat_4096 = SemanticRouter::new(
        Arc::new(BenchEmbedder { dim: 384 }),
        large_routes.clone(),
        RouterConfig {
            exact_cache_capacity: 0,
            ..Default::default()
        },
    )
    .unwrap();
    c.bench_function("router_flat_4096u_384d", |bencher| {
        bencher.iter(|| flat_4096.route(black_box("route 17 phrase 3")).unwrap());
    });

    let ivf_4096 = SemanticRouter::new(
        Arc::new(BenchEmbedder { dim: 384 }),
        large_routes,
        RouterConfig {
            exact_cache_capacity: 0,
            ivf_clusters: 64,
            ivf_nprobe: 4,
            ..Default::default()
        },
    )
    .unwrap();
    c.bench_function("router_ivf_4096u_384d", |bencher| {
        bencher.iter(|| ivf_4096.route(black_box("route 17 phrase 3")).unwrap());
    });
}

criterion_group!(benches, bench_kernels);
criterion_main!(benches);

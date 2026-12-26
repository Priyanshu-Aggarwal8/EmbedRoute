use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use embedroute_core::{
    BertConfig, BertWeights, I4_GROUP_SIZE, KV_PAGE_SIZE, KvCachePrecision, ModernBertConfig,
    ModernBertWeights, NomicConfig, NomicWeights, PagedBlockAllocator, PoolingStrategy,
    SamplingParams, Tensor, VitConfig, VitWeights, argmax_vocab_cpu, f32_to_f16_bits, gelu_cpu,
    layer_norm_cpu, matmul_bias_cpu, matmul_bias_f16_cpu, matmul_bias_i4_cpu, matmul_bias_i8_cpu,
    matmul_bias_q4_k_cpu, matmul_cpu, max_abs_diff, maxsim_cpu, multi_head_attention_cpu,
    multi_head_attention_with_causal_cpu, pack_f16_matrix_row_major, pack_i4_matrix_row_major,
    pack_i8_matrix_row_major, paged_attention_cpu, paged_attention_gqa_cpu, reshape_and_cache_cpu,
    residual_rms_norm_fused_cpu, rms_norm_cpu, rope_cpu, softmax_cpu, swiglu_cpu, vec_add_cpu,
};
use embedroute_gpu::{
    GpuBertModel, GpuCausalDecoder, GpuContext, GpuCosineScorer, GpuModernBertModel, GpuNomicModel,
    GpuVitModel, PipelineCausalDecoder, SpeculativeDecoder, WeightPrecision, argmax_vocab_gpu,
    attention_gpu, attention_gqa_with_causal_gpu, attention_paged_f16_gpu, attention_paged_gpu,
    attention_paged_gqa_gpu, attention_paged_splitk_gpu, attention_with_causal_gpu, gelu_gpu,
    layer_norm_gpu, matmul_bias_f16_gpu, matmul_bias_gpu, matmul_bias_hw_f16_gpu,
    matmul_bias_i4_gpu, matmul_bias_i8_gpu, matmul_bias_q4_k_gpu, matmul_gpu, maxsim_gpu,
    reshape_and_cache_f16_gpu, reshape_and_cache_gpu, residual_layer_norm_gpu,
    residual_rms_norm_fused_gpu, residual_rms_norm_gpu, rms_norm_gpu, rope_gpu, softmax_gpu,
    swiglu_gpu, vec_add_gpu,
};
use safetensors::tensor::{Dtype, TensorView, serialize};

const TOLERANCE: f32 = 1e-4;

static SHARED_CTX: OnceLock<Arc<GpuContext>> = OnceLock::new();

fn shared_ctx() -> Arc<GpuContext> {
    SHARED_CTX
        .get_or_init(|| Arc::new(GpuContext::new().expect("wgpu adapter should initialize")))
        .clone()
}

#[test]
fn vec_add_matches_cpu_golden_across_lengths() {
    let ctx = shared_ctx();

    for len in [1_usize, 7, 64, 65, 1025] {
        let a: Vec<f32> = (0..len).map(|i| (i as f32) * 0.25 - 3.0).collect();
        let b: Vec<f32> = (0..len).map(|i| ((i % 13) as f32) * -0.5 + 1.25).collect();

        let expected = vec_add_cpu(&a, &b).expect("cpu vec_add succeeds");
        let actual = vec_add_gpu(&ctx, &a, &b).expect("gpu vec_add succeeds");
        let diff = max_abs_diff(&expected, &actual).expect("lengths match");

        assert!(
            diff <= TOLERANCE,
            "len={len}: max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }
}

#[test]
fn matmul_matches_cpu_golden_across_shapes() {
    let ctx = shared_ctx();

    let shapes = [(1, 1, 1), (16, 16, 16), (64, 64, 64), (65, 129, 33)];

    for (m, k, n) in shapes {
        let a_data: Vec<f32> = (0..m * k)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
            .collect();

        let a = Tensor::from_slice(&a_data, vec![m, k]).expect("valid matrix A");
        let b = Tensor::from_slice(&b_data, vec![k, n]).expect("valid matrix B");

        let expected = matmul_cpu(&a, &b).expect("cpu matmul succeeds");
        let actual = matmul_gpu(&ctx, &a, &b).expect("gpu matmul succeeds");
        assert_eq!(actual.shape(), expected.shape());

        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).expect("lengths match");
        assert!(
            diff <= TOLERANCE,
            "shape=({m}, {k}, {n}): max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }
}

#[test]
fn matmul_bias_matches_cpu_golden_across_shapes() {
    let ctx = shared_ctx();

    for (m, k, n) in [(1_usize, 1_usize, 1_usize), (16, 16, 16), (65, 129, 33)] {
        let a_data: Vec<f32> = (0..m * k)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
            .collect();
        let bias_data: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();

        let a = Tensor::from_slice(&a_data, vec![m, k]).unwrap();
        let b = Tensor::from_slice(&b_data, vec![k, n]).unwrap();
        let bias = Tensor::from_slice(&bias_data, vec![n]).unwrap();

        let expected = matmul_bias_cpu(&a, &b, &bias).unwrap();
        let actual = matmul_bias_gpu(&ctx, &a, &b, &bias).unwrap();
        assert_eq!(actual.shape(), expected.shape());

        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
        assert!(
            diff <= TOLERANCE,
            "matmul_bias ({m}, {k}, {n}): max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }
}

#[test]
fn gelu_matches_cpu_golden_across_shapes() {
    let ctx = shared_ctx();

    for (rows, cols) in [(1_usize, 5_usize), (4, 64), (7, 384)] {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 41) as f32 - 20.0) * 0.35)
            .collect();
        let x = Tensor::from_slice(&data, vec![rows, cols]).expect("valid tensor");

        let expected = gelu_cpu(&x).expect("cpu gelu succeeds");
        let actual = gelu_gpu(&ctx, &x).expect("gpu gelu succeeds");
        assert_eq!(actual.shape(), expected.shape());

        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).expect("lengths match");
        assert!(
            diff <= TOLERANCE,
            "gelu shape=({rows}, {cols}): max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }
}

#[test]
fn softmax_matches_cpu_golden_including_large_magnitudes() {
    let ctx = shared_ctx();

    let cases = [
        (1_usize, 1_usize, 0.0_f32),
        (3, 17, 1.0),
        (5, 384, 1000.0),
        (8, 513, -1000.0),
    ];

    for (rows, cols, offset) in cases {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| offset + ((i % 23) as f32 - 11.0) * 0.5)
            .collect();
        let x = Tensor::from_slice(&data, vec![rows, cols]).expect("valid tensor");

        let expected = softmax_cpu(&x).expect("cpu softmax succeeds");
        let actual = softmax_gpu(&ctx, &x).expect("gpu softmax succeeds");
        assert_eq!(actual.shape(), expected.shape());

        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).expect("lengths match");
        assert!(
            diff <= TOLERANCE,
            "softmax shape=({rows}, {cols}) offset={offset}: max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }
}

#[test]
fn layer_norm_matches_cpu_golden_across_widths() {
    let ctx = shared_ctx();

    for (rows, cols) in [(1_usize, 4_usize), (6, 129), (4, 384), (3, 513)] {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.25)
            .collect();
        let gamma_data: Vec<f32> = (0..cols).map(|i| 0.5 + ((i % 7) as f32) * 0.25).collect();
        let beta_data: Vec<f32> = (0..cols).map(|i| ((i % 5) as f32 - 2.0) * 0.1).collect();

        let x = Tensor::from_slice(&data, vec![rows, cols]).expect("valid input");
        let gamma = Tensor::from_slice(&gamma_data, vec![cols]).expect("valid gamma");
        let beta = Tensor::from_slice(&beta_data, vec![cols]).expect("valid beta");

        let expected = layer_norm_cpu(&x, &gamma, &beta, 1e-5).expect("cpu layer_norm succeeds");
        let actual =
            layer_norm_gpu(&ctx, &x, &gamma, &beta, 1e-5).expect("gpu layer_norm succeeds");
        assert_eq!(actual.shape(), expected.shape());

        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).expect("lengths match");
        assert!(
            diff <= TOLERANCE,
            "layer_norm shape=({rows}, {cols}): max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }
}

#[test]
fn attention_matches_cpu_golden_with_mask() {
    let ctx = shared_ctx();

    for (seq_len, hidden, heads, active) in [
        (5_usize, 16_usize, 4_usize, 3_usize),
        (70, 384, 12, 65),
        (256, 768, 12, 200),
        (512, 768, 12, 420),
    ] {
        let q_data: Vec<f32> = (0..seq_len * hidden)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
            .collect();
        let k_data: Vec<f32> = (0..seq_len * hidden)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
            .collect();
        let v_data: Vec<f32> = (0..seq_len * hidden)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let mask: Vec<u32> = (0..seq_len).map(|i| u32::from(i < active)).collect();

        let q = Tensor::from_slice(&q_data, vec![seq_len, hidden]).unwrap();
        let k = Tensor::from_slice(&k_data, vec![seq_len, hidden]).unwrap();
        let v = Tensor::from_slice(&v_data, vec![seq_len, hidden]).unwrap();

        let expected = multi_head_attention_cpu(&q, &k, &v, &mask, heads).unwrap();
        let actual = attention_gpu(&ctx, &q, &k, &v, &mask, heads).unwrap();
        assert_eq!(actual.shape(), expected.shape());

        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
        assert!(
            diff <= TOLERANCE,
            "attention ({seq_len}, {hidden}, {heads}): max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }
}

fn synthetic_safetensors(config: &BertConfig) -> Vec<u8> {
    let mut raw: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let make_tensor = |name: String, shape: Vec<usize>, seed: f32| {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i % 13) as f32) - 6.0) * 0.03 + seed)
            .collect();
        (name, shape, vals)
    };
    let h = config.hidden_size;
    let inter = config.intermediate_size;
    raw.push(make_tensor(
        "embeddings.word_embeddings.weight".to_string(),
        vec![config.vocab_size, h],
        0.01,
    ));
    raw.push(make_tensor(
        "embeddings.position_embeddings.weight".to_string(),
        vec![config.max_position_embeddings, h],
        -0.01,
    ));
    raw.push(make_tensor(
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
        raw.push(make_tensor(
            format!("encoder.layer.{i}.attention.self.query.weight"),
            vec![h, h],
            s,
        ));
        raw.push((
            format!("encoder.layer.{i}.attention.self.query.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push(make_tensor(
            format!("encoder.layer.{i}.attention.self.key.weight"),
            vec![h, h],
            -s,
        ));
        raw.push((
            format!("encoder.layer.{i}.attention.self.key.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push(make_tensor(
            format!("encoder.layer.{i}.attention.self.value.weight"),
            vec![h, h],
            s * 0.5,
        ));
        raw.push((
            format!("encoder.layer.{i}.attention.self.value.bias"),
            vec![h],
            vec![0.0; h],
        ));
        raw.push(make_tensor(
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
        raw.push(make_tensor(
            format!("encoder.layer.{i}.intermediate.dense.weight"),
            vec![inter, h],
            0.02,
        ));
        raw.push((
            format!("encoder.layer.{i}.intermediate.dense.bias"),
            vec![inter],
            vec![0.0; inter],
        ));
        raw.push(make_tensor(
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

#[test]
fn bert_forward_matches_cpu_golden_from_safetensors() {
    let ctx = shared_ctx();

    for pooling in [
        PoolingStrategy::Cls,
        PoolingStrategy::Mean,
        PoolingStrategy::LastToken,
    ] {
        let cfg = BertConfig {
            vocab_size: 64,
            hidden_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 64,
            max_position_embeddings: 32,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            pooling,
            position_offset: 0,
        };
        let bytes = synthetic_safetensors(&cfg);
        let weights = BertWeights::from_safetensors_bytes(&bytes, cfg.clone()).unwrap();
        let gpu_model = GpuBertModel::from_weights(&ctx, &weights).unwrap();

        let cases = [
            (&[2_u32, 9, 14, 21, 3, 0][..], &[1_u32, 1, 1, 1, 1, 0][..]),
            (
                &[2_u32, 4, 5, 6, 7, 8, 9, 10, 3, 0][..],
                &[1_u32, 1, 1, 1, 1, 1, 1, 1, 1, 0][..],
            ),
            (&[2_u32, 5, 3][..], &[1_u32, 1, 1][..]),
        ];

        for (ids, mask) in cases {
            let expected = weights.forward_cpu(ids, mask).unwrap();
            let actual = gpu_model.forward(&ctx, ids, mask).unwrap();

            let diff = max_abs_diff(&expected, &actual).unwrap();
            assert!(
                diff <= TOLERANCE,
                "bert forward pooling={pooling:?} len={}: max_abs_diff={diff} exceeded {TOLERANCE}",
                ids.len()
            );
        }
    }
}

#[test]
fn matmul_bias_f16_packed_matches_cpu_golden() {
    let ctx = shared_ctx();

    for (m, k, n) in [(1_usize, 1_usize, 1_usize), (16, 16, 16), (65, 129, 33)] {
        let a_data: Vec<f32> = (0..m * k)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
            .collect();
        let bias_data: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();

        let a = Tensor::from_slice(&a_data, vec![m, k]).unwrap();
        let b = Tensor::from_slice(&b_data, vec![k, n]).unwrap();
        let bias = Tensor::from_slice(&bias_data, vec![n]).unwrap();
        let (b_packed, _) = pack_f16_matrix_row_major(&b).unwrap();

        let expected = matmul_bias_f16_cpu(&a, &b_packed, k, n, &bias).unwrap();
        let actual = matmul_bias_f16_gpu(&ctx, &a, &b_packed, k, n, &bias).unwrap();
        assert_eq!(actual.shape(), expected.shape());

        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
        assert!(
            diff <= TOLERANCE,
            "matmul_bias_f16 ({m}, {k}, {n}): max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }
}

#[test]
fn rope_matches_cpu_golden_across_dims() {
    let ctx = shared_ctx();

    for (seq_len, hidden, head_dim, theta) in [
        (4_usize, 16_usize, 8_usize, 10_000.0_f32),
        (33, 384, 32, 160_000.0),
    ] {
        let data: Vec<f32> = (0..seq_len * hidden)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.125)
            .collect();
        let x = Tensor::from_slice(&data, vec![seq_len, hidden]).unwrap();

        let expected = rope_cpu(&x, head_dim, theta).unwrap();
        let actual = rope_gpu(&ctx, &x, head_dim, theta).unwrap();
        assert_eq!(actual.shape(), expected.shape());

        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
        assert!(
            diff <= TOLERANCE,
            "rope ({seq_len}, {hidden}, {head_dim}): max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }
}

#[test]
fn swiglu_matches_cpu_golden_across_shapes() {
    let ctx = shared_ctx();

    for (rows, cols) in [(1_usize, 7_usize), (8, 513)] {
        let g_data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 41) as f32 - 20.0) * 0.5)
            .collect();
        let u_data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.25)
            .collect();
        let gate = Tensor::from_slice(&g_data, vec![rows, cols]).unwrap();
        let up = Tensor::from_slice(&u_data, vec![rows, cols]).unwrap();

        let expected = swiglu_cpu(&gate, &up).unwrap();
        let actual = swiglu_gpu(&ctx, &gate, &up).unwrap();
        assert_eq!(actual.shape(), expected.shape());

        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
        assert!(
            diff <= TOLERANCE,
            "swiglu ({rows}, {cols}): max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }
}

fn synthetic_nomic_safetensors(config: &NomicConfig) -> Vec<u8> {
    let mut raw: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let make = |name: String, shape: Vec<usize>, seed: f32| {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i % 13) as f32) - 6.0) * 0.03 + seed)
            .collect();
        (name, shape, vals)
    };
    let h = config.hidden_size;
    let inter = config.intermediate_size;
    raw.push(make(
        "embeddings.word_embeddings.weight".to_string(),
        vec![config.vocab_size, h],
        0.01,
    ));
    raw.push(make(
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
            raw.push(make(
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
        raw.push(make(
            format!("encoder.layers.{i}.mlp.fc11.weight"),
            vec![inter, h],
            0.02,
        ));
        raw.push((
            format!("encoder.layers.{i}.mlp.fc11.bias"),
            vec![inter],
            vec![0.0; inter],
        ));
        raw.push(make(
            format!("encoder.layers.{i}.mlp.fc12.weight"),
            vec![inter, h],
            -0.01,
        ));
        raw.push((
            format!("encoder.layers.{i}.mlp.fc12.bias"),
            vec![inter],
            vec![0.0; inter],
        ));
        raw.push(make(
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

#[test]
fn nomic_forward_matches_cpu_golden_from_safetensors() {
    let ctx = shared_ctx();
    let cfg = NomicConfig {
        vocab_size: 64,
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 64,
        max_seq_len: 32,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::Mean,
    };
    let bytes = synthetic_nomic_safetensors(&cfg);
    let weights = NomicWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
    let gpu_model = GpuNomicModel::from_weights(&ctx, &weights).unwrap();

    let cases = [
        (&[2_u32, 9, 14, 21, 3, 0][..], &[1_u32, 1, 1, 1, 1, 0][..]),
        (
            &[2_u32, 4, 5, 6, 7, 8, 9, 10, 3, 0][..],
            &[1_u32, 1, 1, 1, 1, 1, 1, 1, 1, 0][..],
        ),
        (&[2_u32, 5, 3][..], &[1_u32, 1, 1][..]),
    ];

    for (ids, mask) in cases {
        let expected = weights.forward_cpu(ids, mask).unwrap();
        let actual = gpu_model.forward(&ctx, ids, mask).unwrap();
        let diff = max_abs_diff(&expected, &actual).unwrap();
        assert!(
            diff <= TOLERANCE,
            "nomic forward len={}: max_abs_diff={diff} exceeded {TOLERANCE}",
            ids.len()
        );
    }
}

#[test]
fn bert_f16_packed_reduces_weight_bytes_and_preserves_cosine_similarity() {
    let ctx = shared_ctx();
    let cfg = BertConfig {
        vocab_size: 64,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 128,
        max_position_embeddings: 32,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Cls,
        position_offset: 0,
    };
    let bytes = synthetic_safetensors(&cfg);
    let weights = BertWeights::from_safetensors_bytes(&bytes, cfg.clone()).unwrap();
    let f32_model =
        GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F32).unwrap();
    let f16_model =
        GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F16Packed)
            .unwrap();

    let expected_saved = cfg.num_hidden_layers
        * (4 * cfg.hidden_size * cfg.hidden_size + 2 * cfg.hidden_size * cfg.intermediate_size)
        * 2;
    assert_eq!(
        f32_model.weight_bytes() - f16_model.weight_bytes(),
        expected_saved
    );

    let ids = [2_u32, 9, 14, 21, 3, 0];
    let mask = [1_u32, 1, 1, 1, 1, 0];
    let expected = weights.forward_cpu(&ids, &mask).unwrap();
    let actual = f16_model.forward(&ctx, &ids, &mask).unwrap();
    let cos_sim: f32 = expected.iter().zip(actual.iter()).map(|(a, b)| a * b).sum();
    assert!(
        cos_sim > 0.999,
        "expected F16Packed cosine similarity > 0.999, got {cos_sim}"
    );
}

#[test]
fn bert_batch_matches_cpu_golden_across_f32_and_f16() {
    let ctx = shared_ctx();
    let cfg = BertConfig {
        vocab_size: 64,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 128,
        max_position_embeddings: 32,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Mean,
        position_offset: 0,
    };
    let bytes = synthetic_safetensors(&cfg);
    let weights = BertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();

    let batch = [
        (&[2_u32, 9, 14][..], &[1_u32, 1, 1][..]),
        (&[4_u32, 11, 21, 7, 3, 0][..], &[1_u32, 1, 1, 1, 1, 0][..]),
        (&[1_u32, 8, 12, 5][..], &[1_u32, 1, 1, 1][..]),
    ];
    let expected = weights.forward_batch_cpu(&batch).unwrap();

    let f32_model =
        GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F32).unwrap();
    let f32_actual = f32_model.forward_batch(&ctx, &batch).unwrap();
    assert_eq!(f32_actual.len(), expected.len());
    for (idx, (exp, act)) in expected.iter().zip(f32_actual.iter()).enumerate() {
        let diff = max_abs_diff(exp, act).unwrap();
        assert!(
            diff <= TOLERANCE,
            "bert F32 batch item {idx}: max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }

    let f16_model =
        GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F16Packed)
            .unwrap();
    let f16_actual = f16_model.forward_batch(&ctx, &batch).unwrap();
    for (idx, (exp, act)) in expected.iter().zip(f16_actual.iter()).enumerate() {
        let cos_sim: f32 = exp.iter().zip(act.iter()).map(|(a, b)| a * b).sum();
        assert!(
            cos_sim > 0.999,
            "bert F16Packed batch item {idx}: expected cos_sim > 0.999, got {cos_sim}"
        );
    }
}

#[test]
fn nomic_batch_matches_cpu_golden_across_f32_and_f16() {
    let ctx = shared_ctx();
    let cfg = NomicConfig {
        vocab_size: 64,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 128,
        max_seq_len: 32,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::Mean,
    };
    let bytes = synthetic_nomic_safetensors(&cfg);
    let weights = NomicWeights::from_safetensors_bytes(&bytes, cfg).unwrap();

    let batch = [
        (&[2_u32, 9, 14][..], &[1_u32, 1, 1][..]),
        (&[4_u32, 11, 21, 7, 3, 0][..], &[1_u32, 1, 1, 1, 1, 0][..]),
        (&[1_u32, 8, 12, 5][..], &[1_u32, 1, 1, 1][..]),
    ];
    let expected = weights.forward_batch_cpu(&batch).unwrap();

    let f32_model =
        GpuNomicModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F32).unwrap();
    let f32_actual = f32_model.forward_batch(&ctx, &batch).unwrap();
    assert_eq!(f32_actual.len(), expected.len());
    for (idx, (exp, act)) in expected.iter().zip(f32_actual.iter()).enumerate() {
        let diff = max_abs_diff(exp, act).unwrap();
        assert!(
            diff <= TOLERANCE,
            "nomic F32 batch item {idx}: max_abs_diff={diff} exceeded {TOLERANCE}"
        );
    }

    let f16_model =
        GpuNomicModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F16Packed)
            .unwrap();
    let f16_actual = f16_model.forward_batch(&ctx, &batch).unwrap();
    for (idx, (exp, act)) in expected.iter().zip(f16_actual.iter()).enumerate() {
        let cos_sim: f32 = exp.iter().zip(act.iter()).map(|(a, b)| a * b).sum();
        assert!(
            cos_sim > 0.999,
            "nomic F16Packed batch item {idx}: expected cos_sim > 0.999, got {cos_sim}"
        );
    }
}

#[test]
fn cosine_scores_matches_cpu_golden() {
    let ctx = shared_ctx();
    let dim = 384_usize;
    let num_utterances = 130_usize;
    let num_queries = 4_usize;

    let utterances: Vec<f32> = (0..num_utterances * dim)
        .map(|i| (((i % 19) as f32) - 9.0) * 0.02)
        .collect();
    let queries: Vec<f32> = (0..num_queries * dim)
        .map(|i| (((i % 11) as f32) - 5.0) * 0.03)
        .collect();

    let mut expected = Vec::with_capacity(num_queries * num_utterances);
    for q in 0..num_queries {
        let qr = &queries[q * dim..(q + 1) * dim];
        for u in 0..num_utterances {
            let ur = &utterances[u * dim..(u + 1) * dim];
            expected.push(qr.iter().zip(ur.iter()).map(|(a, b)| a * b).sum());
        }
    }

    let scorer = GpuCosineScorer::new(ctx, &utterances, num_utterances, dim).unwrap();
    let actual = scorer.score_queries(&queries, num_queries).unwrap();
    let diff = max_abs_diff(&expected, &actual).unwrap();
    assert!(diff <= TOLERANCE, "cosine_scores max_abs_diff={diff}");
}

#[test]
fn matmul_bias_f16_auto_matches_cpu_golden() {
    let ctx = shared_ctx();
    let a_vals: Vec<f32> = (0..(16 * 32))
        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
        .collect();
    let b_vals: Vec<f32> = (0..(32 * 48))
        .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
        .collect();
    let bias_vals: Vec<f32> = (0..48).map(|i| (i as f32) * 0.02 - 0.3).collect();

    let a = Tensor::from_slice(&a_vals, vec![16, 32]).unwrap();
    let b = Tensor::from_slice(&b_vals, vec![32, 48]).unwrap();
    let bias = Tensor::from_slice(&bias_vals, vec![48]).unwrap();
    let (packed, _) = pack_f16_matrix_row_major(&b).unwrap();

    let cpu = matmul_bias_f16_cpu(&a, &packed, 32, 48, &bias).unwrap();
    let gpu = matmul_bias_hw_f16_gpu(&ctx, &a, &packed, 32, 48, &bias).unwrap();
    let diff = max_abs_diff(cpu.as_slice(), gpu.as_slice()).unwrap();
    assert!(
        diff <= 5e-3,
        "matmul_bias_hw_f16 max_abs_diff={diff} (supports_shader_f16={})",
        ctx.supports_shader_f16
    );
}

#[test]
fn bert_f16_auto_preserves_cosine_similarity() {
    let ctx = shared_ctx();
    let cfg = BertConfig {
        vocab_size: 64,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 128,
        max_position_embeddings: 32,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Mean,
        position_offset: 0,
    };
    let bytes = synthetic_safetensors(&cfg);
    let weights = BertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
    let model = GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F16Auto)
        .unwrap();

    let ids = [2_u32, 9, 14, 21, 3];
    let mask = [1_u32, 1, 1, 1, 1];
    let expected = weights.forward_cpu(&ids, &mask).unwrap();
    let actual = model.forward(&ctx, &ids, &mask).unwrap();
    let cos_sim: f32 = expected.iter().zip(actual.iter()).map(|(a, b)| a * b).sum();
    assert!(
        cos_sim > 0.999,
        "expected F16Auto cos_sim > 0.999, got {cos_sim}"
    );
}

#[test]
fn roberta_forward_matches_cpu_golden_with_position_offset() {
    let ctx = shared_ctx();
    let cfg = BertConfig {
        vocab_size: 64,
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 64,
        max_position_embeddings: 34,
        type_vocab_size: 1,
        layer_norm_eps: 1e-5,
        pooling: PoolingStrategy::Mean,
        position_offset: 2,
    };
    let raw_bytes = synthetic_safetensors(&cfg);
    let st = safetensors::SafeTensors::deserialize(&raw_bytes).unwrap();
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, view) in st.tensors() {
        owned.push((
            format!("roberta.{name}"),
            view.shape().to_vec(),
            view.data().to_vec(),
        ));
    }
    let mut map = HashMap::new();
    for (name, shape, data) in &owned {
        map.insert(
            name.clone(),
            TensorView::new(Dtype::F32, shape.clone(), data).unwrap(),
        );
    }
    let bytes = serialize(&map, None).unwrap();
    let weights = BertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();

    let batch = [
        (&[0_u32, 7, 15, 2, 1][..], &[1_u32, 1, 1, 1, 0][..]),
        (&[0_u32, 9, 12, 2][..], &[1_u32, 1, 1, 1][..]),
    ];
    let expected = weights.forward_batch_cpu(&batch).unwrap();
    let gpu = GpuBertModel::from_weights(&ctx, &weights).unwrap();
    let actual = gpu.forward_batch(&ctx, &batch).unwrap();
    for (exp, act) in expected.iter().zip(actual.iter()) {
        let diff = max_abs_diff(exp, act).unwrap();
        assert!(diff <= TOLERANCE, "roberta diff={diff} > {TOLERANCE}");
    }
}

#[test]
fn matmul_bias_i8_packed_matches_cpu_golden() {
    let ctx = shared_ctx();
    for (m, k, n) in [(1_usize, 1_usize, 1_usize), (16, 32, 17), (65, 129, 67)] {
        let a_data: Vec<f32> = (0..m * k)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
            .collect();
        let bias_data: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();

        let a = Tensor::from_slice(&a_data, vec![m, k]).unwrap();
        let b = Tensor::from_slice(&b_data, vec![k, n]).unwrap();
        let bias = Tensor::from_slice(&bias_data, vec![n]).unwrap();
        let (packed, scales, _) = pack_i8_matrix_row_major(&b).unwrap();

        let expected = matmul_bias_i8_cpu(&a, &packed, &scales, k, n, &bias).unwrap();
        let actual = matmul_bias_i8_gpu(&ctx, &a, &packed, &scales, k, n, &bias).unwrap();
        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
        assert!(
            diff <= TOLERANCE,
            "matmul_bias_i8 ({m}, {k}, {n}): diff={diff} > {TOLERANCE}"
        );
    }
}

#[test]
fn bert_and_nomic_i8_packed_compress_weights_and_preserve_cosine_similarity() {
    let ctx = shared_ctx();
    let cfg = BertConfig {
        vocab_size: 64,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 128,
        max_position_embeddings: 32,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Mean,
        position_offset: 0,
    };
    let bytes = synthetic_safetensors(&cfg);
    let weights = BertWeights::from_safetensors_bytes(&bytes, cfg.clone()).unwrap();
    let f32_model =
        GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::F32).unwrap();
    let i8_model =
        GpuBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::I8Packed)
            .unwrap();

    let expected_saved = cfg.num_hidden_layers
        * (4 * cfg.hidden_size * cfg.hidden_size + 2 * cfg.hidden_size * cfg.intermediate_size)
        * 3;
    assert_eq!(
        f32_model.weight_bytes() - i8_model.weight_bytes(),
        expected_saved
    );

    let ids = [2_u32, 9, 14, 21, 3, 0];
    let mask = [1_u32, 1, 1, 1, 1, 0];
    let exp_bert = weights.forward_cpu(&ids, &mask).unwrap();
    let act_bert = i8_model.forward(&ctx, &ids, &mask).unwrap();
    let cos_bert: f32 = exp_bert
        .iter()
        .zip(act_bert.iter())
        .map(|(a, b)| a * b)
        .sum();
    assert!(
        cos_bert > 0.995,
        "expected bert i8 cosine similarity > 0.995, got {cos_bert}"
    );

    let nomic_cfg = NomicConfig {
        vocab_size: 64,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 128,
        max_seq_len: 32,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::Mean,
    };
    let nomic_bytes = synthetic_nomic_safetensors(&nomic_cfg);
    let nomic_weights = NomicWeights::from_safetensors_bytes(&nomic_bytes, nomic_cfg).unwrap();
    let nomic_i8 =
        GpuNomicModel::from_weights_with_precision(&ctx, &nomic_weights, WeightPrecision::I8Packed)
            .unwrap();
    let exp_nomic = nomic_weights.forward_cpu(&ids, &mask).unwrap();
    let act_nomic = nomic_i8.forward(&ctx, &ids, &mask).unwrap();
    let cos_nomic: f32 = exp_nomic
        .iter()
        .zip(act_nomic.iter())
        .map(|(a, b)| a * b)
        .sum();
    assert!(
        cos_nomic > 0.995,
        "expected nomic i8 cosine similarity > 0.995, got {cos_nomic}"
    );
}

#[test]
fn residual_layer_norm_matches_cpu_golden() {
    let ctx = shared_ctx();
    for (rows, cols) in [(3_usize, 16_usize), (17, 384), (8, 768)] {
        let a_data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
            .collect();
        let b_data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
            .collect();
        let gamma_data: Vec<f32> = (0..cols).map(|i| 0.8 + ((i % 5) as f32) * 0.1).collect();
        let beta_data: Vec<f32> = (0..cols).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();

        let sum = vec_add_cpu(&a_data, &b_data).unwrap();
        let sum_t = Tensor::from_slice(&sum, vec![rows, cols]).unwrap();
        let a_t = Tensor::from_slice(&a_data, vec![rows, cols]).unwrap();
        let b_t = Tensor::from_slice(&b_data, vec![rows, cols]).unwrap();
        let gamma = Tensor::from_slice(&gamma_data, vec![cols]).unwrap();
        let beta = Tensor::from_slice(&beta_data, vec![cols]).unwrap();

        let expected = layer_norm_cpu(&sum_t, &gamma, &beta, 1e-12).unwrap();
        let actual = residual_layer_norm_gpu(&ctx, &a_t, &b_t, &gamma, &beta, 1e-12).unwrap();
        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
        assert!(
            diff <= TOLERANCE,
            "residual_layer_norm ({rows}, {cols}): diff={diff} > {TOLERANCE}"
        );
    }
}

fn synthetic_modernbert_safetensors(config: &ModernBertConfig) -> Vec<u8> {
    let mut raw_data: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let make_weights = |name: String, shape: Vec<usize>, seed: f32| {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i % 13) as f32) - 6.0) * 0.02 + seed)
            .collect();
        (name, shape, vals)
    };
    let h = config.hidden_size;
    let kv_h = config.effective_kv_heads() * (h / config.num_attention_heads);
    let inter = config.intermediate_size;
    raw_data.push(make_weights(
        "model.embed_tokens.weight".to_string(),
        vec![config.vocab_size, h],
        0.01,
    ));
    raw_data.push(("model.norm.weight".to_string(), vec![h], vec![1.0; h]));
    for i in 0..config.num_hidden_layers {
        let s = (i as f32) * 0.004;
        raw_data.push((
            format!("model.layers.{i}.input_layernorm.weight"),
            vec![h],
            vec![1.0; h],
        ));
        raw_data.push(make_weights(
            format!("model.layers.{i}.self_attn.q_proj.weight"),
            vec![h, h],
            s,
        ));
        raw_data.push(make_weights(
            format!("model.layers.{i}.self_attn.k_proj.weight"),
            vec![kv_h, h],
            -s,
        ));
        raw_data.push(make_weights(
            format!("model.layers.{i}.self_attn.v_proj.weight"),
            vec![kv_h, h],
            s * 0.5,
        ));
        raw_data.push(make_weights(
            format!("model.layers.{i}.self_attn.o_proj.weight"),
            vec![h, h],
            0.01,
        ));
        raw_data.push((
            format!("model.layers.{i}.post_attention_layernorm.weight"),
            vec![h],
            vec![1.0; h],
        ));
        raw_data.push(make_weights(
            format!("model.layers.{i}.mlp.gate_proj.weight"),
            vec![inter, h],
            0.015,
        ));
        raw_data.push(make_weights(
            format!("model.layers.{i}.mlp.up_proj.weight"),
            vec![inter, h],
            -0.015,
        ));
        raw_data.push(make_weights(
            format!("model.layers.{i}.mlp.down_proj.weight"),
            vec![h, inter],
            0.01,
        ));
    }
    let byte_vecs: Vec<(String, Vec<usize>, Vec<u8>)> = raw_data
        .into_iter()
        .map(|(name, shape, vals)| {
            let bytes: Vec<u8> = vals.into_iter().flat_map(|f| f.to_le_bytes()).collect();
            (name, shape, bytes)
        })
        .collect();
    let mut map = HashMap::new();
    for (name, shape, bytes) in &byte_vecs {
        map.insert(
            name.clone(),
            TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
        );
    }
    serialize(&map, None).unwrap()
}

#[test]
fn rms_norm_and_residual_rms_norm_match_cpu_golden() {
    let ctx = shared_ctx();
    for (rows, cols) in [(3_usize, 16_usize), (11, 384), (6, 768)] {
        let a_data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
            .collect();
        let b_data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
            .collect();
        let w_data: Vec<f32> = (0..cols).map(|i| 0.75 + ((i % 5) as f32) * 0.1).collect();

        let a_t = Tensor::from_slice(&a_data, vec![rows, cols]).unwrap();
        let b_t = Tensor::from_slice(&b_data, vec![rows, cols]).unwrap();
        let w_t = Tensor::from_slice(&w_data, vec![cols]).unwrap();

        let exp_rms = rms_norm_cpu(&a_t, &w_t, 1e-5).unwrap();
        let act_rms = rms_norm_gpu(&ctx, &a_t, &w_t, 1e-5).unwrap();
        let diff = max_abs_diff(exp_rms.as_slice(), act_rms.as_slice()).unwrap();
        assert!(diff <= TOLERANCE, "rms_norm ({rows}, {cols}): diff={diff}");

        let sum_t =
            Tensor::from_slice(&vec_add_cpu(&a_data, &b_data).unwrap(), vec![rows, cols]).unwrap();
        let exp_res = rms_norm_cpu(&sum_t, &w_t, 1e-5).unwrap();
        let act_res = residual_rms_norm_gpu(&ctx, &a_t, &b_t, &w_t, 1e-5).unwrap();
        let diff_res = max_abs_diff(exp_res.as_slice(), act_res.as_slice()).unwrap();
        assert!(
            diff_res <= TOLERANCE,
            "residual_rms_norm ({rows}, {cols}): diff={diff_res}"
        );
    }
}

#[test]
fn attention_causal_matches_cpu_golden() {
    let ctx = shared_ctx();
    let seq = 9_usize;
    let hidden = 64_usize;
    let heads = 4_usize;
    let q_data: Vec<f32> = (0..seq * hidden)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.08)
        .collect();
    let k_data: Vec<f32> = (0..seq * hidden)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.08)
        .collect();
    let v_data: Vec<f32> = (0..seq * hidden)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
        .collect();
    let mask = [1_u32, 1, 1, 1, 1, 1, 1, 0, 0];

    let q = Tensor::from_slice(&q_data, vec![seq, hidden]).unwrap();
    let k = Tensor::from_slice(&k_data, vec![seq, hidden]).unwrap();
    let v = Tensor::from_slice(&v_data, vec![seq, hidden]).unwrap();

    let exp = multi_head_attention_with_causal_cpu(&q, &k, &v, &mask, heads, true).unwrap();
    let act = attention_with_causal_gpu(&ctx, &q, &k, &v, &mask, heads, true).unwrap();
    let diff = max_abs_diff(exp.as_slice(), act.as_slice()).unwrap();
    assert!(diff <= TOLERANCE, "causal attention diff={diff}");
}

#[test]
fn modernbert_causal_and_bidirectional_match_cpu_golden() {
    let ctx = shared_ctx();
    for (is_causal, pooling) in [
        (false, PoolingStrategy::Mean),
        (true, PoolingStrategy::LastToken),
    ] {
        let cfg = ModernBertConfig {
            vocab_size: 48,
            hidden_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 64,
            max_seq_len: 16,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            pooling,
            is_causal,
        };
        let bytes = synthetic_modernbert_safetensors(&cfg);
        let weights = ModernBertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
        let gpu = GpuModernBertModel::from_weights(&ctx, &weights).unwrap();

        let ids_a = [2_u32, 8, 17, 4, 0, 0];
        let mask_a = [1_u32, 1, 1, 1, 0, 0];
        let ids_b = [3_u32, 11, 19, 25, 9, 6];
        let mask_b = [1_u32, 1, 1, 1, 1, 1];

        let cpu = weights
            .forward_batch_cpu(&[(&ids_a, &mask_a), (&ids_b, &mask_b)])
            .unwrap();
        let out = gpu
            .forward_batch(&ctx, &[(&ids_a, &mask_a), (&ids_b, &mask_b)])
            .unwrap();
        assert_eq!(out.len(), 2);
        for (c, g) in cpu.iter().zip(out.iter()) {
            let diff = max_abs_diff(c, g).unwrap();
            assert!(
                diff <= TOLERANCE,
                "modernbert (causal={is_causal}, pooling={pooling:?}) diff={diff}"
            );
        }
    }
}

#[test]
fn paged_attention_non_contiguous_blocks_and_prefix_sharing_match_cpu_golden() {
    let ctx = shared_ctx();
    let num_pages = 8_usize;
    let num_heads = 4_usize;
    let head_dim = 16_usize;
    let hidden = num_heads * head_dim;
    let page_stride = num_heads * KV_PAGE_SIZE * head_dim;

    let mut alloc = PagedBlockAllocator::new(num_pages).unwrap();
    let t0 = alloc.allocate_for_seq(10, 25).unwrap().to_vec();
    let _shared = alloc.fork_prefix(10, 20, 1).unwrap().to_vec();
    let t1 = alloc.allocate_for_seq(20, 19).unwrap().to_vec();
    assert_eq!(t0[0], t1[0]);
    assert_ne!(t0[1], t1[1]);

    let (block_tables, max_blocks) = alloc.block_table_matrix(&[10, 20]).unwrap();
    let context_lens = [25_u32, 19_u32];

    let mut k_cache = vec![0.0_f32; num_pages * page_stride];
    let mut v_cache = vec![0.0_f32; num_pages * page_stride];
    for i in 0..k_cache.len() {
        k_cache[i] = ((i % 29) as f32 - 14.0) * 0.05;
        v_cache[i] = ((i % 19) as f32 - 9.0) * 0.07;
    }
    let q_data: Vec<f32> = (0..2 * hidden)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.08)
        .collect();
    let q = Tensor::from_slice(&q_data, vec![2, hidden]).unwrap();

    let expected = paged_attention_cpu(
        &q,
        &k_cache,
        &v_cache,
        &block_tables,
        &context_lens,
        num_heads,
        head_dim,
        max_blocks,
        KV_PAGE_SIZE,
    )
    .unwrap();
    let actual = attention_paged_gpu(
        &ctx,
        &q,
        &k_cache,
        &v_cache,
        &block_tables,
        &context_lens,
        num_heads,
        head_dim,
        max_blocks,
    )
    .unwrap();
    let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
    assert!(diff <= TOLERANCE, "paged_attention diff={diff}");
}

#[test]
fn ragged_varlen_skewed_batch_matches_cpu_golden_across_architectures() {
    let ctx = shared_ctx();
    let bcfg = BertConfig {
        vocab_size: 48,
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 64,
        max_position_embeddings: 40,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Mean,
        position_offset: 0,
    };
    let bbytes = synthetic_safetensors(&bcfg);
    let bweights = BertWeights::from_safetensors_bytes(&bbytes, bcfg).unwrap();
    let bgpu = GpuBertModel::from_weights(&ctx, &bweights).unwrap();

    let long_ids: Vec<u32> = (0..32).map(|i| 2 + (i % 40)).collect();
    let long_mask = vec![1_u32; 32];
    let short_a = [3_u32, 7, 11, 0, 0];
    let short_a_m = [1_u32, 1, 1, 0, 0];
    let short_b = [5_u32, 9];
    let short_b_m = [1_u32, 1];
    let batch = [
        (long_ids.as_slice(), long_mask.as_slice()),
        (&short_a, &short_a_m),
        (&short_b, &short_b_m),
    ];

    let cpu_b = bweights.forward_batch_cpu(&batch).unwrap();
    let gpu_b = bgpu.forward_batch(&ctx, &batch).unwrap();
    for (c, g) in cpu_b.iter().zip(gpu_b.iter()) {
        assert!(max_abs_diff(c, g).unwrap() <= TOLERANCE);
    }

    let ncfg = NomicConfig {
        vocab_size: 48,
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 64,
        max_seq_len: 40,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::Mean,
    };
    let nbytes = synthetic_nomic_safetensors(&ncfg);
    let nweights = NomicWeights::from_safetensors_bytes(&nbytes, ncfg).unwrap();
    let ngpu = GpuNomicModel::from_weights(&ctx, &nweights).unwrap();
    let cpu_n = nweights.forward_batch_cpu(&batch).unwrap();
    let gpu_n = ngpu.forward_batch(&ctx, &batch).unwrap();
    for (c, g) in cpu_n.iter().zip(gpu_n.iter()) {
        assert!(max_abs_diff(c, g).unwrap() <= TOLERANCE);
    }

    let mcfg = ModernBertConfig {
        vocab_size: 48,
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_kv_heads: 4,
        intermediate_size: 64,
        max_seq_len: 40,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::LastToken,
        is_causal: true,
    };
    let mbytes = synthetic_modernbert_safetensors(&mcfg);
    let mweights = ModernBertWeights::from_safetensors_bytes(&mbytes, mcfg).unwrap();
    let mgpu = GpuModernBertModel::from_weights(&ctx, &mweights).unwrap();
    let cpu_m = mweights.forward_batch_cpu(&batch).unwrap();
    let gpu_m = mgpu.forward_batch(&ctx, &batch).unwrap();
    for (c, g) in cpu_m.iter().zip(gpu_m.iter()) {
        assert!(max_abs_diff(c, g).unwrap() <= TOLERANCE);
    }
}

#[test]
fn gpu_context_adapter_selector_matches_active_adapter_and_rejects_missing() {
    let default_ctx = GpuContext::from_adapter_selector(None).unwrap();
    let backend_name = format!("{:?}", default_ctx.adapter_info.backend);
    let selected = GpuContext::from_adapter_selector(Some(&backend_name)).unwrap();
    assert_eq!(
        selected.adapter_info.backend,
        default_ctx.adapter_info.backend
    );
    assert!(GpuContext::from_adapter_selector(Some("definitely-missing-gpu-9999")).is_err());
}

#[test]
fn matmul_bias_i4_packed_matches_cpu_golden() {
    let ctx = shared_ctx();
    for (m, k, n) in [(3_usize, 32_usize, 13_usize), (7, 64, 71), (19, 96, 128)] {
        let a_data: Vec<f32> = (0..m * k)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
            .collect();
        let bias_data: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();

        let a = Tensor::from_slice(&a_data, vec![m, k]).unwrap();
        let b = Tensor::from_slice(&b_data, vec![k, n]).unwrap();
        let bias = Tensor::from_slice(&bias_data, vec![n]).unwrap();
        let (packed, scales, _) = pack_i4_matrix_row_major(&b, I4_GROUP_SIZE).unwrap();

        let expected =
            matmul_bias_i4_cpu(&a, &packed, &scales, I4_GROUP_SIZE, k, n, &bias).unwrap();
        let actual =
            matmul_bias_i4_gpu(&ctx, &a, &packed, &scales, I4_GROUP_SIZE, k, n, &bias).unwrap();
        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
        assert!(
            diff <= TOLERANCE,
            "matmul_bias_i4 ({m}, {k}, {n}): diff={diff} > {TOLERANCE}"
        );
    }
}

#[test]
fn modernbert_gqa_and_i4_match_cpu_golden() {
    let ctx = shared_ctx();
    let cfg = ModernBertConfig {
        vocab_size: 48,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 128,
        max_seq_len: 24,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::LastToken,
        is_causal: true,
    };
    let bytes = synthetic_modernbert_safetensors(&cfg);
    let weights = ModernBertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();

    let gpu_f32 = GpuModernBertModel::from_weights(&ctx, &weights).unwrap();
    let gpu_i4 =
        GpuModernBertModel::from_weights_with_precision(&ctx, &weights, WeightPrecision::I4Packed)
            .unwrap();

    let ids_a = [2_u32, 8, 17, 4, 0, 0];
    let mask_a = [1_u32, 1, 1, 1, 0, 0];
    let ids_b = [3_u32, 11, 19, 25, 9, 6];
    let mask_b = [1_u32, 1, 1, 1, 1, 1];
    let batch = [(&ids_a[..], &mask_a[..]), (&ids_b[..], &mask_b[..])];

    let cpu = weights.forward_batch_cpu(&batch).unwrap();
    let out_f32 = gpu_f32.forward_batch(&ctx, &batch).unwrap();
    let out_i4 = gpu_i4.forward_batch(&ctx, &batch).unwrap();

    for (c, g) in cpu.iter().zip(out_f32.iter()) {
        let diff = max_abs_diff(c, g).unwrap();
        assert!(diff <= TOLERANCE, "modernbert GQA F32 diff={diff}");
    }
    for (c, q) in cpu.iter().zip(out_i4.iter()) {
        let cos: f32 = c.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
        assert!(cos > 0.96, "modernbert GQA I4 cos={cos} <= 0.96");
    }

    let q_t = Tensor::from_slice(&vec![0.1_f32; 5 * 64], vec![5, 64]).unwrap();
    let k_t = Tensor::from_slice(&vec![0.05_f32; 5 * 32], vec![5, 32]).unwrap();
    let v_t = Tensor::from_slice(&vec![0.2_f32; 5 * 32], vec![5, 32]).unwrap();
    let mask = [1_u32, 1, 1, 1, 0];
    let exp_gqa = multi_head_attention_with_causal_cpu(&q_t, &k_t, &v_t, &mask, 4, true).unwrap();
    let act_gqa = attention_gqa_with_causal_gpu(&ctx, &q_t, &k_t, &v_t, &mask, 4, 2, true).unwrap();
    assert!(max_abs_diff(exp_gqa.as_slice(), act_gqa.as_slice()).unwrap() <= TOLERANCE);
}

#[test]
fn paged_attention_gqa_matches_cpu_golden() {
    let ctx = shared_ctx();
    let num_pages = 6_usize;
    let num_heads = 4_usize;
    let num_kv_heads = 2_usize;
    let head_dim = 16_usize;
    let q_hidden = num_heads * head_dim;
    let page_stride = num_kv_heads * KV_PAGE_SIZE * head_dim;

    let mut alloc = PagedBlockAllocator::new(num_pages).unwrap();
    let _ = alloc.allocate_for_seq(1, 20).unwrap().to_vec();
    let _ = alloc.fork_prefix(1, 2, 1).unwrap().to_vec();
    let _ = alloc.allocate_for_seq(2, 18).unwrap().to_vec();
    let (block_tables, max_blocks) = alloc.block_table_matrix(&[1, 2]).unwrap();
    let context_lens = [20_u32, 18_u32];

    let k_cache: Vec<f32> = (0..num_pages * page_stride)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let v_cache: Vec<f32> = (0..num_pages * page_stride)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
        .collect();
    let q_data: Vec<f32> = (0..2 * q_hidden)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.08)
        .collect();
    let q = Tensor::from_slice(&q_data, vec![2, q_hidden]).unwrap();

    let expected = paged_attention_gqa_cpu(
        &q,
        &k_cache,
        &v_cache,
        &block_tables,
        &context_lens,
        num_heads,
        num_kv_heads,
        head_dim,
        max_blocks,
        KV_PAGE_SIZE,
    )
    .unwrap();
    let actual = attention_paged_gqa_gpu(
        &ctx,
        &q,
        &k_cache,
        &v_cache,
        &block_tables,
        &context_lens,
        num_heads,
        num_kv_heads,
        head_dim,
        max_blocks,
    )
    .unwrap();
    let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
    assert!(diff <= TOLERANCE, "paged_attention_gqa diff={diff}");
}

#[test]
fn unnormalized_pooling_preserves_raw_logits_across_models() {
    let ctx = shared_ctx();
    let bcfg = BertConfig {
        vocab_size: 48,
        hidden_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        intermediate_size: 64,
        max_position_embeddings: 24,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Cls,
        position_offset: 0,
    };
    let bbytes = synthetic_safetensors(&bcfg);
    let bweights = BertWeights::from_safetensors_bytes(&bbytes, bcfg).unwrap();
    let bgpu = GpuBertModel::from_weights(&ctx, &bweights).unwrap();

    let ids = [2_u32, 7, 13, 4];
    let mask = [1_u32, 1, 1, 1];
    let batch = [(&ids[..], &mask[..])];

    let cpu_raw = bweights.forward_batch_cpu_with_norm(&batch, false).unwrap();
    let gpu_raw = bgpu.forward_batch_with_norm(&ctx, &batch, false).unwrap();
    let norm_sq: f32 = cpu_raw[0].iter().map(|v| v * v).sum();
    assert!(
        (norm_sq - 1.0).abs() > 0.1,
        "expected unnormalized norm^2 != 1.0, got {norm_sq}"
    );
    assert!(max_abs_diff(&cpu_raw[0], &gpu_raw[0]).unwrap() <= TOLERANCE);

    let mcfg = ModernBertConfig {
        vocab_size: 48,
        hidden_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 64,
        max_seq_len: 24,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::Mean,
        is_causal: false,
    };
    let mbytes = synthetic_modernbert_safetensors(&mcfg);
    let mweights = ModernBertWeights::from_safetensors_bytes(&mbytes, mcfg).unwrap();
    let mgpu = GpuModernBertModel::from_weights(&ctx, &mweights).unwrap();
    let m_cpu_raw = mweights.forward_batch_cpu_with_norm(&batch, false).unwrap();
    let m_gpu_raw = mgpu.forward_batch_with_norm(&ctx, &batch, false).unwrap();
    assert!(max_abs_diff(&m_cpu_raw[0], &m_gpu_raw[0]).unwrap() <= TOLERANCE);
}

#[test]
fn reshape_and_cache_and_causal_paged_decode_match_cpu_golden() {
    let ctx = shared_ctx();
    let num_pages = 4_usize;
    let num_kv_heads = 2_usize;
    let head_dim = 16_usize;
    let page_stride = num_kv_heads * KV_PAGE_SIZE * head_dim;
    let kv_hidden = num_kv_heads * head_dim;

    let num_tokens = 5_usize;
    let k_src: Vec<f32> = (0..num_tokens * kv_hidden)
        .map(|i| (i as f32) * 0.1 - 3.0)
        .collect();
    let v_src: Vec<f32> = (0..num_tokens * kv_hidden)
        .map(|i| (i as f32) * -0.08 + 1.5)
        .collect();
    let slot_mapping = [3_u32, 17, 15, 32, 48];

    let mut cpu_k = vec![0.0_f32; num_pages * page_stride];
    let mut cpu_v = vec![0.0_f32; num_pages * page_stride];
    let mut gpu_k = vec![0.0_f32; num_pages * page_stride];
    let mut gpu_v = vec![0.0_f32; num_pages * page_stride];

    reshape_and_cache_cpu(
        &k_src,
        &v_src,
        &slot_mapping,
        num_kv_heads,
        head_dim,
        KV_PAGE_SIZE,
        &mut cpu_k,
        &mut cpu_v,
    )
    .unwrap();
    reshape_and_cache_gpu(
        &ctx,
        &k_src,
        &v_src,
        &slot_mapping,
        num_kv_heads,
        head_dim,
        &mut gpu_k,
        &mut gpu_v,
    )
    .unwrap();
    assert!(max_abs_diff(&cpu_k, &gpu_k).unwrap() <= TOLERANCE);
    assert!(max_abs_diff(&cpu_v, &gpu_v).unwrap() <= TOLERANCE);

    let cfg = ModernBertConfig {
        vocab_size: 48,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 128,
        max_seq_len: 40,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::LastToken,
        is_causal: true,
    };
    let bytes = synthetic_modernbert_safetensors(&cfg);
    let weights = ModernBertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
    let decoder = GpuCausalDecoder::from_weights(&ctx, &weights).unwrap();

    let prompt_1: Vec<u32> = (0..18).map(|i| 2 + (i % 40)).collect();
    let sampling = SamplingParams {
        max_tokens: 4,
        seed: 7,
        ..SamplingParams::default()
    };
    let cpu_logits = weights.next_token_logits_cpu(&prompt_1).unwrap();
    let gpu_logits = decoder.next_token_logits_gpu(&ctx, &prompt_1).unwrap();
    assert!(
        max_abs_diff(&cpu_logits, &gpu_logits).unwrap() <= TOLERANCE,
        "logits mismatch between CPU golden and GPU causal decoder"
    );

    let cpu_gen_1 = weights.generate_cpu(&prompt_1, sampling, None).unwrap();
    let gpu_gen_1 = decoder.generate(&ctx, &prompt_1, sampling, None).unwrap();
    assert_eq!(cpu_gen_1, gpu_gen_1);

    let mut prompt_2 = prompt_1[..17].to_vec();
    prompt_2.push(9);
    let cpu_gen_2 = weights.generate_cpu(&prompt_2, sampling, None).unwrap();
    let gpu_gen_2 = decoder.generate(&ctx, &prompt_2, sampling, None).unwrap();
    assert_eq!(cpu_gen_2, gpu_gen_2);
}

#[test]
fn causal_decoder_retains_multiple_lru_prefixes_and_caps_context() {
    let ctx = shared_ctx();
    let cfg = ModernBertConfig {
        vocab_size: 64,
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
    let bytes = synthetic_modernbert_safetensors(&cfg);
    let weights = ModernBertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
    let decoder =
        GpuCausalDecoder::from_weights_with_context(&ctx, &weights, WeightPrecision::F32, 48)
            .unwrap();
    assert_eq!(decoder.max_context_len().unwrap(), 48);

    let sampling = SamplingParams {
        max_tokens: 3,
        seed: 1,
        ..SamplingParams::default()
    };
    let prompt_a: Vec<u32> = (0..18).map(|i| 4 + (i % 20)).collect();
    let prompt_b: Vec<u32> = (0..18).map(|i| 28 + (i % 20)).collect();

    assert_eq!(
        decoder.generate(&ctx, &prompt_a, sampling, None).unwrap(),
        weights.generate_cpu(&prompt_a, sampling, None).unwrap()
    );
    assert_eq!(decoder.cached_prefix_count().unwrap(), 1);

    assert_eq!(
        decoder.generate(&ctx, &prompt_b, sampling, None).unwrap(),
        weights.generate_cpu(&prompt_b, sampling, None).unwrap()
    );
    assert_eq!(decoder.cached_prefix_count().unwrap(), 2);

    let mut prompt_a_followup = prompt_a[..17].to_vec();
    prompt_a_followup.push(55);
    assert_eq!(
        decoder
            .generate(&ctx, &prompt_a_followup, sampling, None)
            .unwrap(),
        weights
            .generate_cpu(&prompt_a_followup, sampling, None)
            .unwrap()
    );

    let mut prompt_b_followup = prompt_b[..17].to_vec();
    prompt_b_followup.push(58);
    assert_eq!(
        decoder
            .generate(&ctx, &prompt_b_followup, sampling, None)
            .unwrap(),
        weights
            .generate_cpu(&prompt_b_followup, sampling, None)
            .unwrap()
    );
    assert_eq!(decoder.cached_prefix_count().unwrap(), 2);
}

#[test]
fn residual_rms_norm_fused_and_argmax_vocab_match_cpu_golden() {
    let ctx = shared_ctx();
    let a = Tensor::from_slice(
        &(0..192)
            .map(|i| (i as f32) * 0.03 - 2.0)
            .collect::<Vec<_>>(),
        vec![3, 64],
    )
    .unwrap();
    let b = Tensor::from_slice(
        &(0..192)
            .map(|i| ((i % 7) as f32) * 0.1 - 0.3)
            .collect::<Vec<_>>(),
        vec![3, 64],
    )
    .unwrap();
    let w = Tensor::from_slice(
        &(0..64).map(|i| 0.8 + (i as f32) * 0.01).collect::<Vec<_>>(),
        vec![64],
    )
    .unwrap();

    let (cpu_sum, cpu_norm) = residual_rms_norm_fused_cpu(&a, &b, &w, 1e-5).unwrap();
    let (gpu_sum, gpu_norm) = residual_rms_norm_fused_gpu(&ctx, &a, &b, &w, 1e-5).unwrap();
    assert!(max_abs_diff(cpu_sum.as_slice(), gpu_sum.as_slice()).unwrap() <= TOLERANCE);
    assert!(max_abs_diff(cpu_norm.as_slice(), gpu_norm.as_slice()).unwrap() <= TOLERANCE);

    let rows = 3_usize;
    let cols = 777_usize;
    let logits: Vec<f32> = (0..rows * cols)
        .map(|i| ((i % 97) as f32) * 0.13 - if i == 512 || i == 1100 { -50.0 } else { 0.0 })
        .collect();
    let expected = argmax_vocab_cpu(&logits, rows, cols).unwrap();
    let actual = argmax_vocab_gpu(&ctx, &logits, rows, cols).unwrap();
    assert_eq!(expected, actual);
}

#[test]
fn reshape_and_cache_f16_and_paged_attention_f16_match_cpu_golden() {
    let ctx = shared_ctx();
    let num_pages = 4_usize;
    let num_heads = 4_usize;
    let num_kv_heads = 2_usize;
    let head_dim = 16_usize;
    let kv_hidden = num_kv_heads * head_dim;
    let page_stride_f32 = num_kv_heads * KV_PAGE_SIZE * head_dim;
    let page_stride_u32 = page_stride_f32 / 2;

    let num_tokens = 20_usize;
    let k_src: Vec<f32> = (0..num_tokens * kv_hidden)
        .map(|i| ((i % 29) as f32) * 0.05 - 0.7)
        .collect();
    let v_src: Vec<f32> = (0..num_tokens * kv_hidden)
        .map(|i| ((i % 23) as f32) * 0.06 - 0.6)
        .collect();
    let slots_s0: Vec<u32> = (0..18).collect();
    let slots_s1: Vec<u32> = vec![32, 33];
    let mut all_slots = slots_s0.clone();
    all_slots.extend_from_slice(&slots_s1);

    let mut cpu_k = vec![0.0_f32; num_pages * page_stride_f32];
    let mut cpu_v = vec![0.0_f32; num_pages * page_stride_f32];
    reshape_and_cache_cpu(
        &k_src,
        &v_src,
        &all_slots,
        num_kv_heads,
        head_dim,
        KV_PAGE_SIZE,
        &mut cpu_k,
        &mut cpu_v,
    )
    .unwrap();

    let mut gpu_k_f16 = vec![0_u32; num_pages * page_stride_u32];
    let mut gpu_v_f16 = vec![0_u32; num_pages * page_stride_u32];
    reshape_and_cache_f16_gpu(
        &ctx,
        &k_src,
        &v_src,
        &all_slots,
        num_kv_heads,
        head_dim,
        &mut gpu_k_f16,
        &mut gpu_v_f16,
    )
    .unwrap();

    let q = Tensor::from_slice(
        &(0..2 * num_heads * head_dim)
            .map(|i| ((i % 19) as f32) * 0.04 - 0.3)
            .collect::<Vec<_>>(),
        vec![2, num_heads * head_dim],
    )
    .unwrap();
    let block_tables = vec![0_u32, 1, 2, 0];
    let context_lens = vec![18_u32, 2];

    let expected = paged_attention_gqa_cpu(
        &q,
        &cpu_k,
        &cpu_v,
        &block_tables,
        &context_lens,
        num_heads,
        num_kv_heads,
        head_dim,
        2,
        KV_PAGE_SIZE,
    )
    .unwrap();
    let actual = attention_paged_f16_gpu(
        &ctx,
        &q,
        &gpu_k_f16,
        &gpu_v_f16,
        &block_tables,
        &context_lens,
        num_heads,
        num_kv_heads,
        head_dim,
        2,
    )
    .unwrap();
    let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
    assert!(diff <= 2e-3, "fp16 paged attention diff={diff}");
}

#[test]
fn causal_decoder_batched_decode_and_f16_kv_match_cpu_golden() {
    let ctx = shared_ctx();
    let cfg = ModernBertConfig {
        vocab_size: 48,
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
    let bytes = synthetic_modernbert_safetensors(&cfg);
    let weights = ModernBertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();

    let decoder_f32 = GpuCausalDecoder::from_weights(&ctx, &weights).unwrap();
    let decoder_f16 = GpuCausalDecoder::from_weights_full(
        &ctx,
        &weights,
        WeightPrecision::F32,
        KvCachePrecision::F16,
        64,
    )
    .unwrap();

    let p0: Vec<u32> = (0..19).map(|i| 2 + (i % 40)).collect();
    let p1: Vec<u32> = vec![4, 7, 11, 15, 22];
    let mut p2 = p0[..17].to_vec();
    p2.push(31);

    let sampling = SamplingParams {
        max_tokens: 4,
        seed: 42,
        ..SamplingParams::default()
    };

    let cpu_out: Vec<Vec<u32>> = [&p0[..], &p1[..], &p2[..]]
        .into_iter()
        .map(|p| weights.generate_cpu(p, sampling, None).unwrap())
        .collect();
    let gpu_batch_f32 = decoder_f32
        .generate_batch(&ctx, &[&p0, &p1, &p2], sampling, None)
        .unwrap();
    assert_eq!(cpu_out, gpu_batch_f32);

    let gpu_logits_f16 = decoder_f16.next_token_logits_gpu(&ctx, &p0).unwrap();
    let cpu_logits = weights.next_token_logits_cpu(&p0).unwrap();
    assert!(max_abs_diff(&cpu_logits, &gpu_logits_f16).unwrap() <= 5e-3);
    assert_eq!(
        decoder_f16
            .generate_batch(&ctx, &[&p0, &p1], sampling, None)
            .unwrap(),
        cpu_out[..2].to_vec()
    );
}

#[test]
fn flash_decoding_splitk_and_maxsim_match_cpu_golden() {
    let ctx = shared_ctx();
    let num_pages = 12_usize;
    let num_heads = 4_usize;
    let num_kv_heads = 2_usize;
    let head_dim = 16_usize;
    let kv_hidden = num_kv_heads * head_dim;
    let page_stride = num_kv_heads * KV_PAGE_SIZE * head_dim;

    let mut alloc = PagedBlockAllocator::new(num_pages).unwrap();
    let t0 = alloc.allocate_for_seq(1, 150).unwrap().to_vec();
    let t1 = alloc.allocate_for_seq(2, 12).unwrap().to_vec();
    let (bt_matrix, max_blocks) = alloc.block_table_matrix(&[1, 2]).unwrap();

    let mut k_cache = vec![0.0_f32; num_pages * page_stride];
    let mut v_cache = vec![0.0_f32; num_pages * page_stride];
    let mut slots = Vec::with_capacity(162);
    for pos in 0..150 {
        slots.push((t0[pos / KV_PAGE_SIZE] * KV_PAGE_SIZE + pos % KV_PAGE_SIZE) as u32);
    }
    for pos in 0..12 {
        slots.push((t1[pos / KV_PAGE_SIZE] * KV_PAGE_SIZE + pos % KV_PAGE_SIZE) as u32);
    }
    let k_src: Vec<f32> = (0..162 * kv_hidden)
        .map(|i| ((i % 37) as f32) * 0.03 - 0.5)
        .collect();
    let v_src: Vec<f32> = (0..162 * kv_hidden)
        .map(|i| ((i % 31) as f32) * 0.04 - 0.6)
        .collect();
    reshape_and_cache_gpu(
        &ctx,
        &k_src,
        &v_src,
        &slots,
        num_kv_heads,
        head_dim,
        &mut k_cache,
        &mut v_cache,
    )
    .unwrap();

    let q = Tensor::from_slice(
        &(0..2 * num_heads * head_dim)
            .map(|i| ((i % 23) as f32) * 0.05 - 0.5)
            .collect::<Vec<_>>(),
        vec![2, num_heads * head_dim],
    )
    .unwrap();
    let ctx_lens = vec![150_u32, 12];
    let expected = paged_attention_gqa_cpu(
        &q,
        &k_cache,
        &v_cache,
        &bt_matrix,
        &ctx_lens,
        num_heads,
        num_kv_heads,
        head_dim,
        max_blocks,
        KV_PAGE_SIZE,
    )
    .unwrap();
    let actual = attention_paged_splitk_gpu(
        &ctx,
        &q,
        &k_cache,
        &v_cache,
        &bt_matrix,
        &ctx_lens,
        num_heads,
        num_kv_heads,
        head_dim,
        max_blocks,
        4,
    )
    .unwrap();
    let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
    assert!(diff <= TOLERANCE, "flash-decoding splitk diff={diff}");

    let q_len = 5_usize;
    let num_docs = 3_usize;
    let max_doc_len = 7_usize;
    let dim = 32_usize;
    let q_vecs: Vec<f32> = (0..q_len * dim)
        .map(|i| ((i % 17) as f32) * 0.07 - 0.5)
        .collect();
    let docs_vecs: Vec<f32> = (0..num_docs * max_doc_len * dim)
        .map(|i| ((i % 29) as f32) * 0.04 - 0.4)
        .collect();
    let doc_lens = vec![7_usize, 3, 5];
    let exp_ms = maxsim_cpu(&q_vecs, q_len, &docs_vecs, &doc_lens, max_doc_len, dim).unwrap();
    let act_ms = maxsim_gpu(
        &ctx,
        &q_vecs,
        q_len,
        &docs_vecs,
        &doc_lens,
        max_doc_len,
        dim,
    )
    .unwrap();
    assert!(max_abs_diff(&exp_ms, &act_ms).unwrap() <= TOLERANCE);
}

#[test]
fn speculative_decoder_and_pipeline_sharding_match_cpu_golden() {
    let ctx = shared_ctx();
    let cfg = ModernBertConfig {
        vocab_size: 48,
        hidden_size: 64,
        num_hidden_layers: 4,
        num_attention_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 128,
        max_seq_len: 64,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        pooling: PoolingStrategy::LastToken,
        is_causal: true,
    };
    let target_bytes = synthetic_modernbert_safetensors(&cfg);
    let target_weights =
        ModernBertWeights::from_safetensors_bytes(&target_bytes, cfg.clone()).unwrap();
    let target_dec = Arc::new(GpuCausalDecoder::from_weights(&ctx, &target_weights).unwrap());

    let prompt = [2_u32, 7, 13, 19, 25];
    let greedy = SamplingParams {
        max_tokens: 6,
        seed: 1,
        ..SamplingParams::default()
    };
    let expected_gen = target_weights.generate_cpu(&prompt, greedy, None).unwrap();

    // 1. Self-speculative exact draft achieves 100% acceptance in fewer target passes.
    let spec_exact = SpeculativeDecoder::new(
        ctx.clone(),
        target_dec.clone(),
        ctx.clone(),
        target_dec.clone(),
        3,
    )
    .unwrap();
    let (spec_out, stats) = spec_exact.generate(&prompt, 6, None).unwrap();
    assert_eq!(spec_out, expected_gen);
    assert_eq!(stats.accepted_draft_tokens, stats.proposed_draft_tokens);
    assert!(stats.target_passes < 6);

    // 2. Divergent quantized draft rejects mismatches gracefully and still matches CPU golden.
    let mut div_cfg = cfg.clone();
    div_cfg.num_hidden_layers = 1;
    let div_bytes = synthetic_modernbert_safetensors(&div_cfg);
    let div_weights = ModernBertWeights::from_safetensors_bytes(&div_bytes, div_cfg).unwrap();
    let div_dec = Arc::new(
        GpuCausalDecoder::from_weights_with_precision(
            &ctx,
            &div_weights,
            WeightPrecision::I4Packed,
        )
        .unwrap(),
    );
    let spec_div =
        SpeculativeDecoder::new(ctx.clone(), div_dec, ctx.clone(), target_dec, 3).unwrap();
    let (div_out, _) = spec_div.generate(&prompt, 6, None).unwrap();
    assert_eq!(div_out, expected_gen);

    // 3. Multi-context PipelineCausalDecoder shards 4 layers across [ctx0, ctx1] cleanly.
    let ctx2 = Arc::new(GpuContext::new().expect("second wgpu context"));
    let pipeline = PipelineCausalDecoder::from_weights(
        &[ctx.clone(), ctx2],
        &target_weights,
        WeightPrecision::F32,
    )
    .unwrap();
    assert_eq!(pipeline.shard_count(), 2);
    assert_eq!(pipeline.shards()[0].layer_range(), &(0..2));
    assert_eq!(pipeline.shards()[1].layer_range(), &(2..4));

    let cpu_logits = target_weights.next_token_logits_cpu(&prompt).unwrap();
    let pipe_logits = pipeline.next_token_logits_gpu(&prompt).unwrap();
    assert!(max_abs_diff(&cpu_logits, &pipe_logits).unwrap() <= TOLERANCE);
    let pipe_gen = pipeline.generate(&prompt, greedy, None).unwrap();
    assert_eq!(pipe_gen, expected_gen);
}

fn synthetic_vit_safetensors(
    cfg: &VitConfig,
    with_pre_ln: bool,
    proj_dim: Option<usize>,
) -> Vec<u8> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let seq = cfg.seq_len();
    let make_tensor = |shape: Vec<usize>, seed: f32| -> (Vec<usize>, Vec<f32>) {
        let len: usize = shape.iter().product();
        let vals = (0..len)
            .map(|i| (((i % 13) as f32) - 6.0) * 0.025 + seed)
            .collect();
        (shape, vals)
    };
    let mut raw: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let (s, d) = make_tensor(
        vec![h, cfg.num_channels, cfg.patch_size, cfg.patch_size],
        0.02,
    );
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
    if cfg.use_cls_token {
        raw.push((
            "vision_model.embeddings.class_embedding".into(),
            vec![h],
            vec![0.04; h],
        ));
    }
    let (s, d) = make_tensor(vec![seq, h], -0.01);
    raw.push((
        "vision_model.embeddings.position_embedding.weight".into(),
        s,
        d,
    ));
    if with_pre_ln {
        raw.push((
            "vision_model.pre_layrnorm.weight".into(),
            vec![h],
            vec![1.05; h],
        ));
        raw.push((
            "vision_model.pre_layrnorm.bias".into(),
            vec![h],
            vec![-0.02; h],
        ));
    }
    for i in 0..cfg.num_hidden_layers {
        let p = format!("vision_model.encoder.layers.{i}");
        raw.push((format!("{p}.layer_norm1.weight"), vec![h], vec![1.0; h]));
        raw.push((format!("{p}.layer_norm1.bias"), vec![h], vec![0.01; h]));
        for (proj, seed) in [
            ("self_attn.q_proj", 0.01),
            ("self_attn.k_proj", -0.015),
            ("self_attn.v_proj", 0.02),
            ("self_attn.out_proj", 0.01),
        ] {
            let (s, d) = make_tensor(vec![h, h], seed);
            raw.push((format!("{p}.{proj}.weight"), s, d));
            raw.push((format!("{p}.{proj}.bias"), vec![h], vec![0.005; h]));
        }
        raw.push((format!("{p}.layer_norm2.weight"), vec![h], vec![1.0; h]));
        raw.push((format!("{p}.layer_norm2.bias"), vec![h], vec![-0.01; h]));
        let (s1, d1) = make_tensor(vec![inter, h], 0.015);
        raw.push((format!("{p}.mlp.fc1.weight"), s1, d1));
        raw.push((format!("{p}.mlp.fc1.bias"), vec![inter], vec![0.02; inter]));
        let (s2, d2) = make_tensor(vec![h, inter], -0.01);
        raw.push((format!("{p}.mlp.fc2.weight"), s2, d2));
        raw.push((format!("{p}.mlp.fc2.bias"), vec![h], vec![0.01; h]));
    }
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
    if let Some(pd) = proj_dim {
        let (s, d) = make_tensor(vec![pd, h], 0.03);
        raw.push(("visual_projection.weight".into(), s, d));
    }

    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = raw
        .into_iter()
        .map(|(n, s, v)| (n, s, v.into_iter().flat_map(f32::to_le_bytes).collect()))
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

#[test]
fn vit_vision_encoder_matches_cpu_golden_across_precisions() {
    let ctx = shared_ctx();
    let img: Vec<f32> = (0..3 * 8 * 8)
        .map(|i| ((i % 29) as f32) * 0.04 - 0.5)
        .collect();

    // 1. CLIP-style ViT (CLS + pre_layernorm + visual_projection)
    let clip_cfg = VitConfig {
        image_size: 8,
        patch_size: 4,
        num_channels: 3,
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 64,
        layer_norm_eps: 1e-6,
        use_cls_token: true,
        pooling: PoolingStrategy::Cls,
    };
    let clip_bytes = synthetic_vit_safetensors(&clip_cfg, true, Some(16));
    let clip_weights = VitWeights::from_safetensors_bytes(&clip_bytes, clip_cfg).unwrap();
    let clip_cpu = clip_weights.forward_image_cpu(&img).unwrap();

    for (prec, tol) in [
        (WeightPrecision::F32, TOLERANCE),
        (WeightPrecision::F16Packed, 5e-3),
    ] {
        let gpu = GpuVitModel::from_weights_with_precision(&ctx, &clip_weights, prec).unwrap();
        let out = gpu.forward_image(&ctx, &img).unwrap();
        assert_eq!(out.len(), 16);
        let diff = max_abs_diff(&clip_cpu, &out).unwrap();
        assert!(diff <= tol, "CLIP ViT {prec:?} diff={diff} > {tol}");
    }
    let clip_i8 =
        GpuVitModel::from_weights_with_precision(&ctx, &clip_weights, WeightPrecision::I8Packed)
            .unwrap();
    let clip_i8_out = clip_i8.forward_image(&ctx, &img).unwrap();
    let cos_i8: f32 = clip_cpu.iter().zip(&clip_i8_out).map(|(a, b)| a * b).sum();
    assert!(cos_i8 >= 0.99, "CLIP ViT I8 cosine={cos_i8}");

    // 2. SigLIP-style ViT (no CLS token, Mean pooling, no projection)
    let sig_cfg = VitConfig {
        image_size: 8,
        patch_size: 4,
        num_channels: 3,
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 64,
        layer_norm_eps: 1e-6,
        use_cls_token: false,
        pooling: PoolingStrategy::Mean,
    };
    let sig_bytes = synthetic_vit_safetensors(&sig_cfg, false, None);
    let sig_weights = VitWeights::from_safetensors_bytes(&sig_bytes, sig_cfg).unwrap();
    let sig_cpu = sig_weights.forward_image_cpu(&img).unwrap();
    let sig_gpu = GpuVitModel::from_weights(&ctx, &sig_weights).unwrap();
    let sig_out = sig_gpu.forward_image(&ctx, &img).unwrap();
    assert_eq!(sig_out.len(), 32);
    assert!(max_abs_diff(&sig_cpu, &sig_out).unwrap() <= TOLERANCE);
}

#[test]
fn matmul_bias_q4_k_matches_cpu_golden() {
    let ctx = shared_ctx();
    let m = 3_usize;
    let k = 512_usize;
    let n = 67_usize;
    let a = Tensor::from_slice(
        &(0..m * k)
            .map(|i| (((i % 23) as f32) - 11.0) * 0.04)
            .collect::<Vec<_>>(),
        vec![m, k],
    )
    .unwrap();
    let bias = Tensor::from_slice(
        &(0..n)
            .map(|i| ((i % 9) as f32) * 0.05 - 0.2)
            .collect::<Vec<_>>(),
        vec![n],
    )
    .unwrap();

    let blocks_per_row = k / 256;
    let mut w_q4k = vec![0_u8; n * blocks_per_row * 144];
    for col in 0..n {
        for b in 0..blocks_per_row {
            let off = (col * blocks_per_row + b) * 144;
            w_q4k[off..off + 2].copy_from_slice(&f32_to_f16_bits(0.125).to_le_bytes());
            w_q4k[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(0.0625).to_le_bytes());
            let sc: [u8; 8] = [1, 2, 3, 4, 17, 19, 21, 23];
            let mn: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
            for j in 0..4 {
                w_q4k[off + 4 + j] = (sc[j] & 0x3f) | ((sc[j + 4] >> 4) << 6);
                w_q4k[off + 4 + j + 4] = (mn[j] & 0x3f) | ((mn[j + 4] >> 4) << 6);
                w_q4k[off + 4 + j + 8] = (sc[j + 4] & 0x0f) | ((mn[j + 4] & 0x0f) << 4);
            }
            for i in 0..128 {
                let lo = ((col + b + i) % 15) as u8;
                let hi = ((col * 3 + b + i) % 15) as u8;
                w_q4k[off + 16 + i] = lo | (hi << 4);
            }
        }
    }

    let expected = matmul_bias_q4_k_cpu(&a, &w_q4k, &bias, n).unwrap();
    let actual = matmul_bias_q4_k_gpu(&ctx, &a, &w_q4k, n, &bias).unwrap();
    let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
    assert!(diff <= TOLERANCE, "matmul_bias_q4_k diff={diff}");
}

#[test]
fn matmul_bias_q4_k_large_and_padded_shapes_match_cpu_golden() {
    use embedroute_core::pack_q4_k_matrix_row_major;
    let ctx = shared_ctx();
    for &(m, k, n) in &[(10, 768, 2304), (10, 3072, 768), (10, 1536, 384)] {
        let w_data: Vec<f32> = (0..(k * n))
            .map(|i| ((i as f32) * 0.0317).sin() * 0.25)
            .collect();
        let w_tensor = Tensor::from_slice(&w_data, vec![k, n]).unwrap();
        let packed_words = pack_q4_k_matrix_row_major(&w_tensor).unwrap();
        let packed_bytes: Vec<u8> = packed_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let a = Tensor::from_slice(
            &(0..m * k)
                .map(|i| ((i as f32) * 0.071).cos() * 0.5)
                .collect::<Vec<_>>(),
            vec![m, k],
        )
        .unwrap();
        let bias = Tensor::from_slice(
            &(0..n).map(|i| ((i % 7) as f32) * 0.01).collect::<Vec<_>>(),
            vec![n],
        )
        .unwrap();
        let expected = matmul_bias_q4_k_cpu(&a, &packed_bytes, &bias, n).unwrap();
        let actual = matmul_bias_q4_k_gpu(&ctx, &a, &packed_bytes, n, &bias).unwrap();
        let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
        assert!(
            diff <= 1e-3,
            "q4_k mismatch for shape=({m},{k},{n}) on {:?}: diff={diff}",
            ctx.adapter_info.backend
        );
    }

    // Regression check for non-256 inner dim (e.g. BERT/MiniLM 384-dim) and full
    // straight-line scale/min unpacking avoiding FXC /O3 DX12 miscompilation.
    let (m, k, n) = (6_usize, 384_usize, 384_usize);
    let w_data: Vec<f32> = (0..(k * n))
        .map(|i| ((i as f32) * 0.097).sin() * 0.12)
        .collect();
    let w_tensor = Tensor::from_slice(&w_data, vec![k, n]).unwrap();
    let packed_words = pack_q4_k_matrix_row_major(&w_tensor).unwrap();
    let packed_bytes: Vec<u8> = packed_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let a_data: Vec<f32> = (0..(m * k))
        .map(|i| ((i as f32) * 0.17).sin() * 0.5)
        .collect();
    let mut a_pad = vec![0.0_f32; m * 512];
    for r in 0..m {
        a_pad[r * 512..r * 512 + k].copy_from_slice(&a_data[r * k..(r + 1) * k]);
    }
    let bias = Tensor::from_slice(
        &(0..n).map(|i| ((i % 13) as f32) * 0.01).collect::<Vec<_>>(),
        vec![n],
    )
    .unwrap();
    let expected = matmul_bias_q4_k_cpu(
        &Tensor::from_slice(&a_pad, vec![m, 512]).unwrap(),
        &packed_bytes,
        &bias,
        n,
    )
    .unwrap();
    let kernel = embedroute_gpu::dispatch::CompiledKernel::new(
        &ctx,
        "q4k-padded-regression",
        wgpu::include_wgsl!("../src/shaders/matmul_bias_q4_k.wgsl"),
    );
    let params =
        embedroute_gpu::buffer::uniform_buffer(&ctx, "p", &[m as u32, n as u32, k as u32, 2_u32]);
    let ab = embedroute_gpu::buffer::storage_read_f32(&ctx, "a", &a_data);
    let wb = embedroute_gpu::buffer::storage_read_u32(&ctx, "w", &packed_words);
    let bb = embedroute_gpu::buffer::storage_read_f32(&ctx, "b", bias.as_slice());
    let cb = embedroute_gpu::buffer::storage_rw_buffer(&ctx, "c", (m * n * 4) as u64);
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    kernel.encode(
        &ctx,
        &mut enc,
        "q4k",
        &[&params, &ab, &wb, &bb, &cb],
        [n.div_ceil(64) as u32, m.div_ceil(4) as u32, 1],
    );
    ctx.queue.submit(Some(enc.finish()));
    let gpu_out = embedroute_gpu::buffer::readback_f32(&ctx, &cb, m * n).unwrap();
    let diff = max_abs_diff(expected.as_slice(), &gpu_out).unwrap();
    assert!(
        diff <= 1e-4,
        "q4_k padded regression failed on {:?}: diff={diff}",
        ctx.adapter_info.backend
    );
}

#[test]
fn pack_q4_k_roundtrip_and_sample_masked_gpu_work() {
    use embedroute_core::{JsonMaskState, TensorShape, pack_q4_k_matrix_row_major};
    use embedroute_gpu::{SampleMaskedRequest, sample_masked_gpu};

    let ctx = GpuContext::new().expect("GPU context required");

    let k = 256_usize;
    let n = 8_usize;
    let w_data: Vec<f32> = (0..(k * n))
        .map(|i| ((i as f32) * 0.071).sin() * 0.5)
        .collect();
    let w_tensor = Tensor::new(w_data, TensorShape::new(vec![k, n]).unwrap()).unwrap();
    let packed_words = pack_q4_k_matrix_row_major(&w_tensor).unwrap();
    let packed_bytes: Vec<u8> = packed_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(packed_bytes.len(), n * 144);
    let a = Tensor::new(
        (0..k).map(|i| ((i as f32) * 0.13).cos()).collect(),
        TensorShape::new(vec![1, k]).unwrap(),
    )
    .unwrap();
    let bias = Tensor::new(vec![0.1; n], TensorShape::new(vec![n]).unwrap()).unwrap();
    let expected = matmul_bias_q4_k_cpu(&a, &packed_bytes, &bias, n).unwrap();
    let actual = matmul_bias_q4_k_gpu(&ctx, &a, &packed_bytes, n, &bias).unwrap();
    let diff = max_abs_diff(expected.as_slice(), actual.as_slice()).unwrap();
    assert!(diff <= TOLERANCE, "packed q4_k gpu diff={diff}");

    let pieces = vec![
        "{".to_string(),
        "bad".to_string(),
        "\"k\"".to_string(),
        ":1}".to_string(),
        "</s>".to_string(),
    ];
    let state = JsonMaskState::new();
    let allow = state.allow_bitset(&pieces, Some(4));
    let logits = [1.0_f32, 10.0, 0.2, 0.1, 9.0];
    let picked = sample_masked_gpu(
        &ctx,
        &SampleMaskedRequest {
            logits: &logits,
            rows: 1,
            cols: 5,
            allow_bits: Some(&allow),
            seen_bits: None,
            inv_temp: None,
            rep_penalty: 1.0,
            seed: 1,
            step: 0,
        },
    )
    .unwrap();
    assert_eq!(picked, vec![0]);

    let seen = [1_u32 << 1];
    let pen_logits = [2.0_f32, 3.0, 1.0, 0.0, 0.0];
    let picked_pen = sample_masked_gpu(
        &ctx,
        &SampleMaskedRequest {
            logits: &pen_logits,
            rows: 1,
            cols: 5,
            allow_bits: None,
            seen_bits: Some(&seen),
            inv_temp: None,
            rep_penalty: 2.0,
            seed: 1,
            step: 0,
        },
    )
    .unwrap();
    assert_eq!(picked_pen, vec![0]);
}

#[test]
fn fa2_d128_varlen_matches_cpu_bidirectional_and_causal_gqa() {
    use bytemuck::{Pod, Zeroable};
    use embedroute_gpu::{buffer, dispatch::CompiledKernel};

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct AttnParams {
        total_tokens: u32,
        hidden_size: u32,
        num_heads: u32,
        head_dim: u32,
        is_causal: u32,
        num_kv_heads: u32,
        kv_hidden: u32,
        _pad2: u32,
    }

    let ctx = GpuContext::new().expect("GPU context required");
    if !ctx.supports_shader_f16 {
        eprintln!("skipping fa2_d128 test: adapter lacks SHADER_F16");
        return;
    }

    let kernel = CompiledKernel::new(
        &ctx,
        "test-fa2-d128",
        wgpu::include_wgsl!("../src/shaders/attention_fa2_d128.wgsl"),
    );

    // Ragged multi-sequence batch spanning >1 BQ=16 block and crossing sequence boundaries inside a block.
    let seq_lens = [19_usize, 5, 33];
    let total_tokens: usize = seq_lens.iter().sum();
    let mut cu_seqlens = vec![0_u32];
    let mut token_seq_idx = Vec::with_capacity(total_tokens);
    for (sid, &len) in seq_lens.iter().enumerate() {
        for _ in 0..len {
            token_seq_idx.push(sid as u32);
        }
        cu_seqlens.push(token_seq_idx.len() as u32);
    }

    let head_dim = 128_usize;
    let num_heads = 4_usize;
    let num_kv_heads = 2_usize;
    let hidden = num_heads * head_dim;
    let kv_hidden = num_kv_heads * head_dim;
    let q: Vec<f32> = (0..(total_tokens * hidden))
        .map(|i| ((i as f32) * 0.037).sin() * 0.6)
        .collect();
    let k: Vec<f32> = (0..(total_tokens * kv_hidden))
        .map(|i| ((i as f32) * 0.053).cos() * 0.6)
        .collect();
    let v: Vec<f32> = (0..(total_tokens * kv_hidden))
        .map(|i| ((i as f32) * 0.029).sin() * 0.5)
        .collect();

    let byte_len = (total_tokens * hidden * 4) as u64;
    let q_buf = buffer::storage_read_f32(&ctx, "q", &q);
    let k_buf = buffer::storage_read_f32(&ctx, "k", &k);
    let v_buf = buffer::storage_read_f32(&ctx, "v", &v);
    let cu_buf = buffer::storage_read_u32(&ctx, "cu", &cu_seqlens);
    let idx_buf = buffer::storage_read_u32(&ctx, "idx", &token_seq_idx);
    let out_buf = buffer::storage_rw_buffer(&ctx, "out", byte_len);
    let staging = buffer::staging_read_buffer(&ctx, "staging", byte_len);

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let group_size = num_heads / num_kv_heads;

    for is_causal in [0_u32, 1_u32] {
        let params = AttnParams {
            total_tokens: total_tokens as u32,
            hidden_size: hidden as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            is_causal,
            num_kv_heads: num_kv_heads as u32,
            kv_hidden: kv_hidden as u32,
            _pad2: 0,
        };
        let p_buf = buffer::uniform_buffer(&ctx, "params", &params);
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        kernel.encode(
            &ctx,
            &mut enc,
            "fa2-d128",
            &[&p_buf, &q_buf, &k_buf, &v_buf, &cu_buf, &idx_buf, &out_buf],
            [(total_tokens as u32).div_ceil(16), num_heads as u32, 1],
        );
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, byte_len);
        ctx.queue.submit(Some(enc.finish()));
        let actual: Vec<f32> = buffer::map_readback_pod_range(&ctx, &staging, byte_len).unwrap();

        let mut expected = vec![0.0_f32; total_tokens * hidden];
        for qi in 0..total_tokens {
            let sid = token_seq_idx[qi] as usize;
            let s_start = cu_seqlens[sid] as usize;
            let s_end = if is_causal != 0 {
                (qi + 1).min(cu_seqlens[sid + 1] as usize)
            } else {
                cu_seqlens[sid + 1] as usize
            };
            for h in 0..num_heads {
                let kvh = h / group_size;
                let mut scores = Vec::with_capacity(s_end - s_start);
                let mut max_s = f32::NEG_INFINITY;
                for ki in s_start..s_end {
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot += q[qi * hidden + h * head_dim + d]
                            * k[ki * kv_hidden + kvh * head_dim + d];
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut sum_e = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0_f32;
                    for (j, ki) in (s_start..s_end).enumerate() {
                        acc += (scores[j] / sum_e) * v[ki * kv_hidden + kvh * head_dim + d];
                    }
                    expected[qi * hidden + h * head_dim + d] = acc;
                }
            }
        }
        let diff = max_abs_diff(&expected, &actual).unwrap();
        assert!(
            diff <= 2e-3,
            "fa2_d128 is_causal={is_causal} max_abs_diff={diff}"
        );
    }
}

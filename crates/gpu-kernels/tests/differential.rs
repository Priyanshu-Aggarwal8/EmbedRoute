use embedroute_core::{
    Tensor, gelu_cpu, layer_norm_cpu, matmul_cpu, max_abs_diff, softmax_cpu, vec_add_cpu,
};
use embedroute_gpu::{GpuContext, gelu_gpu, layer_norm_gpu, matmul_gpu, softmax_gpu, vec_add_gpu};

const TOLERANCE: f32 = 1e-4;

#[test]
fn vec_add_matches_cpu_golden_across_lengths() {
    let ctx = GpuContext::new().expect("wgpu adapter should initialize");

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
    let ctx = GpuContext::new().expect("wgpu adapter should initialize");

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
fn gelu_matches_cpu_golden_across_shapes() {
    let ctx = GpuContext::new().expect("wgpu adapter should initialize");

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
    let ctx = GpuContext::new().expect("wgpu adapter should initialize");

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
    let ctx = GpuContext::new().expect("wgpu adapter should initialize");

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

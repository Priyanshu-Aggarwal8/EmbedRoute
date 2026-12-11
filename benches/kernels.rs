use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use embedroute_core::{Tensor, matmul_cpu, vec_add_cpu};
use embedroute_gpu::{GpuContext, matmul_gpu};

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
    }
}

criterion_group!(benches, bench_kernels);
criterion_main!(benches);

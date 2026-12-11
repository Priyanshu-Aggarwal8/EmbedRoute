use crate::{CoreError, Tensor, TensorShape};

const SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_COEFF: f32 = 0.044_715;

pub fn vec_add_cpu(a: &[f32], b: &[f32]) -> Result<Vec<f32>, CoreError> {
    if a.len() != b.len() {
        return Err(CoreError::LengthMismatch {
            left: a.len(),
            right: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(x, y)| x + y).collect())
}

pub fn matmul_cpu(a: &Tensor, b: &Tensor) -> Result<Tensor, CoreError> {
    let (m, k_left) = a.dims_2d()?;
    let (k_right, n) = b.dims_2d()?;
    if k_left != k_right {
        return Err(CoreError::MatmulDimMismatch {
            left_k: k_left,
            right_k: k_right,
        });
    }

    let a_data = a.as_slice();
    let b_data = b.as_slice();
    let mut out = vec![0.0_f32; m * n];

    for i in 0..m {
        let a_row = &a_data[i * k_left..(i + 1) * k_left];
        let out_row = &mut out[i * n..(i + 1) * n];
        for (k, &a_ik) in a_row.iter().enumerate() {
            let b_row = &b_data[k * n..(k + 1) * n];
            for (c_ij, &b_kj) in out_row.iter_mut().zip(b_row.iter()) {
                *c_ij += a_ik * b_kj;
            }
        }
    }

    Tensor::new(out, TensorShape::new(vec![m, n])?)
}

pub fn gelu_cpu(x: &Tensor) -> Result<Tensor, CoreError> {
    let out: Vec<f32> = x
        .as_slice()
        .iter()
        .map(|&v| {
            let inner = (SQRT_2_OVER_PI * (v + GELU_COEFF * v * v * v)).clamp(-10.0, 10.0);
            0.5 * v * (1.0 + inner.tanh())
        })
        .collect();
    Tensor::new(out, x.shape().clone())
}

pub fn softmax_cpu(x: &Tensor) -> Result<Tensor, CoreError> {
    let (rows, cols) = x.dims_2d()?;
    let data = x.as_slice();
    let mut out = vec![0.0_f32; rows * cols];

    for r in 0..rows {
        let row_in = &data[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];

        let max_val = row_in.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        for (dst, &src) in row_out.iter_mut().zip(row_in.iter()) {
            let e = (src - max_val).exp();
            *dst = e;
            sum += e;
        }
        let inv_sum = 1.0 / sum;
        for dst in row_out.iter_mut() {
            *dst *= inv_sum;
        }
    }

    Tensor::new(out, x.shape().clone())
}

pub fn layer_norm_cpu(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f32,
) -> Result<Tensor, CoreError> {
    let (rows, cols) = x.dims_2d()?;
    let gamma_len = gamma.dims_1d()?;
    let beta_len = beta.dims_1d()?;
    if gamma_len != cols {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols,
            actual: gamma_len,
        });
    }
    if beta_len != cols {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols,
            actual: beta_len,
        });
    }

    let data = x.as_slice();
    let g = gamma.as_slice();
    let b = beta.as_slice();
    let mut out = vec![0.0_f32; rows * cols];
    let inv_cols = 1.0 / (cols as f32);

    for r in 0..rows {
        let row_in = &data[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];

        let mean = row_in.iter().sum::<f32>() * inv_cols;
        let var = row_in
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            * inv_cols;
        let inv_std = 1.0 / (var + eps).sqrt();

        for c in 0..cols {
            row_out[c] = (row_in[c] - mean) * inv_std * g[c] + b[c];
        }
    }

    Tensor::new(out, x.shape().clone())
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32, CoreError> {
    if a.len() != b.len() {
        return Err(CoreError::LengthMismatch {
            left: a.len(),
            right: b.len(),
        });
    }
    Ok(a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec_add_cpu_adds_elementwise() {
        let out = vec_add_cpu(&[1.0, -2.5, 3.0], &[0.5, 2.5, -1.0]).unwrap();
        assert_eq!(out, vec![1.5, 0.0, 2.0]);
    }

    #[test]
    fn matmul_cpu_multiplies_rectangular_matrices() {
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let b = Tensor::from_slice(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]).unwrap();
        let c = matmul_cpu(&a, &b).unwrap();
        assert_eq!(c.shape().dims(), &[2, 2]);
        assert_eq!(c.as_slice(), &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_cpu_rejects_inner_dim_mismatch() {
        let a = Tensor::from_slice(&[1.0; 6], vec![2, 3]).unwrap();
        let b = Tensor::from_slice(&[1.0; 4], vec![2, 2]).unwrap();
        assert_eq!(
            matmul_cpu(&a, &b),
            Err(CoreError::MatmulDimMismatch {
                left_k: 3,
                right_k: 2,
            })
        );
    }

    #[test]
    fn gelu_cpu_handles_zero_positive_and_extreme_values() {
        let x = Tensor::from_slice(&[-50.0, 0.0, 1.0, 50.0], vec![1, 4]).unwrap();
        let y = gelu_cpu(&x).unwrap();
        assert!(y.as_slice()[0].abs() < 1e-4);
        assert!(y.as_slice()[1].abs() < 1e-6);
        assert!((y.as_slice()[2] - 0.841_192).abs() < 1e-4);
        assert!((y.as_slice()[3] - 50.0).abs() < 1e-4);
    }

    #[test]
    fn softmax_cpu_is_shift_invariant_and_sums_to_one() {
        let x = Tensor::from_slice(
            &[1000.0, 1001.0, 1002.0, -1000.0, -999.0, -998.0],
            vec![2, 3],
        )
        .unwrap();
        let y = softmax_cpu(&x).unwrap();
        let s = y.as_slice();
        assert!((s[0..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((s[3..6].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(max_abs_diff(&s[0..3], &s[3..6]).unwrap() < 1e-6);
    }

    #[test]
    fn layer_norm_cpu_normalizes_and_applies_affine_params() {
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], vec![1, 4]).unwrap();
        let gamma = Tensor::from_slice(&[2.0; 4], vec![4]).unwrap();
        let beta = Tensor::from_slice(&[0.5; 4], vec![4]).unwrap();
        let y = layer_norm_cpu(&x, &gamma, &beta, 1e-5).unwrap();
        let mean = y.as_slice().iter().sum::<f32>() / 4.0;
        assert!((mean - 0.5).abs() < 1e-5);
    }

    #[test]
    fn max_abs_diff_detects_delta() {
        let delta = max_abs_diff(&[1.0, 2.0], &[1.0, 2.25]).unwrap();
        assert!((delta - 0.25).abs() < 1e-6);
    }
}

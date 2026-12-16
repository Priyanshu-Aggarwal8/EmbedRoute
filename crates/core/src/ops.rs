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

pub fn add_bias_cpu(x: &Tensor, bias: &Tensor) -> Result<Tensor, CoreError> {
    let (rows, cols) = x.dims_2d()?;
    let b_len = bias.dims_1d()?;
    if b_len != cols {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols,
            actual: b_len,
        });
    }
    let data = x.as_slice();
    let b = bias.as_slice();
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let src = &data[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c] = src[c] + b[c];
        }
    }
    Tensor::new(out, x.shape().clone())
}

pub fn transpose_2d_cpu(x: &Tensor) -> Result<Tensor, CoreError> {
    let (rows, cols) = x.dims_2d()?;
    let src = x.as_slice();
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    Tensor::new(out, TensorShape::new(vec![cols, rows])?)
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

pub fn matmul_bias_cpu(a: &Tensor, b: &Tensor, bias: &Tensor) -> Result<Tensor, CoreError> {
    let mm = matmul_cpu(a, b)?;
    add_bias_cpu(&mm, bias)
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

pub fn rms_norm_cpu(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, CoreError> {
    let (rows, cols) = x.dims_2d()?;
    let w_len = weight.dims_1d()?;
    if w_len != cols {
        return Err(CoreError::ParamLengthMismatch {
            expected: cols,
            actual: w_len,
        });
    }

    let data = x.as_slice();
    let w = weight.as_slice();
    let mut out = vec![0.0_f32; rows * cols];
    let inv_cols = 1.0 / (cols as f32);

    for r in 0..rows {
        let row_in = &data[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let sq_mean = row_in.iter().map(|&v| v * v).sum::<f32>() * inv_cols;
        let inv_rms = 1.0 / (sq_mean + eps).sqrt();
        for c in 0..cols {
            row_out[c] = row_in[c] * inv_rms * w[c];
        }
    }

    Tensor::new(out, x.shape().clone())
}

pub fn multi_head_attention_cpu(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attention_mask: &[u32],
    num_heads: usize,
) -> Result<Tensor, CoreError> {
    multi_head_attention_with_causal_cpu(q, k, v, attention_mask, num_heads, false)
}

pub fn multi_head_attention_with_causal_cpu(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attention_mask: &[u32],
    num_heads: usize,
    is_causal: bool,
) -> Result<Tensor, CoreError> {
    let (seq_len, hidden) = q.dims_2d()?;
    let (k_seq, kv_hidden) = k.dims_2d()?;
    if k_seq != seq_len || v.dims_2d()? != (seq_len, kv_hidden) {
        return Err(CoreError::InvalidConfig(
            "k and v must share [seq_len, kv_hidden] shape matching q seq_len".to_string(),
        ));
    }
    if attention_mask.len() != seq_len {
        return Err(CoreError::LengthMismatch {
            left: attention_mask.len(),
            right: seq_len,
        });
    }
    if num_heads == 0
        || !hidden.is_multiple_of(num_heads)
        || kv_hidden == 0
        || !hidden.is_multiple_of(kv_hidden)
    {
        return Err(CoreError::InvalidConfig(format!(
            "hidden_size {hidden}, kv_hidden {kv_hidden}, and num_heads {num_heads} incompatible"
        )));
    }

    let head_dim = hidden / num_heads;
    let kv_heads = kv_hidden / head_dim;
    let kv_group = num_heads / kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_data = q.as_slice();
    let k_data = k.as_slice();
    let v_data = v.as_slice();
    let mut out = vec![0.0_f32; seq_len * hidden];

    for h in 0..num_heads {
        let head_offset = h * head_dim;
        let kv_offset = (h / kv_group) * head_dim;
        for qi in 0..seq_len {
            let mut scores = vec![f32::NEG_INFINITY; seq_len];
            let q_row = &q_data[qi * hidden + head_offset..qi * hidden + head_offset + head_dim];
            for ki in 0..seq_len {
                if attention_mask[ki] == 0 || (is_causal && ki > qi) {
                    continue;
                }
                let k_row =
                    &k_data[ki * kv_hidden + kv_offset..ki * kv_hidden + kv_offset + head_dim];
                let dot: f32 = q_row.iter().zip(k_row.iter()).map(|(a, b)| a * b).sum();
                scores[ki] = dot * scale;
            }

            let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if max_score == f32::NEG_INFINITY {
                continue;
            }
            let mut sum = 0.0_f32;
            for s in &mut scores {
                if *s == f32::NEG_INFINITY {
                    *s = 0.0;
                } else {
                    let e = (*s - max_score).exp();
                    *s = e;
                    sum += e;
                }
            }
            let inv_sum = 1.0 / sum.max(1e-12);
            let out_slice =
                &mut out[qi * hidden + head_offset..qi * hidden + head_offset + head_dim];
            for (ki, &prob) in scores.iter().enumerate() {
                if prob == 0.0 {
                    continue;
                }
                let p = prob * inv_sum;
                let v_row =
                    &v_data[ki * kv_hidden + kv_offset..ki * kv_hidden + kv_offset + head_dim];
                for (dst, &val) in out_slice.iter_mut().zip(v_row.iter()) {
                    *dst += p * val;
                }
            }
        }
    }

    Tensor::new(out, TensorShape::new(vec![seq_len, hidden])?)
}

pub fn l2_normalize_cpu(vec: &[f32]) -> Vec<f32> {
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    vec.iter().map(|x| x / norm).collect()
}

pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7c00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - unbiased);
        return sign | ((m as u16) & 0x03ff);
    }
    let rounded_mant = mant + 0x0000_1000;
    if (rounded_mant & 0x0080_0000) != 0 {
        let next_exp = unbiased + 1;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((unbiased as u16) << 10) | ((rounded_mant >> 13) as u16)
}

pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127_i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant != 0 {
            (mant << 13) | 0x0040_0000
        } else {
            0
        };
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }
    let f_exp = exp + (127 - 15);
    f32::from_bits(sign | (f_exp << 23) | (mant << 13))
}

pub fn pack_f16_matrix_row_major(b: &Tensor) -> Result<(Vec<u32>, usize), CoreError> {
    let (k, n) = b.dims_2d()?;
    let n_pairs = n.div_ceil(2);
    let data = b.as_slice();
    let mut packed = Vec::with_capacity(k * n_pairs);

    for r in 0..k {
        let row = &data[r * n..(r + 1) * n];
        for pair in 0..n_pairs {
            let lo = f32_to_f16_bits(row[pair * 2]) as u32;
            let hi = if pair * 2 + 1 < n {
                f32_to_f16_bits(row[pair * 2 + 1]) as u32
            } else {
                0
            };
            packed.push(lo | (hi << 16));
        }
    }
    Ok((packed, n_pairs))
}

pub fn matmul_bias_f16_cpu(
    a: &Tensor,
    b_packed: &[u32],
    k: usize,
    n: usize,
    bias: &Tensor,
) -> Result<Tensor, CoreError> {
    let n_pairs = n.div_ceil(2);
    let expected = k * n_pairs;
    if b_packed.len() != expected {
        return Err(CoreError::ParamLengthMismatch {
            expected,
            actual: b_packed.len(),
        });
    }
    let mut b_f32 = Vec::with_capacity(k * n);
    for r in 0..k {
        let row = &b_packed[r * n_pairs..(r + 1) * n_pairs];
        for (pair_idx, &word) in row.iter().enumerate() {
            b_f32.push(f16_bits_to_f32((word & 0xffff) as u16));
            if pair_idx * 2 + 1 < n {
                b_f32.push(f16_bits_to_f32((word >> 16) as u16));
            }
        }
    }
    let b_tensor = Tensor::new(b_f32, TensorShape::new(vec![k, n])?)?;
    matmul_bias_cpu(a, &b_tensor, bias)
}

pub fn pack_i8_matrix_row_major(b: &Tensor) -> Result<(Vec<u32>, Vec<f32>, usize), CoreError> {
    let (k, n) = b.dims_2d()?;
    let n_quads = n.div_ceil(4);
    let data = b.as_slice();
    let mut scales = vec![0.0_f32; n];

    for r in 0..k {
        let row = &data[r * n..(r + 1) * n];
        for (c, &val) in row.iter().enumerate() {
            let abs_v = val.abs();
            if abs_v > scales[c] {
                scales[c] = abs_v;
            }
        }
    }
    for s in &mut scales {
        if *s > 0.0 {
            *s /= 127.0;
        }
    }

    let mut packed = Vec::with_capacity(k * n_quads);
    for r in 0..k {
        let row = &data[r * n..(r + 1) * n];
        for quad in 0..n_quads {
            let mut word = 0_u32;
            for lane in 0..4 {
                let c = quad * 4 + lane;
                if c < n && scales[c] > 0.0 {
                    let q = (row[c] / scales[c]).round().clamp(-127.0, 127.0) as i8;
                    word |= u32::from(q as u8) << (lane * 8);
                }
            }
            packed.push(word);
        }
    }
    Ok((packed, scales, n_quads))
}

pub fn matmul_bias_i8_cpu(
    a: &Tensor,
    b_packed: &[u32],
    scales: &[f32],
    k: usize,
    n: usize,
    bias: &Tensor,
) -> Result<Tensor, CoreError> {
    if scales.len() != n {
        return Err(CoreError::ParamLengthMismatch {
            expected: n,
            actual: scales.len(),
        });
    }
    let n_quads = n.div_ceil(4);
    let expected = k * n_quads;
    if b_packed.len() != expected {
        return Err(CoreError::ParamLengthMismatch {
            expected,
            actual: b_packed.len(),
        });
    }
    let mut b_f32 = Vec::with_capacity(k * n);
    for r in 0..k {
        let row = &b_packed[r * n_quads..(r + 1) * n_quads];
        for (quad_idx, &word) in row.iter().enumerate() {
            for lane in 0..4 {
                let c = quad_idx * 4 + lane;
                if c < n {
                    let byte = ((word >> (lane * 8)) & 0xff) as u8;
                    let q = byte as i8 as f32;
                    b_f32.push(q * scales[c]);
                }
            }
        }
    }
    let b_tensor = Tensor::new(b_f32, TensorShape::new(vec![k, n])?)?;
    matmul_bias_cpu(a, &b_tensor, bias)
}

pub const I4_GROUP_SIZE: usize = 32;

pub fn pack_i4_matrix_row_major(
    b: &Tensor,
    group_size: usize,
) -> Result<(Vec<u32>, Vec<f32>, usize), CoreError> {
    let (k, n) = b.dims_2d()?;
    if group_size == 0 {
        return Err(CoreError::InvalidConfig(
            "group_size must be non-zero".to_string(),
        ));
    }
    let n_octs = n.div_ceil(8);
    let num_groups = k.div_ceil(group_size);
    let data = b.as_slice();
    let mut scales = vec![0.0_f32; num_groups * n];

    for grp in 0..num_groups {
        let r_start = grp * group_size;
        let r_end = (r_start + group_size).min(k);
        let s_row = &mut scales[grp * n..(grp + 1) * n];
        for r in r_start..r_end {
            let row = &data[r * n..(r + 1) * n];
            for c in 0..n {
                s_row[c] = s_row[c].max(row[c].abs());
            }
        }
        for s in s_row.iter_mut() {
            if *s > 0.0 {
                *s /= 7.0;
            }
        }
    }

    let mut packed = Vec::with_capacity(k * n_octs);
    for r in 0..k {
        let grp = r / group_size;
        let row = &data[r * n..(r + 1) * n];
        let s_row = &scales[grp * n..(grp + 1) * n];
        for oct in 0..n_octs {
            let mut word = 0_u32;
            for lane in 0..8 {
                let c = oct * 8 + lane;
                let q = if c < n && s_row[c] > 0.0 {
                    (row[c] / s_row[c]).round().clamp(-7.0, 7.0) as i32
                } else {
                    0
                };
                word |= u32::try_from(q + 8).unwrap_or(8) << (lane * 4);
            }
            packed.push(word);
        }
    }
    Ok((packed, scales, n_octs))
}

pub fn matmul_bias_i4_cpu(
    a: &Tensor,
    b_packed: &[u32],
    scales: &[f32],
    group_size: usize,
    k: usize,
    n: usize,
    bias: &Tensor,
) -> Result<Tensor, CoreError> {
    if group_size == 0 {
        return Err(CoreError::InvalidConfig(
            "group_size must be non-zero".to_string(),
        ));
    }
    let num_groups = k.div_ceil(group_size);
    let expected_scales = num_groups * n;
    if scales.len() != expected_scales {
        return Err(CoreError::ParamLengthMismatch {
            expected: expected_scales,
            actual: scales.len(),
        });
    }
    let n_octs = n.div_ceil(8);
    let expected = k * n_octs;
    if b_packed.len() != expected {
        return Err(CoreError::ParamLengthMismatch {
            expected,
            actual: b_packed.len(),
        });
    }
    let mut b_f32 = Vec::with_capacity(k * n);
    for r in 0..k {
        let grp = r / group_size;
        let row = &b_packed[r * n_octs..(r + 1) * n_octs];
        let s_row = &scales[grp * n..(grp + 1) * n];
        for (oct_idx, &word) in row.iter().enumerate() {
            for lane in 0..8 {
                let c = oct_idx * 8 + lane;
                if c < n {
                    let nibble = ((word >> (lane * 4)) & 0xf) as i32 - 8;
                    b_f32.push((nibble as f32) * s_row[c]);
                }
            }
        }
    }
    let b_tensor = Tensor::new(b_f32, TensorShape::new(vec![k, n])?)?;
    matmul_bias_cpu(a, &b_tensor, bias)
}

pub fn rope_cpu(x: &Tensor, head_dim: usize, base_theta: f32) -> Result<Tensor, CoreError> {
    rope_with_offset_cpu(x, head_dim, base_theta, 0)
}

pub fn rope_with_offset_cpu(
    x: &Tensor,
    head_dim: usize,
    base_theta: f32,
    start_pos: usize,
) -> Result<Tensor, CoreError> {
    let (seq_len, hidden) = x.dims_2d()?;
    if head_dim == 0 || !head_dim.is_multiple_of(2) || !hidden.is_multiple_of(head_dim) {
        return Err(CoreError::InvalidConfig(format!(
            "hidden {hidden} and even head_dim {head_dim} incompatible for RoPE"
        )));
    }
    let num_heads = hidden / head_dim;
    let half = head_dim / 2;
    let src = x.as_slice();
    let mut out = vec![0.0_f32; seq_len * hidden];

    for seq_i in 0..seq_len {
        let pos = start_pos + seq_i;
        for h in 0..num_heads {
            let base = seq_i * hidden + h * head_dim;
            for d in 0..half {
                let exponent = (2 * d) as f32 / (head_dim as f32);
                let theta = (pos as f32) * base_theta.powf(-exponent);
                let (sin_t, cos_t) = theta.sin_cos();
                let x0 = src[base + d];
                let x1 = src[base + d + half];
                out[base + d] = x0 * cos_t - x1 * sin_t;
                out[base + d + half] = x1 * cos_t + x0 * sin_t;
            }
        }
    }
    Tensor::new(out, x.shape().clone())
}

pub fn swiglu_cpu(gate: &Tensor, up: &Tensor) -> Result<Tensor, CoreError> {
    if gate.shape() != up.shape() {
        return Err(CoreError::LengthMismatch {
            left: gate.as_slice().len(),
            right: up.as_slice().len(),
        });
    }
    let out: Vec<f32> = gate
        .as_slice()
        .iter()
        .zip(up.as_slice().iter())
        .map(|(&g, &u)| {
            let clamped = g.clamp(-20.0, 20.0);
            let silu = g / (1.0 + (-clamped).exp());
            silu * u
        })
        .collect();
    Tensor::new(out, gate.shape().clone())
}

pub fn residual_rms_norm_fused_cpu(
    a: &Tensor,
    b: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor), CoreError> {
    if a.shape() != b.shape() {
        return Err(CoreError::LengthMismatch {
            left: a.as_slice().len(),
            right: b.as_slice().len(),
        });
    }
    let sum_data = vec_add_cpu(a.as_slice(), b.as_slice())?;
    let sum = Tensor::new(sum_data, a.shape().clone())?;
    let normed = rms_norm_cpu(&sum, weight, eps)?;
    Ok((sum, normed))
}

pub fn argmax_vocab_cpu(logits: &[f32], rows: usize, cols: usize) -> Result<Vec<u32>, CoreError> {
    if rows == 0 || cols == 0 {
        return Err(CoreError::InvalidConfig(
            "argmax_vocab_cpu requires non-zero rows and cols".to_string(),
        ));
    }
    let expected = rows * cols;
    if logits.len() != expected {
        return Err(CoreError::ParamLengthMismatch {
            expected,
            actual: logits.len(),
        });
    }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &logits[r * cols..(r + 1) * cols];
        let mut best_idx = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &val) in row.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_idx = c;
            }
        }
        out.push(best_idx as u32);
    }
    Ok(out)
}

pub fn maxsim_cpu(
    q: &[f32],
    q_len: usize,
    docs: &[f32],
    doc_lens: &[usize],
    max_doc_len: usize,
    dim: usize,
) -> Result<Vec<f32>, CoreError> {
    if q_len == 0 || dim == 0 || max_doc_len == 0 {
        return Err(CoreError::InvalidConfig(
            "maxsim_cpu requires non-zero q_len, max_doc_len, and dim".to_string(),
        ));
    }
    if q.len() != q_len * dim {
        return Err(CoreError::ParamLengthMismatch {
            expected: q_len * dim,
            actual: q.len(),
        });
    }
    let num_docs = doc_lens.len();
    if docs.len() != num_docs * max_doc_len * dim {
        return Err(CoreError::ParamLengthMismatch {
            expected: num_docs * max_doc_len * dim,
            actual: docs.len(),
        });
    }
    let mut out = Vec::with_capacity(num_docs);
    for (doc_id, &d_len) in doc_lens.iter().enumerate() {
        if d_len > max_doc_len {
            return Err(CoreError::InvalidConfig(format!(
                "doc_len {d_len} exceeds max_doc_len {max_doc_len}"
            )));
        }
        if d_len == 0 {
            out.push(0.0);
            continue;
        }
        let doc_base = doc_id * max_doc_len * dim;
        let mut total = 0.0_f32;
        for qt in 0..q_len {
            let q_vec = &q[qt * dim..(qt + 1) * dim];
            let mut best = f32::NEG_INFINITY;
            for dt in 0..d_len {
                let d_vec = &docs[doc_base + dt * dim..doc_base + (dt + 1) * dim];
                let dot: f32 = q_vec.iter().zip(d_vec.iter()).map(|(a, b)| a * b).sum();
                best = best.max(dot);
            }
            total += best;
        }
        out.push(total / q_len as f32);
    }
    Ok(out)
}

pub fn matmul_bias_q4_k_cpu(
    a: &Tensor,
    w_q4k_bytes: &[u8],
    bias: &Tensor,
    n_cols: usize,
) -> Result<Tensor, CoreError> {
    let (m, k) = a.dims_2d()?;
    if k == 0 || !k.is_multiple_of(256) {
        return Err(CoreError::InvalidConfig(format!(
            "Q4_K inner dimension k={k} must be a non-zero multiple of 256"
        )));
    }
    let bias_len = bias.dims_1d()?;
    if bias_len != n_cols {
        return Err(CoreError::ParamLengthMismatch {
            expected: n_cols,
            actual: bias_len,
        });
    }
    let blocks_per_row = k / 256;
    let expected_bytes = n_cols * blocks_per_row * 144;
    if w_q4k_bytes.len() != expected_bytes {
        return Err(CoreError::ParamLengthMismatch {
            expected: expected_bytes,
            actual: w_q4k_bytes.len(),
        });
    }
    let w_f32 = crate::gguf::decode_q4_k(w_q4k_bytes, n_cols * k);
    let a_s = a.as_slice();
    let b_s = bias.as_slice();
    let mut out = vec![0.0_f32; m * n_cols];
    for r in 0..m {
        let a_row = &a_s[r * k..(r + 1) * k];
        for col in 0..n_cols {
            let w_row = &w_f32[col * k..(col + 1) * k];
            let dot: f32 = a_row.iter().zip(w_row.iter()).map(|(x, w)| x * w).sum();
            out[r * n_cols + col] = dot + b_s[col];
        }
    }
    Tensor::new(out, TensorShape::new(vec![m, n_cols])?)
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
        assert!(matches!(
            matmul_cpu(&a, &b),
            Err(CoreError::MatmulDimMismatch {
                left_k: 3,
                right_k: 2,
            })
        ));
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
    fn rms_norm_cpu_normalizes_by_root_mean_square() {
        let x = Tensor::from_slice(&[3.0, 4.0, 0.0, 0.0], vec![2, 2]).unwrap();
        let w = Tensor::from_slice(&[1.0, 2.0], vec![2]).unwrap();
        let y = rms_norm_cpu(&x, &w, 1e-5).unwrap();
        let rms = (12.5_f32 + 1e-5).sqrt();
        assert!((y.as_slice()[0] - 3.0 / rms).abs() < 1e-5);
        assert!((y.as_slice()[1] - 8.0 / rms).abs() < 1e-5);
        assert!(y.as_slice()[2].abs() < 1e-6);
    }

    #[test]
    fn attention_cpu_ignores_masked_padding_positions() {
        let q = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
        let k = Tensor::from_slice(&[1.0, 0.0, 100.0, 100.0], vec![2, 2]).unwrap();
        let v = Tensor::from_slice(&[3.0, 4.0, 999.0, 999.0], vec![2, 2]).unwrap();
        let out = multi_head_attention_cpu(&q, &k, &v, &[1, 0], 1).unwrap();
        assert!(max_abs_diff(out.as_slice(), &[3.0, 4.0, 3.0, 4.0]).unwrap() < 1e-5);
    }

    #[test]
    fn max_abs_diff_detects_delta() {
        let delta = max_abs_diff(&[1.0, 2.0], &[1.0, 2.25]).unwrap();
        assert!((delta - 0.25).abs() < 1e-6);
    }

    #[test]
    fn f16_roundtrip_and_rope_preserve_norm() {
        for v in [-3.5_f32, -0.0, 0.0, 0.125, 1.0, 42.5] {
            let bits = f32_to_f16_bits(v);
            assert!((f16_bits_to_f32(bits) - v).abs() <= 1e-2);
        }
        let x =
            Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 0.5, -1.5, 2.5, 0.25], vec![2, 4]).unwrap();
        let rotated = rope_cpu(&x, 4, 10_000.0).unwrap();
        let norm_in: f32 = x.as_slice().iter().map(|v| v * v).sum();
        let norm_out: f32 = rotated.as_slice().iter().map(|v| v * v).sum();
        assert!((norm_in - norm_out).abs() < 1e-5);
    }

    #[test]
    fn swiglu_cpu_handles_gate_and_up() {
        let g = Tensor::from_slice(&[0.0, 2.0, -40.0], vec![1, 3]).unwrap();
        let u = Tensor::from_slice(&[5.0, 3.0, 2.0], vec![1, 3]).unwrap();
        let y = swiglu_cpu(&g, &u).unwrap();
        assert!(y.as_slice()[0].abs() < 1e-6);
        assert!((y.as_slice()[1] - (2.0 / (1.0 + (-2.0_f32).exp())) * 3.0).abs() < 1e-5);
        assert!(y.as_slice()[2].is_finite());
    }

    #[test]
    fn pack_i8_and_matmul_bias_i8_cpu_approximate_f32() {
        let a = Tensor::from_slice(&[1.0, -2.0, 0.5, 3.0, -1.0, 4.0], vec![2, 3]).unwrap();
        let b = Tensor::from_slice(
            &[0.5, -1.5, 2.0, 0.25, -0.75, 1.0, 3.0, -2.0, 0.5],
            vec![3, 3],
        )
        .unwrap();
        let bias = Tensor::from_slice(&[0.1, -0.2, 0.3], vec![3]).unwrap();
        let (packed, scales, n_quads) = pack_i8_matrix_row_major(&b).unwrap();
        assert_eq!(n_quads, 1);
        let q_out = matmul_bias_i8_cpu(&a, &packed, &scales, 3, 3, &bias).unwrap();
        let f_out = matmul_bias_cpu(&a, &b, &bias).unwrap();
        assert!(max_abs_diff(q_out.as_slice(), f_out.as_slice()).unwrap() < 0.05);
    }

    #[test]
    fn pack_i4_and_matmul_bias_i4_cpu_approximate_f32() {
        let a = Tensor::from_slice(&[1.0, -2.0, 0.5, 3.0, -1.0, 4.0], vec![2, 3]).unwrap();
        let b = Tensor::from_slice(
            &[0.5, -1.5, 2.0, 0.25, -0.75, 1.0, 3.0, -2.0, 0.5],
            vec![3, 3],
        )
        .unwrap();
        let bias = Tensor::from_slice(&[0.1, -0.2, 0.3], vec![3]).unwrap();
        let (packed, scales, n_octs) = pack_i4_matrix_row_major(&b, I4_GROUP_SIZE).unwrap();
        assert_eq!(n_octs, 1);
        let q_out = matmul_bias_i4_cpu(&a, &packed, &scales, I4_GROUP_SIZE, 3, 3, &bias).unwrap();
        let f_out = matmul_bias_cpu(&a, &b, &bias).unwrap();
        assert!(max_abs_diff(q_out.as_slice(), f_out.as_slice()).unwrap() < 0.85);
    }
}

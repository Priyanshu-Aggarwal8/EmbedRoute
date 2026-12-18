use std::path::Path;

use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::bert::{PoolingStrategy, load_tensor, load_tensor_optional, pool_cpu};
use crate::{
    CoreError, Tensor, TensorShape, l2_normalize_cpu, layer_norm_cpu, matmul_bias_cpu,
    multi_head_attention_cpu, rope_cpu, swiglu_cpu, transpose_2d_cpu, vec_add_cpu,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NomicConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    pub pooling: PoolingStrategy,
}

impl NomicConfig {
    pub fn nomic_embed_text_v1_5() -> Self {
        Self {
            vocab_size: 30_528,
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 3072,
            max_seq_len: 8192,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::Mean,
        }
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.hidden_size == 0 || self.num_attention_heads == 0 {
            return Err(CoreError::InvalidConfig(
                "hidden_size and num_attention_heads must be non-zero".to_string(),
            ));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(CoreError::InvalidConfig(format!(
                "hidden_size {} not divisible by num_attention_heads {}",
                self.hidden_size, self.num_attention_heads
            )));
        }
        let head_dim = self.hidden_size / self.num_attention_heads;
        if !head_dim.is_multiple_of(2) {
            return Err(CoreError::InvalidConfig(format!(
                "head_dim {head_dim} must be even for RoPE"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct NomicLayerWeights {
    pub w_q: Tensor,
    pub b_q: Tensor,
    pub w_k: Tensor,
    pub b_k: Tensor,
    pub w_v: Tensor,
    pub b_v: Tensor,
    pub w_o: Tensor,
    pub b_o: Tensor,
    pub attn_ln_gamma: Tensor,
    pub attn_ln_beta: Tensor,
    pub w_gate: Tensor,
    pub b_gate: Tensor,
    pub w_up: Tensor,
    pub b_up: Tensor,
    pub w_down: Tensor,
    pub b_down: Tensor,
    pub ffn_ln_gamma: Tensor,
    pub ffn_ln_beta: Tensor,
}

#[derive(Debug, Clone)]
pub struct NomicWeights {
    pub config: NomicConfig,
    pub word_embeddings: Tensor,
    pub token_type_embeddings: Tensor,
    pub emb_ln_gamma: Tensor,
    pub emb_ln_beta: Tensor,
    pub layers: Vec<NomicLayerWeights>,
}

impl NomicWeights {
    pub fn from_safetensors_file(
        path: impl AsRef<Path>,
        config: NomicConfig,
    ) -> Result<Self, CoreError> {
        let bytes = std::fs::read(path)?;
        Self::from_safetensors_bytes(&bytes, config)
    }

    pub fn from_safetensors_bytes(bytes: &[u8], config: NomicConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let st = SafeTensors::deserialize(bytes)?;
        let h = config.hidden_size;
        let inter = config.intermediate_size;

        let word_embeddings = load_tensor(
            &st,
            &[
                "embeddings.word_embeddings.weight",
                "nomic.embeddings.word_embeddings.weight",
            ],
            &[config.vocab_size, h],
        )?;
        let token_type_embeddings = load_tensor(
            &st,
            &[
                "embeddings.token_type_embeddings.weight",
                "nomic.embeddings.token_type_embeddings.weight",
            ],
            &[config.type_vocab_size, h],
        )?;
        let emb_ln_gamma =
            load_tensor(&st, &["emb_ln.weight", "embeddings.LayerNorm.weight"], &[h])?;
        let emb_ln_beta = load_tensor(&st, &["emb_ln.bias", "embeddings.LayerNorm.bias"], &[h])?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for idx in 0..config.num_hidden_layers {
            let load_linear = |suffix: &str, out_dim: usize, in_dim: usize| {
                let c1 = format!("encoder.layers.{idx}.{suffix}");
                let c2 = format!("encoder.layer.{idx}.{suffix}");
                let raw = load_tensor(&st, &[&c1, &c2], &[out_dim, in_dim])?;
                transpose_2d_cpu(&raw)
            };
            let load_vec = |suffix: &str, len: usize| {
                let c1 = format!("encoder.layers.{idx}.{suffix}");
                let c2 = format!("encoder.layer.{idx}.{suffix}");
                load_tensor(&st, &[&c1, &c2], &[len])
            };
            let load_bias = |suffix: &str, len: usize| -> Result<Tensor, CoreError> {
                let c1 = format!("encoder.layers.{idx}.{suffix}");
                let c2 = format!("encoder.layer.{idx}.{suffix}");
                match load_tensor_optional(&st, &[&c1, &c2], &[len])? {
                    Some(t) => Ok(t),
                    None => Ok(Tensor::zeros(TensorShape::new(vec![len])?)),
                }
            };

            let wqkv_c1 = format!("encoder.layers.{idx}.attn.Wqkv.weight");
            let wqkv_c2 = format!("encoder.layer.{idx}.attn.Wqkv.weight");
            let (w_q, w_k, w_v) = if let Some(wqkv) =
                load_tensor_optional(&st, &[&wqkv_c1, &wqkv_c2], &[3 * h, h])?
            {
                let chunk = h * h;
                let data = wqkv.as_slice();
                let shape = TensorShape::new(vec![h, h])?;
                let q = transpose_2d_cpu(&Tensor::new(data[0..chunk].to_vec(), shape.clone())?)?;
                let k = transpose_2d_cpu(&Tensor::new(
                    data[chunk..2 * chunk].to_vec(),
                    shape.clone(),
                )?)?;
                let v =
                    transpose_2d_cpu(&Tensor::new(data[2 * chunk..3 * chunk].to_vec(), shape)?)?;
                (q, k, v)
            } else {
                (
                    load_linear("attn.q_proj.weight", h, h)?,
                    load_linear("attn.k_proj.weight", h, h)?,
                    load_linear("attn.v_proj.weight", h, h)?,
                )
            };

            let bqkv_c1 = format!("encoder.layers.{idx}.attn.Wqkv.bias");
            let bqkv_c2 = format!("encoder.layer.{idx}.attn.Wqkv.bias");
            let (b_q, b_k, b_v) =
                if let Some(bqkv) = load_tensor_optional(&st, &[&bqkv_c1, &bqkv_c2], &[3 * h])? {
                    let data = bqkv.as_slice();
                    let shape = TensorShape::new(vec![h])?;
                    (
                        Tensor::new(data[0..h].to_vec(), shape.clone())?,
                        Tensor::new(data[h..2 * h].to_vec(), shape.clone())?,
                        Tensor::new(data[2 * h..3 * h].to_vec(), shape)?,
                    )
                } else {
                    (
                        load_bias("attn.q_proj.bias", h)?,
                        load_bias("attn.k_proj.bias", h)?,
                        load_bias("attn.v_proj.bias", h)?,
                    )
                };

            layers.push(NomicLayerWeights {
                w_q,
                b_q,
                w_k,
                b_k,
                w_v,
                b_v,
                w_o: load_linear("attn.out_proj.weight", h, h)?,
                b_o: load_bias("attn.out_proj.bias", h)?,
                attn_ln_gamma: load_vec("norm1.weight", h)?,
                attn_ln_beta: load_vec("norm1.bias", h)?,
                w_gate: load_linear("mlp.fc12.weight", inter, h)?,
                b_gate: load_bias("mlp.fc12.bias", inter)?,
                w_up: load_linear("mlp.fc11.weight", inter, h)?,
                b_up: load_bias("mlp.fc11.bias", inter)?,
                w_down: load_linear("mlp.fc2.weight", h, inter)?,
                b_down: load_bias("mlp.fc2.bias", h)?,
                ffn_ln_gamma: load_vec("norm2.weight", h)?,
                ffn_ln_beta: load_vec("norm2.bias", h)?,
            });
        }

        Ok(Self {
            config,
            word_embeddings,
            token_type_embeddings,
            emb_ln_gamma,
            emb_ln_beta,
            layers,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let top = self.word_embeddings.as_slice().len()
            + self.token_type_embeddings.as_slice().len()
            + self.emb_ln_gamma.as_slice().len()
            + self.emb_ln_beta.as_slice().len();
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                l.w_q.as_slice().len()
                    + l.b_q.as_slice().len()
                    + l.w_k.as_slice().len()
                    + l.b_k.as_slice().len()
                    + l.w_v.as_slice().len()
                    + l.b_v.as_slice().len()
                    + l.w_o.as_slice().len()
                    + l.b_o.as_slice().len()
                    + l.attn_ln_gamma.as_slice().len()
                    + l.attn_ln_beta.as_slice().len()
                    + l.w_gate.as_slice().len()
                    + l.b_gate.as_slice().len()
                    + l.w_up.as_slice().len()
                    + l.b_up.as_slice().len()
                    + l.w_down.as_slice().len()
                    + l.b_down.as_slice().len()
                    + l.ffn_ln_gamma.as_slice().len()
                    + l.ffn_ln_beta.as_slice().len()
            })
            .sum();
        (top + layers) * std::mem::size_of::<f32>()
    }

    pub fn forward_cpu(
        &self,
        input_ids: &[u32],
        attention_mask: &[u32],
    ) -> Result<Vec<f32>, CoreError> {
        self.forward_cpu_with_norm(input_ids, attention_mask, true)
    }

    pub fn forward_cpu_with_norm(
        &self,
        input_ids: &[u32],
        attention_mask: &[u32],
        normalize: bool,
    ) -> Result<Vec<f32>, CoreError> {
        let hidden = self.forward_hidden_cpu(input_ids, attention_mask)?;
        let pooled = pool_cpu(&hidden, attention_mask, self.config.pooling)?;
        if normalize {
            Ok(l2_normalize_cpu(&pooled))
        } else {
            Ok(pooled)
        }
    }

    pub fn forward_hidden_cpu(
        &self,
        input_ids: &[u32],
        attention_mask: &[u32],
    ) -> Result<Tensor, CoreError> {
        let seq_len = input_ids.len();
        if seq_len == 0 || attention_mask.len() != seq_len {
            return Err(CoreError::LengthMismatch {
                left: seq_len,
                right: attention_mask.len(),
            });
        }
        if seq_len > self.config.max_seq_len {
            return Err(CoreError::InvalidConfig(format!(
                "seq_len {seq_len} exceeds max_seq_len {}",
                self.config.max_seq_len
            )));
        }

        let h = self.config.hidden_size;
        let head_dim = h / self.config.num_attention_heads;
        let word_data = self.word_embeddings.as_slice();
        let type_row = &self.token_type_embeddings.as_slice()[0..h];

        let mut emb = vec![0.0_f32; seq_len * h];
        for (t, &tok) in input_ids.iter().enumerate() {
            let tok_idx = tok as usize;
            if tok_idx >= self.config.vocab_size {
                return Err(CoreError::InvalidConfig(format!(
                    "token id {tok_idx} exceeds vocab_size {}",
                    self.config.vocab_size
                )));
            }
            let w_row = &word_data[tok_idx * h..(tok_idx + 1) * h];
            let dst = &mut emb[t * h..(t + 1) * h];
            for d in 0..h {
                dst[d] = w_row[d] + type_row[d];
            }
        }

        let mut hidden = layer_norm_cpu(
            &Tensor::new(emb, TensorShape::new(vec![seq_len, h])?)?,
            &self.emb_ln_gamma,
            &self.emb_ln_beta,
            self.config.layer_norm_eps,
        )?;

        for layer in &self.layers {
            let q_raw = matmul_bias_cpu(&hidden, &layer.w_q, &layer.b_q)?;
            let k_raw = matmul_bias_cpu(&hidden, &layer.w_k, &layer.b_k)?;
            let q = rope_cpu(&q_raw, head_dim, self.config.rope_theta)?;
            let k = rope_cpu(&k_raw, head_dim, self.config.rope_theta)?;
            let v = matmul_bias_cpu(&hidden, &layer.w_v, &layer.b_v)?;

            let attn = multi_head_attention_cpu(
                &q,
                &k,
                &v,
                attention_mask,
                self.config.num_attention_heads,
            )?;
            let proj = matmul_bias_cpu(&attn, &layer.w_o, &layer.b_o)?;
            let attn_res = Tensor::new(
                vec_add_cpu(hidden.as_slice(), proj.as_slice())?,
                hidden.shape().clone(),
            )?;
            hidden = layer_norm_cpu(
                &attn_res,
                &layer.attn_ln_gamma,
                &layer.attn_ln_beta,
                self.config.layer_norm_eps,
            )?;

            let gate = matmul_bias_cpu(&hidden, &layer.w_gate, &layer.b_gate)?;
            let up = matmul_bias_cpu(&hidden, &layer.w_up, &layer.b_up)?;
            let ffn_mid = swiglu_cpu(&gate, &up)?;
            let ffn_out = matmul_bias_cpu(&ffn_mid, &layer.w_down, &layer.b_down)?;
            let ffn_res = Tensor::new(
                vec_add_cpu(hidden.as_slice(), ffn_out.as_slice())?,
                hidden.shape().clone(),
            )?;
            hidden = layer_norm_cpu(
                &ffn_res,
                &layer.ffn_ln_gamma,
                &layer.ffn_ln_beta,
                self.config.layer_norm_eps,
            )?;
        }

        Ok(hidden)
    }

    pub fn forward_batch_cpu(
        &self,
        batch: &[(&[u32], &[u32])],
    ) -> Result<Vec<Vec<f32>>, CoreError> {
        self.forward_batch_cpu_with_norm(batch, true)
    }

    pub fn forward_batch_cpu_with_norm(
        &self,
        batch: &[(&[u32], &[u32])],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>, CoreError> {
        if batch.is_empty() {
            return Err(CoreError::InvalidConfig(
                "batch must contain at least one item".to_string(),
            ));
        }
        batch
            .iter()
            .map(|(ids, mask)| self.forward_cpu_with_norm(ids, mask, normalize))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use safetensors::tensor::{Dtype, TensorView, serialize};

    use super::*;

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
    fn loads_synthetic_nomic_and_outputs_unit_embedding() {
        let cfg = NomicConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 32,
            max_seq_len: 32,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::Mean,
        };
        let bytes = synthetic_nomic_safetensors(&cfg);
        let weights = NomicWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
        let emb = weights
            .forward_cpu(&[2, 5, 7, 3, 0], &[1, 1, 1, 1, 0])
            .unwrap();
        assert_eq!(emb.len(), 16);
        let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn weight_bytes_matches_exact_f32_buffer_count() {
        let cfg = NomicConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 32,
            max_seq_len: 32,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::Mean,
        };
        let bytes = synthetic_nomic_safetensors(&cfg);
        let weights = NomicWeights::from_safetensors_bytes(&bytes, cfg).unwrap();

        let h = 16;
        let inter = 32;
        let emb_elems = 32 * h + 2 * h + 2 * h;
        let layer_elems = 4 * h * h + 3 * inter * h + 9 * h + 2 * inter;
        let expected_elems = emb_elems + 2 * layer_elems;
        assert_eq!(expected_elems, 6112);
        assert_eq!(
            weights.weight_bytes(),
            expected_elems * std::mem::size_of::<f32>()
        );
        assert!(weights.weight_bytes() > 0);
    }
}

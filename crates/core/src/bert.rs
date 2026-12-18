use std::path::Path;

use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};

use crate::{
    CoreError, Tensor, TensorShape, add_bias_cpu, f16_bits_to_f32, gelu_cpu, l2_normalize_cpu,
    layer_norm_cpu, matmul_cpu, multi_head_attention_cpu, transpose_2d_cpu, vec_add_cpu,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PoolingStrategy {
    Cls,
    Mean,
    LastToken,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f32,
    pub pooling: PoolingStrategy,
    #[serde(default)]
    pub position_offset: usize,
}

impl BertConfig {
    pub fn bge_small_en_v1_5() -> Self {
        Self {
            vocab_size: 30_522,
            hidden_size: 384,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 1536,
            max_position_embeddings: 512,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            pooling: PoolingStrategy::Cls,
            position_offset: 0,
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
        if self.max_position_embeddings <= self.position_offset {
            return Err(CoreError::InvalidConfig(format!(
                "max_position_embeddings {} must exceed position_offset {}",
                self.max_position_embeddings, self.position_offset
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct BertLayerWeights {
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
    pub w_1: Tensor,
    pub b_1: Tensor,
    pub w_2: Tensor,
    pub b_2: Tensor,
    pub ffn_ln_gamma: Tensor,
    pub ffn_ln_beta: Tensor,
}

#[derive(Debug, Clone)]
pub struct BertWeights {
    pub config: BertConfig,
    pub word_embeddings: Tensor,
    pub position_embeddings: Tensor,
    pub token_type_embeddings: Tensor,
    pub emb_ln_gamma: Tensor,
    pub emb_ln_beta: Tensor,
    pub layers: Vec<BertLayerWeights>,
}

impl BertWeights {
    pub fn from_safetensors_file(
        path: impl AsRef<Path>,
        config: BertConfig,
    ) -> Result<Self, CoreError> {
        let bytes = std::fs::read(path)?;
        Self::from_safetensors_bytes(&bytes, config)
    }

    pub fn from_safetensors_bytes(bytes: &[u8], config: BertConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let st = SafeTensors::deserialize(bytes)?;

        let h = config.hidden_size;
        let inter = config.intermediate_size;

        let word_embeddings = load_tensor(
            &st,
            &[
                "embeddings.word_embeddings.weight",
                "bert.embeddings.word_embeddings.weight",
                "roberta.embeddings.word_embeddings.weight",
            ],
            &[config.vocab_size, h],
        )?;
        let position_embeddings = load_tensor(
            &st,
            &[
                "embeddings.position_embeddings.weight",
                "bert.embeddings.position_embeddings.weight",
                "roberta.embeddings.position_embeddings.weight",
            ],
            &[config.max_position_embeddings, h],
        )?;
        let token_type_embeddings = match load_tensor_optional(
            &st,
            &[
                "embeddings.token_type_embeddings.weight",
                "bert.embeddings.token_type_embeddings.weight",
                "roberta.embeddings.token_type_embeddings.weight",
            ],
            &[config.type_vocab_size, h],
        )? {
            Some(t) => t,
            None => Tensor::from_slice(
                &vec![0.0_f32; config.type_vocab_size.max(1) * h],
                vec![config.type_vocab_size.max(1), h],
            )?,
        };
        let emb_ln_gamma = load_tensor(
            &st,
            &[
                "embeddings.LayerNorm.weight",
                "bert.embeddings.LayerNorm.weight",
                "roberta.embeddings.LayerNorm.weight",
                "embeddings.LayerNorm.gamma",
                "bert.embeddings.LayerNorm.gamma",
                "roberta.embeddings.LayerNorm.gamma",
            ],
            &[h],
        )?;
        let emb_ln_beta = load_tensor(
            &st,
            &[
                "embeddings.LayerNorm.bias",
                "bert.embeddings.LayerNorm.bias",
                "roberta.embeddings.LayerNorm.bias",
                "embeddings.LayerNorm.beta",
                "bert.embeddings.LayerNorm.beta",
                "roberta.embeddings.LayerNorm.beta",
            ],
            &[h],
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for idx in 0..config.num_hidden_layers {
            let load_linear = |suffix: &str, out_dim: usize, in_dim: usize| {
                let c1 = format!("encoder.layer.{idx}.{suffix}");
                let c2 = format!("bert.encoder.layer.{idx}.{suffix}");
                let c3 = format!("roberta.encoder.layer.{idx}.{suffix}");
                let raw = load_tensor(&st, &[&c1, &c2, &c3], &[out_dim, in_dim])?;
                transpose_2d_cpu(&raw)
            };
            let load_vec = |suffix: &str, len: usize| {
                let c1 = format!("encoder.layer.{idx}.{suffix}");
                let c2 = format!("bert.encoder.layer.{idx}.{suffix}");
                let c3 = format!("roberta.encoder.layer.{idx}.{suffix}");
                load_tensor(&st, &[&c1, &c2, &c3], &[len])
            };

            layers.push(BertLayerWeights {
                w_q: load_linear("attention.self.query.weight", h, h)?,
                b_q: load_vec("attention.self.query.bias", h)?,
                w_k: load_linear("attention.self.key.weight", h, h)?,
                b_k: load_vec("attention.self.key.bias", h)?,
                w_v: load_linear("attention.self.value.weight", h, h)?,
                b_v: load_vec("attention.self.value.bias", h)?,
                w_o: load_linear("attention.output.dense.weight", h, h)?,
                b_o: load_vec("attention.output.dense.bias", h)?,
                attn_ln_gamma: load_vec("attention.output.LayerNorm.weight", h)?,
                attn_ln_beta: load_vec("attention.output.LayerNorm.bias", h)?,
                w_1: load_linear("intermediate.dense.weight", inter, h)?,
                b_1: load_vec("intermediate.dense.bias", inter)?,
                w_2: load_linear("output.dense.weight", h, inter)?,
                b_2: load_vec("output.dense.bias", h)?,
                ffn_ln_gamma: load_vec("output.LayerNorm.weight", h)?,
                ffn_ln_beta: load_vec("output.LayerNorm.bias", h)?,
            });
        }

        Ok(Self {
            config,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            emb_ln_gamma,
            emb_ln_beta,
            layers,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let top = self.word_embeddings.as_slice().len()
            + self.position_embeddings.as_slice().len()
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
                    + l.w_1.as_slice().len()
                    + l.b_1.as_slice().len()
                    + l.w_2.as_slice().len()
                    + l.b_2.as_slice().len()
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
        if seq_len + self.config.position_offset > self.config.max_position_embeddings {
            return Err(CoreError::InvalidConfig(format!(
                "seq_len {seq_len} + position_offset {} exceeds max_position_embeddings {}",
                self.config.position_offset, self.config.max_position_embeddings
            )));
        }

        let h = self.config.hidden_size;
        let word_data = self.word_embeddings.as_slice();
        let pos_data = self.position_embeddings.as_slice();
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
            let pos_idx = t + self.config.position_offset;
            let w_row = &word_data[tok_idx * h..(tok_idx + 1) * h];
            let p_row = &pos_data[pos_idx * h..(pos_idx + 1) * h];
            let dst = &mut emb[t * h..(t + 1) * h];
            for d in 0..h {
                dst[d] = w_row[d] + p_row[d] + type_row[d];
            }
        }

        let mut hidden = layer_norm_cpu(
            &Tensor::new(emb, TensorShape::new(vec![seq_len, h])?)?,
            &self.emb_ln_gamma,
            &self.emb_ln_beta,
            self.config.layer_norm_eps,
        )?;

        for layer in &self.layers {
            let q = add_bias_cpu(&matmul_cpu(&hidden, &layer.w_q)?, &layer.b_q)?;
            let k = add_bias_cpu(&matmul_cpu(&hidden, &layer.w_k)?, &layer.b_k)?;
            let v = add_bias_cpu(&matmul_cpu(&hidden, &layer.w_v)?, &layer.b_v)?;
            let attn = multi_head_attention_cpu(
                &q,
                &k,
                &v,
                attention_mask,
                self.config.num_attention_heads,
            )?;
            let proj = add_bias_cpu(&matmul_cpu(&attn, &layer.w_o)?, &layer.b_o)?;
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

            let ffn_mid = gelu_cpu(&add_bias_cpu(
                &matmul_cpu(&hidden, &layer.w_1)?,
                &layer.b_1,
            )?)?;
            let ffn_out = add_bias_cpu(&matmul_cpu(&ffn_mid, &layer.w_2)?, &layer.b_2)?;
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

pub fn pool_cpu(
    hidden: &Tensor,
    attention_mask: &[u32],
    pooling: PoolingStrategy,
) -> Result<Vec<f32>, CoreError> {
    let (seq_len, h) = hidden.dims_2d()?;
    if attention_mask.len() != seq_len {
        return Err(CoreError::LengthMismatch {
            left: attention_mask.len(),
            right: seq_len,
        });
    }
    let data = hidden.as_slice();
    match pooling {
        PoolingStrategy::Cls => Ok(data[0..h].to_vec()),
        PoolingStrategy::LastToken => {
            let last_idx = attention_mask.iter().rposition(|&m| m != 0).unwrap_or(0);
            Ok(data[last_idx * h..(last_idx + 1) * h].to_vec())
        }
        PoolingStrategy::Mean => {
            let mut sum = vec![0.0_f32; h];
            let mut count = 0_u32;
            for (t, &m) in attention_mask.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                count += 1;
                let row = &data[t * h..(t + 1) * h];
                for (dst, &val) in sum.iter_mut().zip(row.iter()) {
                    *dst += val;
                }
            }
            let inv = 1.0 / (count.max(1) as f32);
            for v in &mut sum {
                *v *= inv;
            }
            Ok(sum)
        }
    }
}

#[derive(Debug, Clone)]
pub struct RerankHead {
    pub dense_weight: Option<Tensor>,
    pub dense_bias: Option<Tensor>,
    pub out_weight: Vec<f32>,
    pub out_bias: f32,
}

impl RerankHead {
    pub fn from_linear(out_weight: Vec<f32>, out_bias: f32) -> Result<Self, CoreError> {
        if out_weight.is_empty() {
            return Err(CoreError::InvalidConfig(
                "rerank head out_weight cannot be empty".into(),
            ));
        }
        Ok(Self {
            dense_weight: None,
            dense_bias: None,
            out_weight,
            out_bias,
        })
    }

    pub fn from_safetensors_file(
        path: impl AsRef<Path>,
        hidden_size: usize,
    ) -> Result<Option<Self>, CoreError> {
        let bytes = std::fs::read(path)?;
        Self::from_safetensors_bytes(&bytes, hidden_size)
    }

    pub fn from_safetensors_bytes(
        bytes: &[u8],
        hidden_size: usize,
    ) -> Result<Option<Self>, CoreError> {
        let st = SafeTensors::deserialize(bytes).map_err(|e| CoreError::WeightLoad {
            name: "safetensors".to_string(),
            reason: e.to_string(),
        })?;
        let out_w = if let Some(w) = load_tensor_optional(
            &st,
            &["classifier.out_proj.weight", "classifier.weight"],
            &[1, hidden_size],
        )? {
            w.as_slice().to_vec()
        } else if let Some(w) = load_tensor_optional(
            &st,
            &["classifier.out_proj.weight", "classifier.weight"],
            &[hidden_size],
        )? {
            w.as_slice().to_vec()
        } else {
            return Ok(None);
        };

        let out_bias =
            load_tensor_optional(&st, &["classifier.out_proj.bias", "classifier.bias"], &[1])?
                .map_or(0.0, |t| t.as_slice()[0]);
        let dense_weight = load_tensor_optional(
            &st,
            &["classifier.dense.weight"],
            &[hidden_size, hidden_size],
        )?;
        let dense_bias = load_tensor_optional(&st, &["classifier.dense.bias"], &[hidden_size])?;

        Ok(Some(Self {
            dense_weight,
            dense_bias,
            out_weight: out_w,
            out_bias,
        }))
    }

    pub fn score_embedding(&self, pooled: &[f32]) -> Result<f32, CoreError> {
        let h = self.out_weight.len();
        if pooled.len() != h {
            return Err(CoreError::ParamLengthMismatch {
                expected: h,
                actual: pooled.len(),
            });
        }
        let features: Vec<f32> = if let Some(dw) = &self.dense_weight {
            let dw_slice = dw.as_slice();
            let db_slice = self.dense_bias.as_ref().map(|b| b.as_slice());
            (0..h)
                .map(|r| {
                    let row = &dw_slice[r * h..(r + 1) * h];
                    let dot: f32 = row.iter().zip(pooled.iter()).map(|(a, b)| a * b).sum();
                    let pre = dot + db_slice.map_or(0.0, |b| b[r]);
                    pre.tanh()
                })
                .collect()
        } else {
            pooled.to_vec()
        };
        let logit = features
            .iter()
            .zip(self.out_weight.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>()
            + self.out_bias;
        Ok(1.0 / (1.0 + (-logit).exp()))
    }
}

pub(crate) fn load_tensor_optional(
    st: &SafeTensors<'_>,
    candidates: &[&str],
    expected_shape: &[usize],
) -> Result<Option<Tensor>, CoreError> {
    for &name in candidates {
        if let Ok(view) = st.tensor(name) {
            if view.shape() != expected_shape {
                return Err(CoreError::WeightLoad {
                    name: name.to_string(),
                    reason: format!("expected shape {expected_shape:?}, got {:?}", view.shape()),
                });
            }
            let data = decode_view_f32(name, &view)?;
            return Ok(Some(Tensor::new(
                data,
                TensorShape::new(expected_shape.to_vec())?,
            )?));
        }
    }
    Ok(None)
}

pub(crate) fn load_tensor(
    st: &SafeTensors<'_>,
    candidates: &[&str],
    expected_shape: &[usize],
) -> Result<Tensor, CoreError> {
    load_tensor_optional(st, candidates, expected_shape)?.ok_or_else(|| CoreError::WeightLoad {
        name: candidates.join(" | "),
        reason: "tensor not found in safetensors archive".to_string(),
    })
}

fn decode_view_f32(name: &str, view: &TensorView<'_>) -> Result<Vec<f32>, CoreError> {
    let bytes = view.data();
    match view.dtype() {
        Dtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        Dtype::BF16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits((u16::from_le_bytes(c) as u32) << 16))
            .collect()),
        Dtype::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
            .collect()),
        other => Err(CoreError::WeightLoad {
            name: name.to_string(),
            reason: format!("unsupported dtype {other:?}; expected F32, BF16, or F16"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use safetensors::tensor::serialize;

    use super::*;

    pub fn build_synthetic_bert_safetensors(config: &BertConfig) -> Vec<u8> {
        let mut raw_data: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let make_weights = |name: String, shape: Vec<usize>, seed: f32| {
            let len: usize = shape.iter().product();
            let vals: Vec<f32> = (0..len)
                .map(|i| (((i % 13) as f32) - 6.0) * 0.03 + seed)
                .collect();
            (name, shape, vals)
        };

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        raw_data.push(make_weights(
            "embeddings.word_embeddings.weight".to_string(),
            vec![config.vocab_size, h],
            0.01,
        ));
        raw_data.push(make_weights(
            "embeddings.position_embeddings.weight".to_string(),
            vec![config.max_position_embeddings, h],
            -0.01,
        ));
        raw_data.push(make_weights(
            "embeddings.token_type_embeddings.weight".to_string(),
            vec![config.type_vocab_size, h],
            0.0,
        ));
        raw_data.push((
            "embeddings.LayerNorm.weight".to_string(),
            vec![h],
            vec![1.0; h],
        ));
        raw_data.push((
            "embeddings.LayerNorm.bias".to_string(),
            vec![h],
            vec![0.0; h],
        ));

        for i in 0..config.num_hidden_layers {
            let s = (i as f32) * 0.005;
            raw_data.push(make_weights(
                format!("encoder.layer.{i}.attention.self.query.weight"),
                vec![h, h],
                s,
            ));
            raw_data.push((
                format!("encoder.layer.{i}.attention.self.query.bias"),
                vec![h],
                vec![0.0; h],
            ));
            raw_data.push(make_weights(
                format!("encoder.layer.{i}.attention.self.key.weight"),
                vec![h, h],
                -s,
            ));
            raw_data.push((
                format!("encoder.layer.{i}.attention.self.key.bias"),
                vec![h],
                vec![0.0; h],
            ));
            raw_data.push(make_weights(
                format!("encoder.layer.{i}.attention.self.value.weight"),
                vec![h, h],
                s * 0.5,
            ));
            raw_data.push((
                format!("encoder.layer.{i}.attention.self.value.bias"),
                vec![h],
                vec![0.0; h],
            ));
            raw_data.push(make_weights(
                format!("encoder.layer.{i}.attention.output.dense.weight"),
                vec![h, h],
                0.01,
            ));
            raw_data.push((
                format!("encoder.layer.{i}.attention.output.dense.bias"),
                vec![h],
                vec![0.0; h],
            ));
            raw_data.push((
                format!("encoder.layer.{i}.attention.output.LayerNorm.weight"),
                vec![h],
                vec![1.0; h],
            ));
            raw_data.push((
                format!("encoder.layer.{i}.attention.output.LayerNorm.bias"),
                vec![h],
                vec![0.0; h],
            ));
            raw_data.push(make_weights(
                format!("encoder.layer.{i}.intermediate.dense.weight"),
                vec![inter, h],
                0.02,
            ));
            raw_data.push((
                format!("encoder.layer.{i}.intermediate.dense.bias"),
                vec![inter],
                vec![0.0; inter],
            ));
            raw_data.push(make_weights(
                format!("encoder.layer.{i}.output.dense.weight"),
                vec![h, inter],
                -0.02,
            ));
            raw_data.push((
                format!("encoder.layer.{i}.output.dense.bias"),
                vec![h],
                vec![0.0; h],
            ));
            raw_data.push((
                format!("encoder.layer.{i}.output.LayerNorm.weight"),
                vec![h],
                vec![1.0; h],
            ));
            raw_data.push((
                format!("encoder.layer.{i}.output.LayerNorm.bias"),
                vec![h],
                vec![0.0; h],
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
    fn loads_synthetic_safetensors_and_outputs_unit_embedding() {
        let cfg = BertConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 32,
            max_position_embeddings: 16,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            pooling: PoolingStrategy::Mean,
            position_offset: 0,
        };
        let bytes = build_synthetic_bert_safetensors(&cfg);
        let weights = BertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
        let emb = weights
            .forward_cpu(&[2, 5, 7, 3, 0], &[1, 1, 1, 1, 0])
            .unwrap();
        assert_eq!(emb.len(), 16);
        let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn decodes_f16_safetensors_weights() {
        let vals = [1.0_f32, -2.5, 0.25, 4.0];
        let raw: Vec<u8> = vals
            .iter()
            .flat_map(|&v| crate::f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let mut map = HashMap::new();
        map.insert(
            "w".to_string(),
            TensorView::new(Dtype::F16, vec![2, 2], &raw).unwrap(),
        );
        let archive = serialize(&map, None).unwrap();
        let st = SafeTensors::deserialize(&archive).unwrap();
        let loaded = load_tensor(&st, &["w"], &[2, 2]).unwrap();
        assert_eq!(loaded.as_slice(), &vals);
    }

    #[test]
    fn roberta_prefix_and_position_offset_shift_embeddings() {
        let cfg = BertConfig {
            vocab_size: 24,
            hidden_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            intermediate_size: 32,
            max_position_embeddings: 18,
            type_vocab_size: 1,
            layer_norm_eps: 1e-5,
            pooling: PoolingStrategy::Cls,
            position_offset: 2,
        };
        let raw_bytes = build_synthetic_bert_safetensors(&cfg);
        let st = SafeTensors::deserialize(&raw_bytes).unwrap();
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, view) in st.tensors() {
            if name == "embeddings.token_type_embeddings.weight" {
                continue;
            }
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
        let roberta_bytes = serialize(&map, None).unwrap();
        let roberta = BertWeights::from_safetensors_bytes(&roberta_bytes, cfg.clone()).unwrap();
        let mut zero_cfg = cfg;
        zero_cfg.position_offset = 0;
        let zero_roberta = BertWeights::from_safetensors_bytes(&roberta_bytes, zero_cfg).unwrap();
        let shifted_emb = roberta.forward_cpu(&[0, 5, 2], &[1, 1, 1]).unwrap();
        let unshifted_emb = zero_roberta.forward_cpu(&[0, 5, 2], &[1, 1, 1]).unwrap();
        assert!(crate::max_abs_diff(&shifted_emb, &unshifted_emb).unwrap() > 1e-3);
        let norm: f32 = shifted_emb.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        assert!(roberta.forward_cpu(&[2; 17], &[1; 17]).is_err());
    }

    #[test]
    fn weight_bytes_matches_exact_f32_buffer_count() {
        let cfg = BertConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 32,
            max_position_embeddings: 16,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            pooling: PoolingStrategy::Mean,
            position_offset: 0,
        };
        let bytes = build_synthetic_bert_safetensors(&cfg);
        let weights = BertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();

        let h = 16;
        let inter = 32;
        let emb_elems = 32 * h + 16 * h + 2 * h + 2 * h;
        let layer_elems = 4 * h * h + 2 * h * inter + 9 * h + inter;
        let expected_elems = emb_elems + 2 * layer_elems;
        assert_eq!(expected_elems, 5280);
        assert_eq!(
            weights.weight_bytes(),
            expected_elems * std::mem::size_of::<f32>()
        );
        assert!(weights.weight_bytes() > 0);
    }
}

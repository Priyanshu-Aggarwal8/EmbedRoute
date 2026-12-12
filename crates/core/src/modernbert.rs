use std::path::Path;

use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::bert::{PoolingStrategy, load_tensor, load_tensor_optional, pool_cpu};
use crate::{
    CoreError, Tensor, TensorShape, l2_normalize_cpu, matmul_bias_cpu,
    multi_head_attention_with_causal_cpu, rms_norm_cpu, rope_cpu, swiglu_cpu, transpose_2d_cpu,
    vec_add_cpu,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModernBertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub pooling: PoolingStrategy,
    pub is_causal: bool,
}

impl ModernBertConfig {
    pub fn modern_bert_base() -> Self {
        Self {
            vocab_size: 50_368,
            hidden_size: 768,
            num_hidden_layers: 22,
            num_attention_heads: 12,
            intermediate_size: 1152,
            max_seq_len: 8192,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::Mean,
            is_causal: false,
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
pub struct ModernBertLayerWeights {
    pub attn_norm_w: Tensor,
    pub w_q: Tensor,
    pub b_q: Tensor,
    pub w_k: Tensor,
    pub b_k: Tensor,
    pub w_v: Tensor,
    pub b_v: Tensor,
    pub w_o: Tensor,
    pub b_o: Tensor,
    pub ffn_norm_w: Tensor,
    pub w_gate: Tensor,
    pub b_gate: Tensor,
    pub w_up: Tensor,
    pub b_up: Tensor,
    pub w_down: Tensor,
    pub b_down: Tensor,
}

#[derive(Debug, Clone)]
pub struct ModernBertWeights {
    pub config: ModernBertConfig,
    pub word_embeddings: Tensor,
    pub final_norm_w: Tensor,
    pub layers: Vec<ModernBertLayerWeights>,
}

fn load_bias_or_zero(
    st: &SafeTensors<'_>,
    candidates: &[&str],
    len: usize,
) -> Result<Tensor, CoreError> {
    if let Some(t) = load_tensor_optional(st, candidates, &[len])? {
        return Ok(t);
    }
    Tensor::new(vec![0.0_f32; len], TensorShape::new(vec![len])?)
}

fn split_rows(tensor: &Tensor, parts: usize) -> Result<Vec<Tensor>, CoreError> {
    let (rows, cols) = tensor.dims_2d()?;
    if !rows.is_multiple_of(parts) {
        return Err(CoreError::InvalidConfig(format!(
            "tensor rows {rows} not divisible by {parts}"
        )));
    }
    let chunk_rows = rows / parts;
    let slice = tensor.as_slice();
    let mut out = Vec::with_capacity(parts);
    for p in 0..parts {
        let start = p * chunk_rows * cols;
        let end = (p + 1) * chunk_rows * cols;
        out.push(Tensor::new(
            slice[start..end].to_vec(),
            TensorShape::new(vec![chunk_rows, cols])?,
        )?);
    }
    Ok(out)
}

impl ModernBertWeights {
    pub fn from_safetensors_file(
        path: impl AsRef<Path>,
        config: ModernBertConfig,
    ) -> Result<Self, CoreError> {
        let bytes = std::fs::read(path)?;
        Self::from_safetensors_bytes(&bytes, config)
    }

    pub fn from_safetensors_bytes(
        bytes: &[u8],
        config: ModernBertConfig,
    ) -> Result<Self, CoreError> {
        config.validate()?;
        let st = SafeTensors::deserialize(bytes).map_err(|e| CoreError::WeightLoad {
            name: "safetensors".to_string(),
            reason: e.to_string(),
        })?;
        let h = config.hidden_size;
        let inter = config.intermediate_size;

        let word_embeddings = load_tensor(
            &st,
            &[
                "model.embed_tokens.weight",
                "embed_tokens.weight",
                "embeddings.tok_embeddings.weight",
                "model.embeddings.tok_embeddings.weight",
            ],
            &[config.vocab_size, h],
        )?;
        let final_norm_w = load_tensor_optional(
            &st,
            &[
                "model.norm.weight",
                "norm.weight",
                "final_norm.weight",
                "model.final_norm.weight",
            ],
            &[h],
        )?
        .map_or_else(
            || Tensor::new(vec![1.0_f32; h], TensorShape::new(vec![h])?),
            Ok,
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let attn_norm_w = load_tensor_optional(
                &st,
                &[
                    &format!("model.layers.{i}.input_layernorm.weight"),
                    &format!("layers.{i}.input_layernorm.weight"),
                    &format!("layers.{i}.attn_norm.weight"),
                    &format!("model.layers.{i}.attn_norm.weight"),
                ],
                &[h],
            )?
            .map_or_else(
                || Tensor::new(vec![1.0_f32; h], TensorShape::new(vec![h])?),
                Ok,
            )?;

            let (w_q, w_k, w_v) = if let Some(wqkv) = load_tensor_optional(
                &st,
                &[
                    &format!("layers.{i}.attn.Wqkv.weight"),
                    &format!("model.layers.{i}.attn.Wqkv.weight"),
                ],
                &[3 * h, h],
            )? {
                let parts = split_rows(&wqkv, 3)?;
                (
                    transpose_2d_cpu(&parts[0])?,
                    transpose_2d_cpu(&parts[1])?,
                    transpose_2d_cpu(&parts[2])?,
                )
            } else {
                (
                    transpose_2d_cpu(&load_tensor(
                        &st,
                        &[
                            &format!("model.layers.{i}.self_attn.q_proj.weight"),
                            &format!("layers.{i}.self_attn.q_proj.weight"),
                        ],
                        &[h, h],
                    )?)?,
                    transpose_2d_cpu(&load_tensor(
                        &st,
                        &[
                            &format!("model.layers.{i}.self_attn.k_proj.weight"),
                            &format!("layers.{i}.self_attn.k_proj.weight"),
                        ],
                        &[h, h],
                    )?)?,
                    transpose_2d_cpu(&load_tensor(
                        &st,
                        &[
                            &format!("model.layers.{i}.self_attn.v_proj.weight"),
                            &format!("layers.{i}.self_attn.v_proj.weight"),
                        ],
                        &[h, h],
                    )?)?,
                )
            };

            let b_q = load_bias_or_zero(
                &st,
                &[
                    &format!("model.layers.{i}.self_attn.q_proj.bias"),
                    &format!("layers.{i}.self_attn.q_proj.bias"),
                ],
                h,
            )?;
            let b_k = load_bias_or_zero(
                &st,
                &[
                    &format!("model.layers.{i}.self_attn.k_proj.bias"),
                    &format!("layers.{i}.self_attn.k_proj.bias"),
                ],
                h,
            )?;
            let b_v = load_bias_or_zero(
                &st,
                &[
                    &format!("model.layers.{i}.self_attn.v_proj.bias"),
                    &format!("layers.{i}.self_attn.v_proj.bias"),
                ],
                h,
            )?;

            let w_o = transpose_2d_cpu(&load_tensor(
                &st,
                &[
                    &format!("model.layers.{i}.self_attn.o_proj.weight"),
                    &format!("layers.{i}.self_attn.o_proj.weight"),
                    &format!("layers.{i}.attn.Wo.weight"),
                    &format!("model.layers.{i}.attn.Wo.weight"),
                ],
                &[h, h],
            )?)?;
            let b_o = load_bias_or_zero(
                &st,
                &[
                    &format!("model.layers.{i}.self_attn.o_proj.bias"),
                    &format!("layers.{i}.self_attn.o_proj.bias"),
                ],
                h,
            )?;

            let ffn_norm_w = load_tensor_optional(
                &st,
                &[
                    &format!("model.layers.{i}.post_attention_layernorm.weight"),
                    &format!("layers.{i}.post_attention_layernorm.weight"),
                    &format!("layers.{i}.mlp_norm.weight"),
                    &format!("model.layers.{i}.mlp_norm.weight"),
                ],
                &[h],
            )?
            .map_or_else(
                || Tensor::new(vec![1.0_f32; h], TensorShape::new(vec![h])?),
                Ok,
            )?;

            let (w_gate, w_up) = if let Some(wi) = load_tensor_optional(
                &st,
                &[
                    &format!("layers.{i}.mlp.Wi.weight"),
                    &format!("model.layers.{i}.mlp.Wi.weight"),
                ],
                &[2 * inter, h],
            )? {
                let parts = split_rows(&wi, 2)?;
                (transpose_2d_cpu(&parts[0])?, transpose_2d_cpu(&parts[1])?)
            } else {
                (
                    transpose_2d_cpu(&load_tensor(
                        &st,
                        &[
                            &format!("model.layers.{i}.mlp.gate_proj.weight"),
                            &format!("layers.{i}.mlp.gate_proj.weight"),
                        ],
                        &[inter, h],
                    )?)?,
                    transpose_2d_cpu(&load_tensor(
                        &st,
                        &[
                            &format!("model.layers.{i}.mlp.up_proj.weight"),
                            &format!("layers.{i}.mlp.up_proj.weight"),
                        ],
                        &[inter, h],
                    )?)?,
                )
            };

            let b_gate = load_bias_or_zero(
                &st,
                &[
                    &format!("model.layers.{i}.mlp.gate_proj.bias"),
                    &format!("layers.{i}.mlp.gate_proj.bias"),
                ],
                inter,
            )?;
            let b_up = load_bias_or_zero(
                &st,
                &[
                    &format!("model.layers.{i}.mlp.up_proj.bias"),
                    &format!("layers.{i}.mlp.up_proj.bias"),
                ],
                inter,
            )?;

            let w_down = transpose_2d_cpu(&load_tensor(
                &st,
                &[
                    &format!("model.layers.{i}.mlp.down_proj.weight"),
                    &format!("layers.{i}.mlp.down_proj.weight"),
                    &format!("layers.{i}.mlp.Wo.weight"),
                    &format!("model.layers.{i}.mlp.Wo.weight"),
                ],
                &[h, inter],
            )?)?;
            let b_down = load_bias_or_zero(
                &st,
                &[
                    &format!("model.layers.{i}.mlp.down_proj.bias"),
                    &format!("layers.{i}.mlp.down_proj.bias"),
                ],
                h,
            )?;

            layers.push(ModernBertLayerWeights {
                attn_norm_w,
                w_q,
                b_q,
                w_k,
                b_k,
                w_v,
                b_v,
                w_o,
                b_o,
                ffn_norm_w,
                w_gate,
                b_gate,
                w_up,
                b_up,
                w_down,
                b_down,
            });
        }

        Ok(Self {
            config,
            word_embeddings,
            final_norm_w,
            layers,
        })
    }

    pub fn forward_cpu(
        &self,
        input_ids: &[u32],
        attention_mask: &[u32],
    ) -> Result<Vec<f32>, CoreError> {
        let seq_len = input_ids.len();
        if seq_len == 0 {
            return Err(CoreError::InvalidConfig("input_ids cannot be empty".into()));
        }
        if attention_mask.len() != seq_len {
            return Err(CoreError::LengthMismatch {
                left: attention_mask.len(),
                right: seq_len,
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
        let word_slice = self.word_embeddings.as_slice();
        let mut hidden_vec = vec![0.0_f32; seq_len * h];

        for (t, &tok) in input_ids.iter().enumerate() {
            let tid = tok as usize;
            if tid >= self.config.vocab_size {
                return Err(CoreError::InvalidConfig(format!(
                    "token id {tid} out of vocab range {}",
                    self.config.vocab_size
                )));
            }
            let src = &word_slice[tid * h..(tid + 1) * h];
            hidden_vec[t * h..(t + 1) * h].copy_from_slice(src);
        }

        let mut x = Tensor::new(hidden_vec, TensorShape::new(vec![seq_len, h])?)?;
        for layer in &self.layers {
            let attn_in = rms_norm_cpu(&x, &layer.attn_norm_w, self.config.norm_eps)?;
            let q = rope_cpu(
                &matmul_bias_cpu(&attn_in, &layer.w_q, &layer.b_q)?,
                head_dim,
                self.config.rope_theta,
            )?;
            let k = rope_cpu(
                &matmul_bias_cpu(&attn_in, &layer.w_k, &layer.b_k)?,
                head_dim,
                self.config.rope_theta,
            )?;
            let v = matmul_bias_cpu(&attn_in, &layer.w_v, &layer.b_v)?;
            let attn_out = multi_head_attention_with_causal_cpu(
                &q,
                &k,
                &v,
                attention_mask,
                self.config.num_attention_heads,
                self.config.is_causal,
            )?;
            let proj = matmul_bias_cpu(&attn_out, &layer.w_o, &layer.b_o)?;
            let after_attn = Tensor::new(
                vec_add_cpu(x.as_slice(), proj.as_slice())?,
                x.shape().clone(),
            )?;

            let ffn_in = rms_norm_cpu(&after_attn, &layer.ffn_norm_w, self.config.norm_eps)?;
            let gate = matmul_bias_cpu(&ffn_in, &layer.w_gate, &layer.b_gate)?;
            let up = matmul_bias_cpu(&ffn_in, &layer.w_up, &layer.b_up)?;
            let act = swiglu_cpu(&gate, &up)?;
            let ffn_out = matmul_bias_cpu(&act, &layer.w_down, &layer.b_down)?;
            x = Tensor::new(
                vec_add_cpu(after_attn.as_slice(), ffn_out.as_slice())?,
                after_attn.shape().clone(),
            )?;
        }

        let final_hidden = rms_norm_cpu(&x, &self.final_norm_w, self.config.norm_eps)?;
        let pooled = pool_cpu(&final_hidden, attention_mask, self.config.pooling)?;
        Ok(l2_normalize_cpu(&pooled))
    }

    pub fn forward_batch_cpu(
        &self,
        batch: &[(&[u32], &[u32])],
    ) -> Result<Vec<Vec<f32>>, CoreError> {
        if batch.is_empty() {
            return Err(CoreError::InvalidConfig(
                "batch must contain at least one item".to_string(),
            ));
        }
        batch
            .iter()
            .map(|(ids, mask)| self.forward_cpu(ids, mask))
            .collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use safetensors::tensor::{Dtype, TensorView, serialize};

    use super::*;

    pub fn build_synthetic_modernbert_safetensors(config: &ModernBertConfig) -> Vec<u8> {
        let mut raw_data: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let make_weights = |name: String, shape: Vec<usize>, seed: f32| {
            let len: usize = shape.iter().product();
            let vals: Vec<f32> = (0..len)
                .map(|i| (((i % 13) as f32) - 6.0) * 0.02 + seed)
                .collect();
            (name, shape, vals)
        };

        let h = config.hidden_size;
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
                vec![h, h],
                -s,
            ));
            raw_data.push(make_weights(
                format!("model.layers.{i}.self_attn.v_proj.weight"),
                vec![h, h],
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
    fn loads_synthetic_modernbert_causal_and_outputs_unit_last_token_embedding() {
        let cfg = ModernBertConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 32,
            max_seq_len: 16,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::LastToken,
            is_causal: true,
        };
        let bytes = build_synthetic_modernbert_safetensors(&cfg);
        let weights = ModernBertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();
        let a = weights
            .forward_cpu(&[2, 5, 7, 3, 0], &[1, 1, 1, 1, 0])
            .unwrap();
        let b = weights
            .forward_cpu(&[2, 5, 7, 4, 0], &[1, 1, 1, 1, 0])
            .unwrap();
        assert_eq!(a.len(), 16);
        let norm: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        assert_ne!(a, b);
    }
}

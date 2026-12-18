use std::path::Path;

use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::bert::{PoolingStrategy, load_tensor, load_tensor_optional, pool_cpu};
use crate::{
    CoreError, Tensor, TensorShape, l2_normalize_cpu, matmul_bias_cpu, matmul_cpu,
    multi_head_attention_with_causal_cpu, rms_norm_cpu, rope_cpu, swiglu_cpu, transpose_2d_cpu,
    vec_add_cpu,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn is_greedy_fast_path(self) -> bool {
        self.temperature <= 0.0 && self.repetition_penalty <= 1.0
    }
}

pub fn sample_next_token(logits: &[f32], params: SamplingParams, step: usize) -> u32 {
    sample_next_token_with_history(logits, params, &[], step)
}

pub fn sample_next_token_with_history(
    logits: &[f32],
    params: SamplingParams,
    seen_tokens: &[u32],
    step: usize,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let mut adjusted;
    let scores: &[f32] = if params.repetition_penalty > 1.0 && !seen_tokens.is_empty() {
        adjusted = logits.to_vec();
        let penalty = params.repetition_penalty;
        for &tok in seen_tokens {
            if let Some(slot) = adjusted.get_mut(tok as usize) {
                *slot = if *slot < 0.0 {
                    *slot * penalty
                } else {
                    *slot / penalty
                };
            }
        }
        &adjusted
    } else {
        logits
    };

    if params.temperature <= 0.0 {
        let mut best_id = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &val) in scores.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_id = i;
            }
        }
        return best_id as u32;
    }

    let inv_temp = 1.0 / params.temperature.max(1e-5);
    let max_logit = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, ((v - max_logit) * inv_temp).exp()))
        .collect();

    if params.top_k > 0 && params.top_k < probs.len() {
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        probs.truncate(params.top_k);
    }

    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    if total <= 0.0 || !total.is_finite() {
        return 0;
    }
    for (_, p) in &mut probs {
        *p /= total;
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0_f32;
        let mut keep = 0_usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let sub_sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if sub_sum > 0.0 {
            for (_, p) in &mut probs {
                *p /= sub_sum;
            }
        }
    }
    let mut z = params
        .seed
        .wrapping_add((step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = ((z >> 11) as f32) / ((1_u64 << 53) as f32);
    let mut cdf = 0.0_f32;
    for &(idx, p) in &probs {
        cdf += p;
        if u <= cdf {
            return idx as u32;
        }
    }
    probs.last().map_or(0, |&(idx, _)| idx as u32)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModernBertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_kv_heads: usize,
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
            num_kv_heads: 12,
            intermediate_size: 1152,
            max_seq_len: 8192,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::Mean,
            is_causal: false,
        }
    }

    pub fn effective_kv_heads(&self) -> usize {
        if self.num_kv_heads == 0 {
            self.num_attention_heads
        } else {
            self.num_kv_heads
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
        let kv_heads = self.effective_kv_heads();
        if kv_heads == 0 || !self.num_attention_heads.is_multiple_of(kv_heads) {
            return Err(CoreError::InvalidConfig(format!(
                "num_attention_heads {} not divisible by num_kv_heads {kv_heads}",
                self.num_attention_heads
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
    pub lm_head_w: Option<Tensor>,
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
        let head_dim = h / config.num_attention_heads;
        let kv_h = config.effective_kv_heads() * head_dim;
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
        let lm_head_w = load_tensor_optional(&st, &["lm_head.weight"], &[config.vocab_size, h])?
            .map(|t| transpose_2d_cpu(&t))
            .transpose()?;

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
                &[h + 2 * kv_h, h],
            )? {
                let s = wqkv.as_slice();
                let tq = Tensor::new(s[0..h * h].to_vec(), TensorShape::new(vec![h, h])?)?;
                let tk = Tensor::new(
                    s[h * h..h * h + kv_h * h].to_vec(),
                    TensorShape::new(vec![kv_h, h])?,
                )?;
                let tv = Tensor::new(
                    s[h * h + kv_h * h..].to_vec(),
                    TensorShape::new(vec![kv_h, h])?,
                )?;
                (
                    transpose_2d_cpu(&tq)?,
                    transpose_2d_cpu(&tk)?,
                    transpose_2d_cpu(&tv)?,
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
                        &[kv_h, h],
                    )?)?,
                    transpose_2d_cpu(&load_tensor(
                        &st,
                        &[
                            &format!("model.layers.{i}.self_attn.v_proj.weight"),
                            &format!("layers.{i}.self_attn.v_proj.weight"),
                        ],
                        &[kv_h, h],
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
                kv_h,
            )?;
            let b_v = load_bias_or_zero(
                &st,
                &[
                    &format!("model.layers.{i}.self_attn.v_proj.bias"),
                    &format!("layers.{i}.self_attn.v_proj.bias"),
                ],
                kv_h,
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
            lm_head_w,
            layers,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let top = self.word_embeddings.as_slice().len()
            + self.final_norm_w.as_slice().len()
            + self.lm_head_w.as_ref().map_or(0, |t| t.as_slice().len());
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                l.attn_norm_w.as_slice().len()
                    + l.w_q.as_slice().len()
                    + l.b_q.as_slice().len()
                    + l.w_k.as_slice().len()
                    + l.b_k.as_slice().len()
                    + l.w_v.as_slice().len()
                    + l.b_v.as_slice().len()
                    + l.w_o.as_slice().len()
                    + l.b_o.as_slice().len()
                    + l.ffn_norm_w.as_slice().len()
                    + l.w_gate.as_slice().len()
                    + l.b_gate.as_slice().len()
                    + l.w_up.as_slice().len()
                    + l.b_up.as_slice().len()
                    + l.w_down.as_slice().len()
                    + l.b_down.as_slice().len()
            })
            .sum();
        (top + layers) * std::mem::size_of::<f32>()
    }

    pub fn effective_lm_head(&self) -> Result<Tensor, CoreError> {
        if let Some(w) = &self.lm_head_w {
            return Ok(w.clone());
        }
        transpose_2d_cpu(&self.word_embeddings)
    }

    pub fn forward_hidden_cpu(
        &self,
        input_ids: &[u32],
        attention_mask: &[u32],
    ) -> Result<Tensor, CoreError> {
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
        Ok(final_hidden)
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
        let final_hidden = self.forward_hidden_cpu(input_ids, attention_mask)?;
        let pooled = pool_cpu(&final_hidden, attention_mask, self.config.pooling)?;
        if normalize {
            Ok(l2_normalize_cpu(&pooled))
        } else {
            Ok(pooled)
        }
    }

    pub fn next_token_logits_cpu(&self, token_ids: &[u32]) -> Result<Vec<f32>, CoreError> {
        if !self.config.is_causal {
            return Err(CoreError::InvalidConfig(
                "model is not causal; autoregressive decoding requires is_causal=true".to_string(),
            ));
        }
        let mask = vec![1_u32; token_ids.len()];
        let hidden = self.forward_hidden_cpu(token_ids, &mask)?;
        let (seq_len, h) = hidden.dims_2d()?;
        let last_row = Tensor::new(
            hidden.as_slice()[(seq_len - 1) * h..seq_len * h].to_vec(),
            TensorShape::new(vec![1, h])?,
        )?;
        let lm_head = self.effective_lm_head()?;
        let logits = matmul_cpu(&last_row, &lm_head)?;
        Ok(logits.as_slice().to_vec())
    }

    pub fn generate_cpu(
        &self,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
    ) -> Result<Vec<u32>, CoreError> {
        if prompt_ids.is_empty() {
            return Err(CoreError::InvalidConfig(
                "prompt_ids cannot be empty".to_string(),
            ));
        }
        let mut seq = prompt_ids.to_vec();
        let mut generated = Vec::new();
        for step in 0..sampling.max_tokens {
            if seq.len() >= self.config.max_seq_len {
                break;
            }
            let logits = self.next_token_logits_cpu(&seq)?;
            let next_id = sample_next_token_with_history(&logits, sampling, &seq, step);
            if Some(next_id) == eos_token_id {
                break;
            }
            seq.push(next_id);
            generated.push(next_id);
        }
        Ok(generated)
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
        let head_dim = h / config.num_attention_heads;
        let kv_h = config.effective_kv_heads() * head_dim;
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
    fn loads_synthetic_modernbert_causal_and_outputs_unit_last_token_embedding() {
        let cfg = ModernBertConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_kv_heads: 2,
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
        let generated_ids = weights
            .generate_cpu(
                &[2, 5, 7],
                SamplingParams {
                    max_tokens: 4,
                    seed: 1,
                    ..SamplingParams::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(generated_ids.len(), 4);

        let logits = [1.0_f32, 3.0, 2.9, 0.1];
        let penalized = sample_next_token_with_history(
            &logits,
            SamplingParams {
                temperature: 0.0,
                repetition_penalty: 2.0,
                ..SamplingParams::default()
            },
            &[1],
            0,
        );
        assert_eq!(penalized, 2);

        for step in 0..16 {
            let pick = sample_next_token(
                &[0.1, 4.0, 3.9, 0.2],
                SamplingParams {
                    temperature: 1.0,
                    top_k: 2,
                    top_p: 1.0,
                    seed: 99,
                    ..SamplingParams::default()
                },
                step,
            );
            assert!(pick == 1 || pick == 2, "top_k=2 picked {pick}");
        }
    }

    #[test]
    fn weight_bytes_matches_exact_f32_buffer_count() {
        let cfg = ModernBertConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 32,
            max_seq_len: 16,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::LastToken,
            is_causal: true,
        };
        let bytes = build_synthetic_modernbert_safetensors(&cfg);
        let mut weights = ModernBertWeights::from_safetensors_bytes(&bytes, cfg).unwrap();

        let h = 16;
        let kv_h = 8;
        let inter = 32;
        let top_elems = 32 * h + h;
        let layer_elems = 2 * h * h + 2 * kv_h * h + 3 * inter * h + 5 * h + 2 * kv_h + 2 * inter;
        let expected_elems = top_elems + 2 * layer_elems;
        assert_eq!(expected_elems, 5456);
        assert_eq!(
            weights.weight_bytes(),
            expected_elems * std::mem::size_of::<f32>()
        );
        assert!(weights.weight_bytes() > 0);

        weights.lm_head_w = Some(Tensor::zeros(TensorShape::new(vec![h, 32]).unwrap()));
        assert_eq!(
            weights.weight_bytes(),
            (expected_elems + h * 32) * std::mem::size_of::<f32>()
        );
    }
}

use std::path::Path;

use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::bert::{PoolingStrategy, load_tensor, load_tensor_optional, pool_cpu};
use crate::{
    CoreError, Tensor, TensorShape, gelu_cpu, l2_normalize_cpu, layer_norm_cpu, matmul_bias_cpu,
    multi_head_attention_cpu, transpose_2d_cpu, vec_add_cpu,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VitConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub num_channels: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub layer_norm_eps: f32,
    pub use_cls_token: bool,
    pub pooling: PoolingStrategy,
}

impl VitConfig {
    pub fn patch_grid(&self) -> usize {
        self.image_size / self.patch_size
    }

    pub fn num_patches(&self) -> usize {
        let g = self.patch_grid();
        g * g
    }

    pub fn seq_len(&self) -> usize {
        self.num_patches() + usize::from(self.use_cls_token)
    }

    pub fn patch_dim(&self) -> usize {
        self.num_channels * self.patch_size * self.patch_size
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.image_size == 0
            || self.patch_size == 0
            || self.num_channels == 0
            || self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.intermediate_size == 0
        {
            return Err(CoreError::InvalidConfig(
                "vit config dimensions must all be non-zero".to_string(),
            ));
        }
        if !self.image_size.is_multiple_of(self.patch_size) {
            return Err(CoreError::InvalidConfig(format!(
                "image_size {} must be divisible by patch_size {}",
                self.image_size, self.patch_size
            )));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(CoreError::InvalidConfig(format!(
                "hidden_size {} not divisible by num_attention_heads {}",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if self.use_cls_token && self.pooling == PoolingStrategy::LastToken {
            return Err(CoreError::InvalidConfig(
                "ViT does not use LastToken pooling".to_string(),
            ));
        }
        Ok(())
    }

    pub fn from_hf_config_str(json: &str) -> Result<Self, CoreError> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| CoreError::InvalidConfig(e.to_string()))?;
        let vc = v.get("vision_config").unwrap_or(&v);
        let model_type = v
            .get("model_type")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_siglip = model_type.contains("siglip");
        let get_u = |k: &str| vc.get(k).and_then(|x| x.as_u64()).map(|n| n as usize);
        let cfg = Self {
            image_size: get_u("image_size").unwrap_or(224),
            patch_size: get_u("patch_size").unwrap_or(16),
            num_channels: get_u("num_channels").unwrap_or(3),
            hidden_size: get_u("hidden_size").ok_or_else(|| {
                CoreError::InvalidConfig("missing hidden_size in vision config".to_string())
            })?,
            num_hidden_layers: get_u("num_hidden_layers").ok_or_else(|| {
                CoreError::InvalidConfig("missing num_hidden_layers in vision config".to_string())
            })?,
            num_attention_heads: get_u("num_attention_heads").ok_or_else(|| {
                CoreError::InvalidConfig("missing num_attention_heads in vision config".to_string())
            })?,
            intermediate_size: get_u("intermediate_size").ok_or_else(|| {
                CoreError::InvalidConfig("missing intermediate_size in vision config".to_string())
            })?,
            layer_norm_eps: vc
                .get("layer_norm_eps")
                .and_then(|x| x.as_f64())
                .map_or(1e-6, |f| f as f32),
            use_cls_token: !is_siglip,
            pooling: if is_siglip {
                PoolingStrategy::Mean
            } else {
                PoolingStrategy::Cls
            },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_hf_config_file(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_hf_config_str(&raw)
    }
}

pub fn extract_patches_im2col_cpu(
    image_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    patch_size: usize,
) -> Result<Tensor, CoreError> {
    if patch_size == 0 || !height.is_multiple_of(patch_size) || !width.is_multiple_of(patch_size) {
        return Err(CoreError::InvalidConfig(format!(
            "image dimensions {height}x{width} must be divisible by patch_size {patch_size}"
        )));
    }
    let expected_len = channels * height * width;
    if image_chw.len() != expected_len {
        return Err(CoreError::LengthMismatch {
            left: image_chw.len(),
            right: expected_len,
        });
    }
    let grid_h = height / patch_size;
    let grid_w = width / patch_size;
    let num_patches = grid_h * grid_w;
    let patch_dim = channels * patch_size * patch_size;
    let mut out = Vec::with_capacity(num_patches * patch_dim);
    for py in 0..grid_h {
        for px in 0..grid_w {
            for c in 0..channels {
                let c_off = c * height * width;
                for dy in 0..patch_size {
                    let row_off = c_off + (py * patch_size + dy) * width + px * patch_size;
                    out.extend_from_slice(&image_chw[row_off..row_off + patch_size]);
                }
            }
        }
    }
    Tensor::new(out, TensorShape::new(vec![num_patches, patch_dim])?)
}

#[derive(Debug, Clone)]
pub struct VitLayerWeights {
    pub ln1_weight: Tensor,
    pub ln1_bias: Tensor,
    pub q_weight: Tensor,
    pub q_bias: Tensor,
    pub k_weight: Tensor,
    pub k_bias: Tensor,
    pub v_weight: Tensor,
    pub v_bias: Tensor,
    pub o_weight: Tensor,
    pub o_bias: Tensor,
    pub ln2_weight: Tensor,
    pub ln2_bias: Tensor,
    pub fc1_weight: Tensor,
    pub fc1_bias: Tensor,
    pub fc2_weight: Tensor,
    pub fc2_bias: Tensor,
}

#[derive(Debug, Clone)]
pub struct VitWeights {
    pub config: VitConfig,
    pub patch_proj_weight: Tensor,
    pub patch_proj_bias: Tensor,
    pub cls_token: Option<Vec<f32>>,
    pub pos_embedding: Tensor,
    pub pre_ln_weight: Option<Tensor>,
    pub pre_ln_bias: Option<Tensor>,
    pub layers: Vec<VitLayerWeights>,
    pub post_ln_weight: Tensor,
    pub post_ln_bias: Tensor,
    pub proj_weight: Option<Tensor>,
    pub proj_bias: Option<Tensor>,
}

fn load_linear_transposed(
    st: &SafeTensors<'_>,
    candidates: &[&str],
    rows_out: usize,
    cols_in: usize,
) -> Result<Tensor, CoreError> {
    let raw = load_tensor(st, candidates, &[rows_out, cols_in])?;
    transpose_2d_cpu(&raw)
}

fn load_tensor_any_shape(
    st: &SafeTensors<'_>,
    candidates: &[&str],
    shapes: &[&[usize]],
    logical_name: &str,
) -> Result<Tensor, CoreError> {
    let mut last_err: Option<CoreError> = None;
    for &name in candidates {
        if let Ok(view) = st.tensor(name) {
            for &shape in shapes {
                if view.shape() == shape {
                    return load_tensor(st, &[name], shape);
                }
            }
            last_err = Some(CoreError::WeightLoad {
                name: name.to_string(),
                reason: format!("expected one of shapes {shapes:?}, got {:?}", view.shape()),
            });
        }
    }
    Err(last_err.unwrap_or_else(|| CoreError::WeightLoad {
        name: logical_name.to_string(),
        reason: format!("missing {logical_name} tensor"),
    }))
}

fn load_patch_projection_weight(
    st: &SafeTensors<'_>,
    candidates: &[&str],
    cfg: &VitConfig,
) -> Result<Tensor, CoreError> {
    let flat_shape = [cfg.hidden_size, cfg.patch_dim()];
    let conv_shape = [
        cfg.hidden_size,
        cfg.num_channels,
        cfg.patch_size,
        cfg.patch_size,
    ];
    for &name in candidates {
        if let Ok(view) = st.tensor(name) {
            if view.shape() == conv_shape {
                let raw = load_tensor(st, &[name], &conv_shape)?;
                let flat = Tensor::new(raw.into_vec(), TensorShape::new(flat_shape.to_vec())?)?;
                return transpose_2d_cpu(&flat);
            }
            return load_linear_transposed(st, &[name], cfg.hidden_size, cfg.patch_dim());
        }
    }
    load_linear_transposed(st, candidates, cfg.hidden_size, cfg.patch_dim())
}

impl VitWeights {
    pub fn from_safetensors_file(
        path: impl AsRef<Path>,
        config: VitConfig,
    ) -> Result<Self, CoreError> {
        let bytes = std::fs::read(path)?;
        Self::from_safetensors_bytes(&bytes, config)
    }

    pub fn from_safetensors_bytes(bytes: &[u8], config: VitConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let st = SafeTensors::deserialize(bytes).map_err(|e| CoreError::WeightLoad {
            name: "safetensors".to_string(),
            reason: e.to_string(),
        })?;
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let seq = config.seq_len();

        let patch_proj_weight = load_patch_projection_weight(
            &st,
            &[
                "vision_model.embeddings.patch_embedding.weight",
                "vit.embeddings.patch_embeddings.projection.weight",
                "embeddings.patch_embedding.weight",
            ],
            &config,
        )?;
        let patch_proj_bias = load_tensor_optional(
            &st,
            &[
                "vision_model.embeddings.patch_embedding.bias",
                "vit.embeddings.patch_embeddings.projection.bias",
                "embeddings.patch_embedding.bias",
            ],
            &[h],
        )?
        .unwrap_or_else(|| Tensor::zeros(TensorShape::new(vec![h]).unwrap()));

        let cls_token = if config.use_cls_token {
            let t = load_tensor_any_shape(
                &st,
                &[
                    "vision_model.embeddings.class_embedding",
                    "vit.embeddings.cls_token",
                    "embeddings.class_embedding",
                    "embeddings.cls_token",
                ],
                &[&[h], &[1, 1, h]],
                "class_embedding",
            )?;
            Some(t.into_vec())
        } else {
            None
        };

        let raw_pos = load_tensor_any_shape(
            &st,
            &[
                "vision_model.embeddings.position_embedding.weight",
                "vit.embeddings.position_embeddings",
                "embeddings.position_embedding.weight",
                "embeddings.position_embeddings",
            ],
            &[&[seq, h], &[1, seq, h]],
            "position_embedding",
        )?;
        let pos_embedding = Tensor::new(raw_pos.into_vec(), TensorShape::new(vec![seq, h])?)?;

        let pre_ln_weight = load_tensor_optional(
            &st,
            &[
                "vision_model.pre_layrnorm.weight",
                "vision_model.pre_layernorm.weight",
                "pre_layernorm.weight",
            ],
            &[h],
        )?;
        let pre_ln_bias = load_tensor_optional(
            &st,
            &[
                "vision_model.pre_layrnorm.bias",
                "vision_model.pre_layernorm.bias",
                "pre_layernorm.bias",
            ],
            &[h],
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p1 = format!("vision_model.encoder.layers.{i}");
            let p2 = format!("vit.encoder.layer.{i}");
            let p3 = format!("encoder.layers.{i}");

            let ln1_weight = load_tensor(
                &st,
                &[
                    &format!("{p1}.layer_norm1.weight"),
                    &format!("{p2}.layernorm_before.weight"),
                    &format!("{p3}.layer_norm1.weight"),
                ],
                &[h],
            )?;
            let ln1_bias = load_tensor(
                &st,
                &[
                    &format!("{p1}.layer_norm1.bias"),
                    &format!("{p2}.layernorm_before.bias"),
                    &format!("{p3}.layer_norm1.bias"),
                ],
                &[h],
            )?;
            let q_weight = load_linear_transposed(
                &st,
                &[
                    &format!("{p1}.self_attn.q_proj.weight"),
                    &format!("{p2}.attention.attention.query.weight"),
                    &format!("{p3}.self_attn.q_proj.weight"),
                ],
                h,
                h,
            )?;
            let q_bias = load_tensor(
                &st,
                &[
                    &format!("{p1}.self_attn.q_proj.bias"),
                    &format!("{p2}.attention.attention.query.bias"),
                    &format!("{p3}.self_attn.q_proj.bias"),
                ],
                &[h],
            )?;
            let k_weight = load_linear_transposed(
                &st,
                &[
                    &format!("{p1}.self_attn.k_proj.weight"),
                    &format!("{p2}.attention.attention.key.weight"),
                    &format!("{p3}.self_attn.k_proj.weight"),
                ],
                h,
                h,
            )?;
            let k_bias = load_tensor(
                &st,
                &[
                    &format!("{p1}.self_attn.k_proj.bias"),
                    &format!("{p2}.attention.attention.key.bias"),
                    &format!("{p3}.self_attn.k_proj.bias"),
                ],
                &[h],
            )?;
            let v_weight = load_linear_transposed(
                &st,
                &[
                    &format!("{p1}.self_attn.v_proj.weight"),
                    &format!("{p2}.attention.attention.value.weight"),
                    &format!("{p3}.self_attn.v_proj.weight"),
                ],
                h,
                h,
            )?;
            let v_bias = load_tensor(
                &st,
                &[
                    &format!("{p1}.self_attn.v_proj.bias"),
                    &format!("{p2}.attention.attention.value.bias"),
                    &format!("{p3}.self_attn.v_proj.bias"),
                ],
                &[h],
            )?;
            let o_weight = load_linear_transposed(
                &st,
                &[
                    &format!("{p1}.self_attn.out_proj.weight"),
                    &format!("{p2}.attention.output.dense.weight"),
                    &format!("{p3}.self_attn.out_proj.weight"),
                ],
                h,
                h,
            )?;
            let o_bias = load_tensor(
                &st,
                &[
                    &format!("{p1}.self_attn.out_proj.bias"),
                    &format!("{p2}.attention.output.dense.bias"),
                    &format!("{p3}.self_attn.out_proj.bias"),
                ],
                &[h],
            )?;
            let ln2_weight = load_tensor(
                &st,
                &[
                    &format!("{p1}.layer_norm2.weight"),
                    &format!("{p2}.layernorm_after.weight"),
                    &format!("{p3}.layer_norm2.weight"),
                ],
                &[h],
            )?;
            let ln2_bias = load_tensor(
                &st,
                &[
                    &format!("{p1}.layer_norm2.bias"),
                    &format!("{p2}.layernorm_after.bias"),
                    &format!("{p3}.layer_norm2.bias"),
                ],
                &[h],
            )?;
            let fc1_weight = load_linear_transposed(
                &st,
                &[
                    &format!("{p1}.mlp.fc1.weight"),
                    &format!("{p2}.intermediate.dense.weight"),
                    &format!("{p3}.mlp.fc1.weight"),
                ],
                inter,
                h,
            )?;
            let fc1_bias = load_tensor(
                &st,
                &[
                    &format!("{p1}.mlp.fc1.bias"),
                    &format!("{p2}.intermediate.dense.bias"),
                    &format!("{p3}.mlp.fc1.bias"),
                ],
                &[inter],
            )?;
            let fc2_weight = load_linear_transposed(
                &st,
                &[
                    &format!("{p1}.mlp.fc2.weight"),
                    &format!("{p2}.output.dense.weight"),
                    &format!("{p3}.mlp.fc2.weight"),
                ],
                h,
                inter,
            )?;
            let fc2_bias = load_tensor(
                &st,
                &[
                    &format!("{p1}.mlp.fc2.bias"),
                    &format!("{p2}.output.dense.bias"),
                    &format!("{p3}.mlp.fc2.bias"),
                ],
                &[h],
            )?;

            layers.push(VitLayerWeights {
                ln1_weight,
                ln1_bias,
                q_weight,
                q_bias,
                k_weight,
                k_bias,
                v_weight,
                v_bias,
                o_weight,
                o_bias,
                ln2_weight,
                ln2_bias,
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
            });
        }

        let post_ln_weight = load_tensor(
            &st,
            &[
                "vision_model.post_layernorm.weight",
                "vit.layernorm.weight",
                "post_layernorm.weight",
            ],
            &[h],
        )?;
        let post_ln_bias = load_tensor(
            &st,
            &[
                "vision_model.post_layernorm.bias",
                "vit.layernorm.bias",
                "post_layernorm.bias",
            ],
            &[h],
        )?;

        let proj_weight = if let Ok(view) = st.tensor("visual_projection.weight") {
            let s = view.shape();
            if s.len() == 2 && s[1] == h {
                Some(load_linear_transposed(
                    &st,
                    &["visual_projection.weight"],
                    s[0],
                    s[1],
                )?)
            } else {
                None
            }
        } else {
            None
        };
        let proj_bias = if let Some(pw) = &proj_weight {
            let out_dim = pw.shape().dims()[1];
            load_tensor_optional(&st, &["visual_projection.bias"], &[out_dim])?
        } else {
            None
        };

        Ok(Self {
            config,
            patch_proj_weight,
            patch_proj_bias,
            cls_token,
            pos_embedding,
            pre_ln_weight,
            pre_ln_bias,
            layers,
            post_ln_weight,
            post_ln_bias,
            proj_weight,
            proj_bias,
        })
    }

    pub fn output_dim(&self) -> usize {
        self.proj_weight
            .as_ref()
            .map_or(self.config.hidden_size, |p| p.shape().dims()[1])
    }

    pub fn weight_bytes(&self) -> usize {
        let opt_tensor_len = |t: &Option<Tensor>| t.as_ref().map_or(0, |x| x.as_slice().len());
        let top = self.patch_proj_weight.as_slice().len()
            + self.patch_proj_bias.as_slice().len()
            + self.cls_token.as_ref().map_or(0, Vec::len)
            + self.pos_embedding.as_slice().len()
            + opt_tensor_len(&self.pre_ln_weight)
            + opt_tensor_len(&self.pre_ln_bias)
            + self.post_ln_weight.as_slice().len()
            + self.post_ln_bias.as_slice().len()
            + opt_tensor_len(&self.proj_weight)
            + opt_tensor_len(&self.proj_bias);
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                l.ln1_weight.as_slice().len()
                    + l.ln1_bias.as_slice().len()
                    + l.q_weight.as_slice().len()
                    + l.q_bias.as_slice().len()
                    + l.k_weight.as_slice().len()
                    + l.k_bias.as_slice().len()
                    + l.v_weight.as_slice().len()
                    + l.v_bias.as_slice().len()
                    + l.o_weight.as_slice().len()
                    + l.o_bias.as_slice().len()
                    + l.ln2_weight.as_slice().len()
                    + l.ln2_bias.as_slice().len()
                    + l.fc1_weight.as_slice().len()
                    + l.fc1_bias.as_slice().len()
                    + l.fc2_weight.as_slice().len()
                    + l.fc2_bias.as_slice().len()
            })
            .sum();
        (top + layers) * std::mem::size_of::<f32>()
    }

    pub fn forward_image_cpu(&self, image_chw: &[f32]) -> Result<Vec<f32>, CoreError> {
        let patches = extract_patches_im2col_cpu(
            image_chw,
            self.config.num_channels,
            self.config.image_size,
            self.config.image_size,
            self.config.patch_size,
        )?;
        let patch_emb = matmul_bias_cpu(&patches, &self.patch_proj_weight, &self.patch_proj_bias)?;

        let seq = self.config.seq_len();
        let h = self.config.hidden_size;
        let mut seq_data = Vec::with_capacity(seq * h);
        if let Some(cls) = &self.cls_token {
            seq_data.extend_from_slice(cls);
        }
        seq_data.extend_from_slice(patch_emb.as_slice());

        let added = vec_add_cpu(&seq_data, self.pos_embedding.as_slice())?;
        let mut hidden = Tensor::new(added, TensorShape::new(vec![seq, h])?)?;
        if let (Some(w), Some(b)) = (&self.pre_ln_weight, &self.pre_ln_bias) {
            hidden = layer_norm_cpu(&hidden, w, b, self.config.layer_norm_eps)?;
        }

        let mask = vec![1_u32; seq];
        for layer in &self.layers {
            let ln1 = layer_norm_cpu(
                &hidden,
                &layer.ln1_weight,
                &layer.ln1_bias,
                self.config.layer_norm_eps,
            )?;
            let q = matmul_bias_cpu(&ln1, &layer.q_weight, &layer.q_bias)?;
            let k = matmul_bias_cpu(&ln1, &layer.k_weight, &layer.k_bias)?;
            let v = matmul_bias_cpu(&ln1, &layer.v_weight, &layer.v_bias)?;
            let attn =
                multi_head_attention_cpu(&q, &k, &v, &mask, self.config.num_attention_heads)?;
            let attn_o = matmul_bias_cpu(&attn, &layer.o_weight, &layer.o_bias)?;
            let res1_vec = vec_add_cpu(hidden.as_slice(), attn_o.as_slice())?;
            let res1 = Tensor::new(res1_vec, TensorShape::new(vec![seq, h])?)?;

            let ln2 = layer_norm_cpu(
                &res1,
                &layer.ln2_weight,
                &layer.ln2_bias,
                self.config.layer_norm_eps,
            )?;
            let fc1 = matmul_bias_cpu(&ln2, &layer.fc1_weight, &layer.fc1_bias)?;
            let act = gelu_cpu(&fc1)?;
            let fc2 = matmul_bias_cpu(&act, &layer.fc2_weight, &layer.fc2_bias)?;
            let res2_vec = vec_add_cpu(res1.as_slice(), fc2.as_slice())?;
            hidden = Tensor::new(res2_vec, TensorShape::new(vec![seq, h])?)?;
        }

        let normed = layer_norm_cpu(
            &hidden,
            &self.post_ln_weight,
            &self.post_ln_bias,
            self.config.layer_norm_eps,
        )?;
        let pooled_vec = pool_cpu(&normed, &mask, self.config.pooling)?;
        let final_vec = if let Some(pw) = &self.proj_weight {
            let out_dim = pw.shape().dims()[1];
            let bias = self
                .proj_bias
                .clone()
                .unwrap_or_else(|| Tensor::zeros(TensorShape::new(vec![out_dim]).unwrap()));
            let inp = Tensor::new(pooled_vec, TensorShape::new(vec![1, h])?)?;
            matmul_bias_cpu(&inp, pw, &bias)?.into_vec()
        } else {
            pooled_vec
        };
        Ok(l2_normalize_cpu(&final_vec))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use safetensors::tensor::{Dtype, TensorView, serialize};

    use super::*;

    #[test]
    fn parses_hf_vit_and_siglip_configs_and_extracts_im2col_patches() {
        let clip_json = r#"{
            "model_type": "clip",
            "vision_config": {
                "image_size": 224,
                "patch_size": 16,
                "num_channels": 3,
                "hidden_size": 768,
                "num_hidden_layers": 12,
                "num_attention_heads": 12,
                "intermediate_size": 3072
            }
        }"#;
        let clip_cfg = VitConfig::from_hf_config_str(clip_json).unwrap();
        assert_eq!(clip_cfg.num_patches(), 196);
        assert_eq!(clip_cfg.seq_len(), 197);
        assert!(clip_cfg.use_cls_token);
        assert_eq!(clip_cfg.pooling, PoolingStrategy::Cls);

        let siglip_json = r#"{
            "model_type": "siglip",
            "vision_config": {
                "image_size": 384,
                "patch_size": 16,
                "hidden_size": 1152,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "intermediate_size": 4304
            }
        }"#;
        let sig_cfg = VitConfig::from_hf_config_str(siglip_json).unwrap();
        assert_eq!(sig_cfg.num_patches(), 576);
        assert!(!sig_cfg.use_cls_token);
        assert_eq!(sig_cfg.pooling, PoolingStrategy::Mean);

        let img: Vec<f32> = (0..3 * 4 * 4).map(|i| i as f32).collect();
        let patches = extract_patches_im2col_cpu(&img, 3, 4, 4, 2).unwrap();
        assert_eq!(patches.shape().dims(), &[4, 12]);
        assert_eq!(&patches.as_slice()[0..4], &[0.0, 1.0, 4.0, 5.0]);
    }

    #[test]
    fn loads_synthetic_vit_and_siglip_safetensors_and_outputs_unit_vector() {
        let cfg = VitConfig {
            image_size: 8,
            patch_size: 4,
            num_channels: 3,
            hidden_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            intermediate_size: 32,
            layer_norm_eps: 1e-6,
            use_cls_token: true,
            pooling: PoolingStrategy::Cls,
        };
        let fill = |shape: Vec<usize>, seed: f32| -> (Vec<usize>, Vec<f32>) {
            let n: usize = shape.iter().product();
            let v = (0..n)
                .map(|i| (((i % 11) as f32) - 5.0) * 0.03 + seed)
                .collect();
            (shape, v)
        };
        let mut raw: Vec<(&str, Vec<usize>, Vec<f32>)> = Vec::new();
        let (s, d) = fill(vec![16, 3, 4, 4], 0.02);
        raw.push(("vision_model.embeddings.patch_embedding.weight", s, d));
        raw.push((
            "vision_model.embeddings.patch_embedding.bias",
            vec![16],
            vec![0.01; 16],
        ));
        raw.push((
            "vision_model.embeddings.class_embedding",
            vec![16],
            vec![0.03; 16],
        ));
        let (s, d) = fill(vec![5, 16], -0.01);
        raw.push(("vision_model.embeddings.position_embedding.weight", s, d));
        raw.push((
            "vision_model.encoder.layers.0.layer_norm1.weight",
            vec![16],
            vec![1.0; 16],
        ));
        raw.push((
            "vision_model.encoder.layers.0.layer_norm1.bias",
            vec![16],
            vec![0.0; 16],
        ));
        for (n, seed) in [
            (
                "vision_model.encoder.layers.0.self_attn.q_proj.weight",
                0.01,
            ),
            (
                "vision_model.encoder.layers.0.self_attn.k_proj.weight",
                -0.01,
            ),
            (
                "vision_model.encoder.layers.0.self_attn.v_proj.weight",
                0.015,
            ),
            (
                "vision_model.encoder.layers.0.self_attn.out_proj.weight",
                0.02,
            ),
        ] {
            let (s, d) = fill(vec![16, 16], seed);
            raw.push((n, s, d));
        }
        for n in [
            "vision_model.encoder.layers.0.self_attn.q_proj.bias",
            "vision_model.encoder.layers.0.self_attn.k_proj.bias",
            "vision_model.encoder.layers.0.self_attn.v_proj.bias",
            "vision_model.encoder.layers.0.self_attn.out_proj.bias",
        ] {
            raw.push((n, vec![16], vec![0.0; 16]));
        }
        raw.push((
            "vision_model.encoder.layers.0.layer_norm2.weight",
            vec![16],
            vec![1.0; 16],
        ));
        raw.push((
            "vision_model.encoder.layers.0.layer_norm2.bias",
            vec![16],
            vec![0.0; 16],
        ));
        let (s, d) = fill(vec![32, 16], 0.01);
        raw.push(("vision_model.encoder.layers.0.mlp.fc1.weight", s, d));
        raw.push((
            "vision_model.encoder.layers.0.mlp.fc1.bias",
            vec![32],
            vec![0.0; 32],
        ));
        let (s, d) = fill(vec![16, 32], -0.01);
        raw.push(("vision_model.encoder.layers.0.mlp.fc2.weight", s, d));
        raw.push((
            "vision_model.encoder.layers.0.mlp.fc2.bias",
            vec![16],
            vec![0.0; 16],
        ));
        raw.push((
            "vision_model.post_layernorm.weight",
            vec![16],
            vec![1.0; 16],
        ));
        raw.push(("vision_model.post_layernorm.bias", vec![16], vec![0.0; 16]));
        let (s, d) = fill(vec![8, 16], 0.02);
        raw.push(("visual_projection.weight", s, d));

        let byte_vecs: Vec<(&str, Vec<usize>, Vec<u8>)> = raw
            .into_iter()
            .map(|(n, s, v)| (n, s, v.into_iter().flat_map(f32::to_le_bytes).collect()))
            .collect();
        let mut map = HashMap::new();
        for (n, s, b) in &byte_vecs {
            map.insert(
                (*n).to_string(),
                TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
            );
        }
        let st_bytes = serialize(&map, None).unwrap();
        let mut weights = VitWeights::from_safetensors_bytes(&st_bytes, cfg).unwrap();
        assert_eq!(weights.output_dim(), 8);

        let img: Vec<f32> = (0..3 * 8 * 8).map(|i| ((i % 23) as f32) * 0.05).collect();
        let emb = weights.forward_image_cpu(&img).unwrap();
        assert_eq!(emb.len(), 8);
        let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);

        let h = 16;
        let inter = 32;
        let patch_dim = 3 * 4 * 4;
        let emb_elems = h * patch_dim + h + h + 5 * h;
        let layer_elems = 4 * h * h + 2 * h * inter + 9 * h + inter;
        let tail_elems = 2 * h + 8 * h;
        let expected_elems = emb_elems + layer_elems + tail_elems;
        assert_eq!(expected_elems, 3264);
        assert_eq!(
            weights.weight_bytes(),
            expected_elems * std::mem::size_of::<f32>()
        );
        assert!(weights.weight_bytes() > 0);

        weights.pre_ln_weight = Some(Tensor::zeros(TensorShape::new(vec![h]).unwrap()));
        weights.pre_ln_bias = Some(Tensor::zeros(TensorShape::new(vec![h]).unwrap()));
        weights.proj_bias = Some(Tensor::zeros(TensorShape::new(vec![8]).unwrap()));
        assert_eq!(
            weights.weight_bytes(),
            (expected_elems + 2 * h + 8) * std::mem::size_of::<f32>()
        );
        weights.cls_token = None;
        assert_eq!(
            weights.weight_bytes(),
            (expected_elems + h + 8) * std::mem::size_of::<f32>()
        );
    }

    #[test]
    fn loads_hf_vit_prefixed_tensors_with_batched_cls_and_position_embeddings() {
        let cfg = VitConfig {
            image_size: 8,
            patch_size: 4,
            num_channels: 3,
            hidden_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            intermediate_size: 32,
            layer_norm_eps: 1e-12,
            use_cls_token: true,
            pooling: PoolingStrategy::Cls,
        };
        let fill = |shape: Vec<usize>, seed: f32| -> (Vec<usize>, Vec<f32>) {
            let n: usize = shape.iter().product();
            let v = (0..n)
                .map(|i| (((i % 13) as f32) - 6.0) * 0.025 + seed)
                .collect();
            (shape, v)
        };

        let mut raw: Vec<(&str, Vec<usize>, Vec<f32>)> = Vec::new();
        let (s, d) = fill(vec![16, 3, 4, 4], 0.02);
        raw.push(("vit.embeddings.patch_embeddings.projection.weight", s, d));
        raw.push((
            "vit.embeddings.patch_embeddings.projection.bias",
            vec![16],
            vec![0.01; 16],
        ));
        raw.push(("vit.embeddings.cls_token", vec![1, 1, 16], vec![0.03; 16]));
        let (s, d) = fill(vec![1, 5, 16], -0.01);
        raw.push(("vit.embeddings.position_embeddings", s, d));
        raw.push((
            "vit.encoder.layer.0.layernorm_before.weight",
            vec![16],
            vec![1.0; 16],
        ));
        raw.push((
            "vit.encoder.layer.0.layernorm_before.bias",
            vec![16],
            vec![0.0; 16],
        ));
        for (n, seed) in [
            ("vit.encoder.layer.0.attention.attention.query.weight", 0.01),
            ("vit.encoder.layer.0.attention.attention.key.weight", -0.01),
            (
                "vit.encoder.layer.0.attention.attention.value.weight",
                0.015,
            ),
            ("vit.encoder.layer.0.attention.output.dense.weight", 0.02),
        ] {
            let (s, d) = fill(vec![16, 16], seed);
            raw.push((n, s, d));
        }
        for n in [
            "vit.encoder.layer.0.attention.attention.query.bias",
            "vit.encoder.layer.0.attention.attention.key.bias",
            "vit.encoder.layer.0.attention.attention.value.bias",
            "vit.encoder.layer.0.attention.output.dense.bias",
        ] {
            raw.push((n, vec![16], vec![0.0; 16]));
        }
        raw.push((
            "vit.encoder.layer.0.layernorm_after.weight",
            vec![16],
            vec![1.0; 16],
        ));
        raw.push((
            "vit.encoder.layer.0.layernorm_after.bias",
            vec![16],
            vec![0.0; 16],
        ));
        let (s, d) = fill(vec![32, 16], 0.01);
        raw.push(("vit.encoder.layer.0.intermediate.dense.weight", s, d));
        raw.push((
            "vit.encoder.layer.0.intermediate.dense.bias",
            vec![32],
            vec![0.0; 32],
        ));
        let (s, d) = fill(vec![16, 32], -0.01);
        raw.push(("vit.encoder.layer.0.output.dense.weight", s, d));
        raw.push((
            "vit.encoder.layer.0.output.dense.bias",
            vec![16],
            vec![0.0; 16],
        ));
        raw.push(("vit.layernorm.weight", vec![16], vec![1.0; 16]));
        raw.push(("vit.layernorm.bias", vec![16], vec![0.0; 16]));

        let byte_vecs: Vec<(&str, Vec<usize>, Vec<u8>)> = raw
            .into_iter()
            .map(|(n, s, v)| (n, s, v.into_iter().flat_map(f32::to_le_bytes).collect()))
            .collect();
        let mut map = HashMap::new();
        for (n, s, b) in &byte_vecs {
            map.insert(
                (*n).to_string(),
                TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
            );
        }
        let st_bytes = serialize(&map, None).unwrap();
        let weights = VitWeights::from_safetensors_bytes(&st_bytes, cfg).unwrap();
        assert_eq!(weights.output_dim(), 16);

        let img: Vec<f32> = (0..3 * 8 * 8).map(|i| ((i % 19) as f32) * 0.04).collect();
        let emb = weights.forward_image_cpu(&img).unwrap();
        assert_eq!(emb.len(), 16);
        let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }
}

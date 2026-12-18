use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    BertConfig, BertWeights, CoreError, ModernBertConfig, ModernBertWeights, NomicConfig,
    NomicWeights, PoolingStrategy,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ModelConfig {
    Bert(BertConfig),
    Nomic(NomicConfig),
    ModernBert(ModernBertConfig),
}

#[derive(Debug, Clone)]
pub enum ModelWeights {
    Bert(Box<BertWeights>),
    Nomic(Box<NomicWeights>),
    ModernBert(Box<ModernBertWeights>),
}

#[derive(Debug, Deserialize)]
struct HfRawConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    vocab_size: Option<usize>,
    hidden_size: Option<usize>,
    n_embd: Option<usize>,
    num_hidden_layers: Option<usize>,
    n_layer: Option<usize>,
    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    n_head: Option<usize>,
    intermediate_size: Option<usize>,
    n_inner: Option<usize>,
    max_position_embeddings: Option<usize>,
    n_positions: Option<usize>,
    type_vocab_size: Option<usize>,
    layer_norm_eps: Option<f32>,
    layer_norm_epsilon: Option<f32>,
    rms_norm_eps: Option<f32>,
    norm_eps: Option<f32>,
    rope_theta: Option<f32>,
    rotary_emb_base: Option<f32>,
    pad_token_id: Option<usize>,
    #[serde(rename = "_name_or_path")]
    name_or_path: Option<String>,
}

impl ModelConfig {
    pub fn arch_name(&self) -> &'static str {
        match self {
            Self::Bert(c) if c.position_offset > 0 => "roberta",
            Self::Bert(_) => "bert",
            Self::Nomic(_) => "nomic_bert",
            Self::ModernBert(c) if c.is_causal => "causal_decoder",
            Self::ModernBert(_) => "modernbert",
        }
    }

    pub fn hidden_size(&self) -> usize {
        match self {
            Self::Bert(c) => c.hidden_size,
            Self::Nomic(c) => c.hidden_size,
            Self::ModernBert(c) => c.hidden_size,
        }
    }

    pub fn from_hf_config_file(
        path: impl AsRef<Path>,
        pooling_override: Option<PoolingStrategy>,
    ) -> Result<Self, CoreError> {
        let path = path.as_ref();
        let json = std::fs::read_to_string(path)?;
        let detected = if pooling_override.is_none() {
            detect_sentence_transformers_pooling(path)
        } else {
            None
        };
        Self::from_hf_config_str(&json, pooling_override.or(detected))
    }

    pub fn from_hf_config_str(
        json: &str,
        pooling_override: Option<PoolingStrategy>,
    ) -> Result<Self, CoreError> {
        let raw: HfRawConfig =
            serde_json::from_str(json).map_err(|e| CoreError::InvalidConfig(e.to_string()))?;
        let is_nomic = raw
            .model_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("nomic_bert"))
            || raw.architectures.as_ref().is_some_and(|archs| {
                archs
                    .iter()
                    .any(|a| a.to_ascii_lowercase().contains("nomic"))
            });
        let is_causal_decoder = raw.model_type.as_deref().is_some_and(|t| {
            let l = t.to_ascii_lowercase();
            l == "llama" || l == "qwen2" || l == "qwen3" || l == "mistral" || l == "gemma"
        }) || raw.architectures.as_ref().is_some_and(|archs| {
            archs.iter().any(|a| {
                let l = a.to_ascii_lowercase();
                l.contains("llama") || l.contains("qwen") || l.contains("mistral")
            })
        });
        let is_modernbert = raw
            .model_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("modernbert"))
            || raw.architectures.as_ref().is_some_and(|archs| {
                archs
                    .iter()
                    .any(|a| a.to_ascii_lowercase().contains("modernbert"))
            });
        let is_roberta = raw.model_type.as_deref().is_some_and(|t| {
            let lower = t.to_ascii_lowercase();
            lower == "roberta" || lower == "xlm-roberta"
        }) || raw.architectures.as_ref().is_some_and(|archs| {
            archs
                .iter()
                .any(|a| a.to_ascii_lowercase().contains("roberta"))
        });

        let hidden_size = raw
            .hidden_size
            .or(raw.n_embd)
            .ok_or_else(|| CoreError::InvalidConfig("missing hidden_size / n_embd".into()))?;
        let num_hidden_layers = raw
            .num_hidden_layers
            .or(raw.n_layer)
            .ok_or_else(|| CoreError::InvalidConfig("missing num_hidden_layers".into()))?;
        let num_attention_heads = raw
            .num_attention_heads
            .or(raw.n_head)
            .ok_or_else(|| CoreError::InvalidConfig("missing num_attention_heads".into()))?;
        let intermediate_size = raw
            .intermediate_size
            .or(raw.n_inner)
            .unwrap_or(hidden_size * 4);
        let max_positions = raw.max_position_embeddings.or(raw.n_positions);
        let type_vocab_size = raw.type_vocab_size;
        let layer_norm_eps = raw.layer_norm_eps.or(raw.layer_norm_epsilon);

        if is_causal_decoder || is_modernbert {
            let defaults = ModernBertConfig::modern_bert_base();
            let default_pooling = if is_causal_decoder {
                PoolingStrategy::LastToken
            } else {
                PoolingStrategy::Mean
            };
            let cfg = ModernBertConfig {
                vocab_size: raw.vocab_size.unwrap_or(defaults.vocab_size),
                hidden_size,
                num_hidden_layers,
                num_attention_heads,
                num_kv_heads: raw.num_key_value_heads.unwrap_or(num_attention_heads),
                intermediate_size,
                max_seq_len: max_positions.unwrap_or(defaults.max_seq_len),
                norm_eps: raw
                    .rms_norm_eps
                    .or(raw.norm_eps)
                    .or(layer_norm_eps)
                    .unwrap_or(defaults.norm_eps),
                rope_theta: raw
                    .rope_theta
                    .or(raw.rotary_emb_base)
                    .unwrap_or(defaults.rope_theta),
                pooling: pooling_override.unwrap_or(default_pooling),
                is_causal: is_causal_decoder,
            };
            cfg.validate()?;
            Ok(Self::ModernBert(cfg))
        } else if is_nomic {
            let defaults = NomicConfig::nomic_embed_text_v1_5();
            let cfg = NomicConfig {
                vocab_size: raw.vocab_size.unwrap_or(defaults.vocab_size),
                hidden_size,
                num_hidden_layers,
                num_attention_heads,
                intermediate_size,
                max_seq_len: max_positions.unwrap_or(defaults.max_seq_len),
                type_vocab_size: type_vocab_size.unwrap_or(defaults.type_vocab_size),
                layer_norm_eps: layer_norm_eps.unwrap_or(defaults.layer_norm_eps),
                rope_theta: raw
                    .rope_theta
                    .or(raw.rotary_emb_base)
                    .unwrap_or(defaults.rope_theta),
                pooling: pooling_override.unwrap_or(defaults.pooling),
            };
            cfg.validate()?;
            Ok(Self::Nomic(cfg))
        } else if is_roberta {
            let cfg = BertConfig {
                vocab_size: raw.vocab_size.unwrap_or(250_002),
                hidden_size,
                num_hidden_layers,
                num_attention_heads,
                intermediate_size,
                max_position_embeddings: max_positions.unwrap_or(514),
                type_vocab_size: type_vocab_size.unwrap_or(1),
                layer_norm_eps: layer_norm_eps.unwrap_or(1e-5),
                pooling: pooling_override.unwrap_or(PoolingStrategy::Mean),
                position_offset: raw.pad_token_id.unwrap_or(1) + 1,
            };
            cfg.validate()?;
            Ok(Self::Bert(cfg))
        } else {
            let defaults = BertConfig::bge_small_en_v1_5();
            let inferred_pooling = pooling_override
                .or_else(|| infer_bert_pooling_from_name(raw.name_or_path.as_deref()))
                .unwrap_or(defaults.pooling);
            let cfg = BertConfig {
                vocab_size: raw.vocab_size.unwrap_or(defaults.vocab_size),
                hidden_size,
                num_hidden_layers,
                num_attention_heads,
                intermediate_size,
                max_position_embeddings: max_positions.unwrap_or(defaults.max_position_embeddings),
                type_vocab_size: type_vocab_size.unwrap_or(defaults.type_vocab_size),
                layer_norm_eps: layer_norm_eps.unwrap_or(defaults.layer_norm_eps),
                pooling: inferred_pooling,
                position_offset: 0,
            };
            cfg.validate()?;
            Ok(Self::Bert(cfg))
        }
    }
}

impl ModelWeights {
    pub fn config(&self) -> ModelConfig {
        match self {
            Self::Bert(w) => ModelConfig::Bert(w.config.clone()),
            Self::Nomic(w) => ModelConfig::Nomic(w.config.clone()),
            Self::ModernBert(w) => ModelConfig::ModernBert(w.config.clone()),
        }
    }

    pub fn from_safetensors_file(
        path: impl AsRef<Path>,
        config: ModelConfig,
    ) -> Result<Self, CoreError> {
        match config {
            ModelConfig::Bert(cfg) => Ok(Self::Bert(Box::new(BertWeights::from_safetensors_file(
                path, cfg,
            )?))),
            ModelConfig::Nomic(cfg) => Ok(Self::Nomic(Box::new(
                NomicWeights::from_safetensors_file(path, cfg)?,
            ))),
            ModelConfig::ModernBert(cfg) => Ok(Self::ModernBert(Box::new(
                ModernBertWeights::from_safetensors_file(path, cfg)?,
            ))),
        }
    }
}

fn infer_bert_pooling_from_name(name_or_path: Option<&str>) -> Option<PoolingStrategy> {
    let lower = name_or_path?.to_ascii_lowercase();
    if [
        "minilm",
        "sentence-transformers",
        "multi-qa-",
        "paraphrase-",
        "mpnet",
        "e5-",
        "gte-",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        Some(PoolingStrategy::Mean)
    } else {
        None
    }
}

fn detect_sentence_transformers_pooling(config_path: &Path) -> Option<PoolingStrategy> {
    let pooling_path = config_path.parent()?.join("1_Pooling").join("config.json");
    let raw = std::fs::read_to_string(pooling_path).ok()?;
    parse_sentence_transformers_pooling_str(&raw)
}

fn parse_sentence_transformers_pooling_str(json: &str) -> Option<PoolingStrategy> {
    let val: serde_json::Value = serde_json::from_str(json).ok()?;
    if let Some(mode) = val.get("pooling_mode").and_then(|v| v.as_str()) {
        return match mode.to_ascii_lowercase().as_str() {
            "mean" | "mean_sqrt_len_tokens" | "weightedmean" => Some(PoolingStrategy::Mean),
            "cls" => Some(PoolingStrategy::Cls),
            "lasttoken" | "last_token" => Some(PoolingStrategy::LastToken),
            _ => None,
        };
    }
    let bool_true = |key: &str| val.get(key).and_then(|v| v.as_bool()) == Some(true);
    if bool_true("pooling_mode_mean_tokens")
        || bool_true("pooling_mode_mean_sqrt_len_tokens")
        || bool_true("pooling_mode_weightedmean_tokens")
    {
        Some(PoolingStrategy::Mean)
    } else if bool_true("pooling_mode_cls_token") {
        Some(PoolingStrategy::Cls)
    } else if bool_true("pooling_mode_lasttoken") {
        Some(PoolingStrategy::LastToken)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_bert_config_with_default_and_override_pooling() {
        let json = r#"{
            "model_type": "bert",
            "architectures": ["BertModel"],
            "vocab_size": 30522,
            "hidden_size": 384,
            "num_hidden_layers": 6,
            "num_attention_heads": 12,
            "intermediate_size": 1536,
            "max_position_embeddings": 512,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12
        }"#;
        let parsed = ModelConfig::from_hf_config_str(json, None).unwrap();
        let ModelConfig::Bert(cfg) = parsed else {
            panic!("expected BertConfig");
        };
        assert_eq!(cfg.num_hidden_layers, 6);
        assert_eq!(cfg.pooling, PoolingStrategy::Cls);

        let mean_parsed =
            ModelConfig::from_hf_config_str(json, Some(PoolingStrategy::Mean)).unwrap();
        let ModelConfig::Bert(mean_cfg) = mean_parsed else {
            panic!("expected BertConfig");
        };
        assert_eq!(mean_cfg.pooling, PoolingStrategy::Mean);
    }

    #[test]
    fn parses_hf_nomic_config_aliases() {
        let json = r#"{
            "model_type": "nomic_bert",
            "architectures": ["NomicBertModel"],
            "vocab_size": 30528,
            "n_embd": 768,
            "n_layer": 12,
            "n_head": 12,
            "n_inner": 3072,
            "n_positions": 8192,
            "type_vocab_size": 2,
            "layer_norm_epsilon": 1e-12,
            "rotary_emb_base": 1000.0
        }"#;
        let parsed = ModelConfig::from_hf_config_str(json, None).unwrap();
        let ModelConfig::Nomic(cfg) = parsed else {
            panic!("expected NomicConfig");
        };
        assert_eq!(cfg.hidden_size, 768);
        assert_eq!(cfg.max_seq_len, 8192);
        assert_eq!(cfg.rope_theta, 1000.0);
        assert_eq!(cfg.pooling, PoolingStrategy::Mean);
    }

    #[test]
    fn parses_hf_xlm_roberta_config_with_position_offset() {
        let json = r#"{
            "model_type": "xlm-roberta",
            "architectures": ["XLMRobertaModel"],
            "vocab_size": 250002,
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
            "max_position_embeddings": 514,
            "type_vocab_size": 1,
            "pad_token_id": 1,
            "layer_norm_eps": 1e-5
        }"#;
        let parsed = ModelConfig::from_hf_config_str(json, None).unwrap();
        assert_eq!(parsed.arch_name(), "roberta");
        let ModelConfig::Bert(cfg) = parsed else {
            panic!("expected BertConfig");
        };
        assert_eq!(cfg.position_offset, 2);
        assert_eq!(cfg.max_position_embeddings, 514);
        assert_eq!(cfg.type_vocab_size, 1);
        assert_eq!(cfg.pooling, PoolingStrategy::Mean);
    }

    #[test]
    fn parses_hf_modernbert_and_causal_decoder_configs() {
        let mb_json = r#"{
            "model_type": "modernbert",
            "architectures": ["ModernBertModel"],
            "vocab_size": 50368,
            "hidden_size": 768,
            "num_hidden_layers": 22,
            "num_attention_heads": 12,
            "intermediate_size": 1152,
            "max_position_embeddings": 8192,
            "norm_eps": 1e-5,
            "rope_theta": 160000.0
        }"#;
        let mb = ModelConfig::from_hf_config_str(mb_json, None).unwrap();
        assert_eq!(mb.arch_name(), "modernbert");
        let ModelConfig::ModernBert(mb_cfg) = mb else {
            panic!("expected ModernBertConfig");
        };
        assert!(!mb_cfg.is_causal);
        assert_eq!(mb_cfg.pooling, PoolingStrategy::Mean);
        assert_eq!(mb_cfg.rope_theta, 160000.0);

        let qwen_json = r#"{
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "intermediate_size": 2816,
            "max_position_embeddings": 32768,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        }"#;
        let qwen = ModelConfig::from_hf_config_str(qwen_json, None).unwrap();
        assert_eq!(qwen.arch_name(), "causal_decoder");
        let ModelConfig::ModernBert(qwen_cfg) = qwen else {
            panic!("expected ModernBertConfig");
        };
        assert!(qwen_cfg.is_causal);
        assert_eq!(qwen_cfg.num_kv_heads, 2);
        assert_eq!(qwen_cfg.pooling, PoolingStrategy::LastToken);
    }

    #[test]
    fn infers_mean_pooling_from_name_or_path_and_1_pooling_config() {
        let minilm_json = r#"{
            "_name_or_path": "nreimers/MiniLM-L6-H384-uncased",
            "model_type": "bert",
            "vocab_size": 30522,
            "hidden_size": 384,
            "num_hidden_layers": 6,
            "num_attention_heads": 12,
            "intermediate_size": 1536,
            "max_position_embeddings": 512,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12
        }"#;
        let parsed = ModelConfig::from_hf_config_str(minilm_json, None).unwrap();
        let ModelConfig::Bert(cfg) = parsed else {
            panic!("expected BertConfig");
        };
        assert_eq!(cfg.pooling, PoolingStrategy::Mean);

        let dir = std::env::temp_dir().join("embedroute_pooling_cfg_test");
        let pooling_dir = dir.join("1_Pooling");
        std::fs::create_dir_all(&pooling_dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"bert","vocab_size":30522,"hidden_size":384,"num_hidden_layers":6,"num_attention_heads":12,"intermediate_size":1536}"#,
        )
        .unwrap();
        std::fs::write(
            pooling_dir.join("config.json"),
            r#"{"word_embedding_dimension":384,"pooling_mode_cls_token":false,"pooling_mode_mean_tokens":true}"#,
        )
        .unwrap();
        let from_file = ModelConfig::from_hf_config_file(dir.join("config.json"), None).unwrap();
        let ModelConfig::Bert(file_cfg) = from_file else {
            panic!("expected BertConfig");
        };
        assert_eq!(file_cfg.pooling, PoolingStrategy::Mean);

        std::fs::write(
            pooling_dir.join("config.json"),
            r#"{"pooling_mode":"lasttoken"}"#,
        )
        .unwrap();
        let v5_file = ModelConfig::from_hf_config_file(dir.join("config.json"), None).unwrap();
        let ModelConfig::Bert(v5_cfg) = v5_file else {
            panic!("expected BertConfig");
        };
        assert_eq!(v5_cfg.pooling, PoolingStrategy::LastToken);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

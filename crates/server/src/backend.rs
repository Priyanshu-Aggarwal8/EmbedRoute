use std::sync::Arc;

use embedroute_core::{BertWeights, ModelWeights, NomicWeights, Tokenizer, WordPieceTokenizer};
use embedroute_gpu::{GpuBertModel, GpuContext, GpuNomicModel, WeightPrecision};
use embedroute_router::{RouterError, TextEmbedder};

enum ComputeEngine {
    BertGpu(Box<(GpuContext, GpuBertModel)>),
    BertCpu(Box<BertWeights>),
    NomicGpu(Box<(GpuContext, GpuNomicModel)>),
    NomicCpu(Box<NomicWeights>),
}

pub struct BertEmbedder {
    tokenizer: Arc<WordPieceTokenizer>,
    max_seq_len: usize,
    dim: usize,
    arch: &'static str,
    precision: &'static str,
    model_name: String,
    adapter_name: String,
    engine: ComputeEngine,
}

impl BertEmbedder {
    pub fn from_weights(
        weights: BertWeights,
        tokenizer: Arc<WordPieceTokenizer>,
        max_seq_len: usize,
        model_name: impl Into<String>,
        force_cpu: bool,
    ) -> Result<Self, RouterError> {
        Self::from_weights_with_precision(
            weights,
            tokenizer,
            max_seq_len,
            model_name,
            WeightPrecision::F32,
            force_cpu,
        )
    }

    pub fn from_weights_with_precision(
        weights: BertWeights,
        tokenizer: Arc<WordPieceTokenizer>,
        max_seq_len: usize,
        model_name: impl Into<String>,
        precision: WeightPrecision,
        force_cpu: bool,
    ) -> Result<Self, RouterError> {
        Self::from_model_weights(
            ModelWeights::Bert(Box::new(weights)),
            tokenizer,
            max_seq_len,
            model_name,
            precision,
            force_cpu,
        )
    }

    pub fn from_nomic_weights(
        weights: NomicWeights,
        tokenizer: Arc<WordPieceTokenizer>,
        max_seq_len: usize,
        model_name: impl Into<String>,
        precision: WeightPrecision,
        force_cpu: bool,
    ) -> Result<Self, RouterError> {
        Self::from_model_weights(
            ModelWeights::Nomic(Box::new(weights)),
            tokenizer,
            max_seq_len,
            model_name,
            precision,
            force_cpu,
        )
    }

    pub fn from_model_weights(
        weights: ModelWeights,
        tokenizer: Arc<WordPieceTokenizer>,
        max_seq_len: usize,
        model_name: impl Into<String>,
        precision: WeightPrecision,
        force_cpu: bool,
    ) -> Result<Self, RouterError> {
        let model_name = model_name.into();
        let precision_str = match precision {
            WeightPrecision::F32 => "f32",
            WeightPrecision::F16Packed => "f16_packed",
        };

        match weights {
            ModelWeights::Bert(bert) => {
                let dim = bert.config.hidden_size;
                if !force_cpu
                    && let Ok(ctx) = GpuContext::new()
                    && let Ok(model) =
                        GpuBertModel::from_weights_with_precision(&ctx, &bert, precision)
                {
                    let adapter_name =
                        format!("{} ({:?})", ctx.adapter_info.name, ctx.adapter_info.backend);
                    return Ok(Self {
                        tokenizer,
                        max_seq_len,
                        dim,
                        arch: "bert",
                        precision: precision_str,
                        model_name,
                        adapter_name,
                        engine: ComputeEngine::BertGpu(Box::new((ctx, model))),
                    });
                }
                Ok(Self {
                    tokenizer,
                    max_seq_len,
                    dim,
                    arch: "bert",
                    precision: "f32",
                    model_name,
                    adapter_name: "cpu-golden".to_string(),
                    engine: ComputeEngine::BertCpu(bert),
                })
            }
            ModelWeights::Nomic(nomic) => {
                let dim = nomic.config.hidden_size;
                if !force_cpu
                    && let Ok(ctx) = GpuContext::new()
                    && let Ok(model) =
                        GpuNomicModel::from_weights_with_precision(&ctx, &nomic, precision)
                {
                    let adapter_name =
                        format!("{} ({:?})", ctx.adapter_info.name, ctx.adapter_info.backend);
                    return Ok(Self {
                        tokenizer,
                        max_seq_len,
                        dim,
                        arch: "nomic_bert",
                        precision: precision_str,
                        model_name,
                        adapter_name,
                        engine: ComputeEngine::NomicGpu(Box::new((ctx, model))),
                    });
                }
                Ok(Self {
                    tokenizer,
                    max_seq_len,
                    dim,
                    arch: "nomic_bert",
                    precision: "f32",
                    model_name,
                    adapter_name: "cpu-golden".to_string(),
                    engine: ComputeEngine::NomicCpu(nomic),
                })
            }
        }
    }

    pub fn backend_kind(&self) -> &'static str {
        match &self.engine {
            ComputeEngine::BertGpu(_) | ComputeEngine::NomicGpu(_) => "gpu",
            ComputeEngine::BertCpu(_) | ComputeEngine::NomicCpu(_) => "cpu",
        }
    }

    pub fn arch_kind(&self) -> &'static str {
        self.arch
    }

    pub fn precision_kind(&self) -> &'static str {
        self.precision
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn count_tokens(&self, text: &str) -> usize {
        self.tokenizer
            .encode(text, self.max_seq_len)
            .input_ids
            .len()
    }
}

impl TextEmbedder for BertEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
        self.embed_batch(&[text])?
            .into_iter()
            .next()
            .ok_or_else(|| RouterError::EmbedFailed("empty embedding batch output".to_string()))
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, RouterError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let tokenized: Vec<_> = texts
            .iter()
            .map(|text| self.tokenizer.encode(text, self.max_seq_len))
            .collect();
        let slices: Vec<(&[u32], &[u32])> = tokenized
            .iter()
            .map(|b| (b.input_ids.as_slice(), b.attention_mask.as_slice()))
            .collect();

        match &self.engine {
            ComputeEngine::BertGpu(inner) => {
                let (ctx, model) = &**inner;
                model
                    .forward_batch(ctx, &slices)
                    .map_err(|e| RouterError::EmbedFailed(e.to_string()))
            }
            ComputeEngine::BertCpu(weights) => weights
                .forward_batch_cpu(&slices)
                .map_err(|e| RouterError::EmbedFailed(e.to_string())),
            ComputeEngine::NomicGpu(inner) => {
                let (ctx, model) = &**inner;
                model
                    .forward_batch(ctx, &slices)
                    .map_err(|e| RouterError::EmbedFailed(e.to_string()))
            }
            ComputeEngine::NomicCpu(weights) => weights
                .forward_batch_cpu(&slices)
                .map_err(|e| RouterError::EmbedFailed(e.to_string())),
        }
    }
}

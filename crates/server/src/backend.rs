use std::sync::Arc;

use embedroute_core::{BertWeights, Tokenizer, WordPieceTokenizer};
use embedroute_gpu::{GpuBertModel, GpuContext};
use embedroute_router::{RouterError, TextEmbedder};

enum ComputeEngine {
    Gpu(Box<(GpuContext, GpuBertModel)>),
    Cpu(Box<BertWeights>),
}

pub struct BertEmbedder {
    tokenizer: Arc<WordPieceTokenizer>,
    max_seq_len: usize,
    dim: usize,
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
        let dim = weights.config.hidden_size;
        let model_name = model_name.into();

        if !force_cpu
            && let Ok(ctx) = GpuContext::new()
            && let Ok(model) = GpuBertModel::from_weights(&ctx, &weights)
        {
            let adapter_name =
                format!("{} ({:?})", ctx.adapter_info.name, ctx.adapter_info.backend);
            return Ok(Self {
                tokenizer,
                max_seq_len,
                dim,
                model_name,
                adapter_name,
                engine: ComputeEngine::Gpu(Box::new((ctx, model))),
            });
        }

        Ok(Self {
            tokenizer,
            max_seq_len,
            dim,
            model_name,
            adapter_name: "cpu-golden".to_string(),
            engine: ComputeEngine::Cpu(Box::new(weights)),
        })
    }

    pub fn backend_kind(&self) -> &'static str {
        match &self.engine {
            ComputeEngine::Gpu { .. } => "gpu",
            ComputeEngine::Cpu { .. } => "cpu",
        }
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
            ComputeEngine::Gpu(inner) => {
                let (ctx, model) = &**inner;
                model
                    .forward_batch(ctx, &slices)
                    .map_err(|e| RouterError::EmbedFailed(e.to_string()))
            }
            ComputeEngine::Cpu(weights) => weights
                .forward_batch_cpu(&slices)
                .map_err(|e| RouterError::EmbedFailed(e.to_string())),
        }
    }
}

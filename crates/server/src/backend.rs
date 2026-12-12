use std::sync::Arc;
use std::time::{Duration, Instant};

use embedroute_core::{
    BertWeights, ModelWeights, ModernBertWeights, NomicWeights, RerankHead, SamplingParams,
    TokenBatch, Tokenizer,
};
use embedroute_gpu::{
    GpuBertModel, GpuCausalDecoder, GpuContext, GpuCosineScorer, GpuModernBertModel, GpuNomicModel,
    WeightPrecision,
};
use embedroute_router::{MatrixScorer, RouterError, TextEmbedder};

use crate::batcher::{AtomicEmbedStats, BatcherStats, TokenBatcher};

struct GpuMatrixScorer(GpuCosineScorer);

impl MatrixScorer for GpuMatrixScorer {
    fn score_queries(&self, queries: &[f32], num_queries: usize) -> Result<Vec<f32>, RouterError> {
        self.0
            .score_queries(queries, num_queries)
            .map_err(|e| RouterError::EmbedFailed(e.to_string()))
    }
}

enum ComputeEngine {
    BertGpu(Box<(Arc<GpuContext>, GpuBertModel)>),
    BertCpu(Box<BertWeights>),
    NomicGpu(Box<(Arc<GpuContext>, GpuNomicModel)>),
    NomicCpu(Box<NomicWeights>),
    ModernBertGpu(Box<(Arc<GpuContext>, GpuModernBertModel)>),
    ModernBertCpu(Box<ModernBertWeights>),
}

impl ComputeEngine {
    fn run_batch(&self, slices: &[(&[u32], &[u32])]) -> Result<Vec<Vec<f32>>, String> {
        self.run_batch_with_norm(slices, true)
    }

    fn run_batch_with_norm(
        &self,
        slices: &[(&[u32], &[u32])],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        match self {
            ComputeEngine::BertGpu(inner) => {
                let (ctx, model) = &**inner;
                model
                    .forward_batch_with_norm(ctx, slices, normalize)
                    .map_err(|e| e.to_string())
            }
            ComputeEngine::BertCpu(weights) => weights
                .forward_batch_cpu_with_norm(slices, normalize)
                .map_err(|e| e.to_string()),
            ComputeEngine::NomicGpu(inner) => {
                let (ctx, model) = &**inner;
                model
                    .forward_batch_with_norm(ctx, slices, normalize)
                    .map_err(|e| e.to_string())
            }
            ComputeEngine::NomicCpu(weights) => weights
                .forward_batch_cpu_with_norm(slices, normalize)
                .map_err(|e| e.to_string()),
            ComputeEngine::ModernBertGpu(inner) => {
                let (ctx, model) = &**inner;
                model
                    .forward_batch_with_norm(ctx, slices, normalize)
                    .map_err(|e| e.to_string())
            }
            ComputeEngine::ModernBertCpu(weights) => weights
                .forward_batch_cpu_with_norm(slices, normalize)
                .map_err(|e| e.to_string()),
        }
    }
}

enum CausalEngine {
    Gpu(Box<(Arc<GpuContext>, GpuCausalDecoder)>),
    Cpu(Box<ModernBertWeights>),
}

pub struct BertEmbedder {
    tokenizer: Arc<dyn Tokenizer>,
    max_seq_len: usize,
    dim: usize,
    arch: &'static str,
    precision: &'static str,
    model_name: String,
    adapter_name: String,
    backend_kind: &'static str,
    engine: Arc<ComputeEngine>,
    decoder: Option<Arc<CausalEngine>>,
    rerank_head: Option<RerankHead>,
    stats: Arc<AtomicEmbedStats>,
    batcher: Option<TokenBatcher>,
}

impl BertEmbedder {
    pub fn from_weights(
        weights: BertWeights,
        tokenizer: Arc<dyn Tokenizer>,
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
        tokenizer: Arc<dyn Tokenizer>,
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
        tokenizer: Arc<dyn Tokenizer>,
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

    pub fn from_modernbert_weights(
        weights: ModernBertWeights,
        tokenizer: Arc<dyn Tokenizer>,
        max_seq_len: usize,
        model_name: impl Into<String>,
        precision: WeightPrecision,
        force_cpu: bool,
    ) -> Result<Self, RouterError> {
        Self::from_model_weights(
            ModelWeights::ModernBert(Box::new(weights)),
            tokenizer,
            max_seq_len,
            model_name,
            precision,
            force_cpu,
        )
    }

    pub fn from_model_weights(
        weights: ModelWeights,
        tokenizer: Arc<dyn Tokenizer>,
        max_seq_len: usize,
        model_name: impl Into<String>,
        precision: WeightPrecision,
        force_cpu: bool,
    ) -> Result<Self, RouterError> {
        let model_name = model_name.into();
        let stats = Arc::new(AtomicEmbedStats::default());

        let resolve_precision = |ctx: &GpuContext| match precision {
            WeightPrecision::F32 => "f32",
            WeightPrecision::F16Packed => "f16_packed",
            WeightPrecision::F16Auto if ctx.supports_shader_f16 => "f16_hw",
            WeightPrecision::F16Auto => "f16_packed",
            WeightPrecision::I8Packed => "i8_packed",
            WeightPrecision::I4Packed => "i4_packed",
        };

        match weights {
            ModelWeights::Bert(bert) => {
                let dim = bert.config.hidden_size;
                let arch = if bert.config.position_offset > 0 {
                    "roberta"
                } else {
                    "bert"
                };
                if !force_cpu
                    && let Ok(ctx) = GpuContext::new()
                    && let Ok(model) =
                        GpuBertModel::from_weights_with_precision(&ctx, &bert, precision)
                {
                    let adapter_name =
                        format!("{} ({:?})", ctx.adapter_info.name, ctx.adapter_info.backend);
                    let precision_str = resolve_precision(&ctx);
                    return Ok(Self {
                        tokenizer,
                        max_seq_len,
                        dim,
                        arch,
                        precision: precision_str,
                        model_name,
                        adapter_name,
                        backend_kind: "gpu",
                        engine: Arc::new(ComputeEngine::BertGpu(Box::new((Arc::new(ctx), model)))),
                        decoder: None,
                        rerank_head: None,
                        stats,
                        batcher: None,
                    });
                }
                Ok(Self {
                    tokenizer,
                    max_seq_len,
                    dim,
                    arch,
                    precision: "f32",
                    model_name,
                    adapter_name: "cpu-golden".to_string(),
                    backend_kind: "cpu",
                    engine: Arc::new(ComputeEngine::BertCpu(bert)),
                    decoder: None,
                    rerank_head: None,
                    stats,
                    batcher: None,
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
                    let precision_str = resolve_precision(&ctx);
                    return Ok(Self {
                        tokenizer,
                        max_seq_len,
                        dim,
                        arch: "nomic_bert",
                        precision: precision_str,
                        model_name,
                        adapter_name,
                        backend_kind: "gpu",
                        engine: Arc::new(ComputeEngine::NomicGpu(Box::new((Arc::new(ctx), model)))),
                        decoder: None,
                        rerank_head: None,
                        stats,
                        batcher: None,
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
                    backend_kind: "cpu",
                    engine: Arc::new(ComputeEngine::NomicCpu(nomic)),
                    decoder: None,
                    rerank_head: None,
                    stats,
                    batcher: None,
                })
            }
            ModelWeights::ModernBert(mb) => {
                let dim = mb.config.hidden_size;
                let arch = if mb.config.is_causal {
                    "causal_decoder"
                } else {
                    "modernbert"
                };
                if !force_cpu
                    && let Ok(ctx) = GpuContext::new()
                    && let Ok(model) =
                        GpuModernBertModel::from_weights_with_precision(&ctx, &mb, precision)
                {
                    let ctx_arc = Arc::new(ctx);
                    let decoder = if mb.config.is_causal {
                        GpuCausalDecoder::from_weights_with_precision(&ctx_arc, &mb, precision)
                            .ok()
                            .map(|dec| {
                                Arc::new(CausalEngine::Gpu(Box::new((ctx_arc.clone(), dec))))
                            })
                    } else {
                        None
                    };
                    let adapter_name = format!(
                        "{} ({:?})",
                        ctx_arc.adapter_info.name, ctx_arc.adapter_info.backend
                    );
                    let precision_str = resolve_precision(&ctx_arc);
                    return Ok(Self {
                        tokenizer,
                        max_seq_len,
                        dim,
                        arch,
                        precision: precision_str,
                        model_name,
                        adapter_name,
                        backend_kind: "gpu",
                        engine: Arc::new(ComputeEngine::ModernBertGpu(Box::new((ctx_arc, model)))),
                        decoder,
                        rerank_head: None,
                        stats,
                        batcher: None,
                    });
                }
                let decoder = if mb.config.is_causal {
                    Some(Arc::new(CausalEngine::Cpu(mb.clone())))
                } else {
                    None
                };
                Ok(Self {
                    tokenizer,
                    max_seq_len,
                    dim,
                    arch,
                    precision: "f32",
                    model_name,
                    adapter_name: "cpu-golden".to_string(),
                    backend_kind: "cpu",
                    engine: Arc::new(ComputeEngine::ModernBertCpu(mb)),
                    decoder,
                    rerank_head: None,
                    stats,
                    batcher: None,
                })
            }
        }
    }

    pub fn with_micro_batching(self, max_batch_items: usize, window_ms: u64) -> Self {
        self.with_continuous_batching(max_batch_items, 4096, window_ms)
    }

    pub fn with_continuous_batching(
        mut self,
        max_batch_items: usize,
        max_batch_tokens: usize,
        window_ms: u64,
    ) -> Self {
        if max_batch_items <= 1 {
            self.batcher = None;
            return self;
        }
        let engine = self.engine.clone();
        let stats = self.stats.clone();
        self.batcher = Some(TokenBatcher::with_tokenizer_and_budget(
            max_batch_items,
            max_batch_tokens.max(self.max_seq_len),
            Duration::from_millis(window_ms),
            stats,
            self.tokenizer.clone(),
            self.max_seq_len,
            move |slices| engine.run_batch(slices),
        ));
        self
    }

    pub fn backend_kind(&self) -> &'static str {
        self.backend_kind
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

    pub fn stats(&self) -> BatcherStats {
        self.stats.snapshot()
    }

    pub fn gpu_context(&self) -> Option<&Arc<GpuContext>> {
        match &*self.engine {
            ComputeEngine::BertGpu(inner) => Some(&inner.0),
            ComputeEngine::NomicGpu(inner) => Some(&inner.0),
            ComputeEngine::ModernBertGpu(inner) => Some(&inner.0),
            ComputeEngine::BertCpu(_)
            | ComputeEngine::NomicCpu(_)
            | ComputeEngine::ModernBertCpu(_) => None,
        }
    }

    pub fn create_cosine_scorer(
        &self,
        utterances: &[f32],
        num_utterances: usize,
    ) -> Option<Arc<dyn MatrixScorer>> {
        let ctx = self.gpu_context()?.clone();
        GpuCosineScorer::new(ctx, utterances, num_utterances, self.dim)
            .ok()
            .map(|s| Arc::new(GpuMatrixScorer(s)) as Arc<dyn MatrixScorer>)
    }

    pub fn with_rerank_head(mut self, head: RerankHead) -> Self {
        self.rerank_head = Some(head);
        self
    }

    pub fn has_rerank_head(&self) -> bool {
        self.rerank_head.is_some()
    }

    pub fn count_tokens(&self, text: &str) -> usize {
        self.tokenizer
            .encode(text, self.max_seq_len)
            .input_ids
            .len()
    }

    pub fn count_pair_tokens(&self, query: &str, document: &str) -> usize {
        self.tokenizer
            .encode_pair(query, document, self.max_seq_len)
            .input_ids
            .len()
    }

    fn embed_tokenized(&self, tokenized: Vec<TokenBatch>) -> Result<Vec<Vec<f32>>, RouterError> {
        if tokenized.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(batcher) = &self.batcher {
            return batcher.submit(tokenized).map_err(RouterError::EmbedFailed);
        }

        let slices: Vec<(&[u32], &[u32])> = tokenized
            .iter()
            .map(|b| (b.input_ids.as_slice(), b.attention_mask.as_slice()))
            .collect();
        let start = Instant::now();
        let out = self
            .engine
            .run_batch(&slices)
            .map_err(RouterError::EmbedFailed)?;
        self.stats.record(out.len(), start.elapsed());
        Ok(out)
    }

    pub fn embed_tokenized_unnormalized(
        &self,
        tokenized: Vec<TokenBatch>,
    ) -> Result<Vec<Vec<f32>>, RouterError> {
        if tokenized.is_empty() {
            return Ok(Vec::new());
        }
        let slices: Vec<(&[u32], &[u32])> = tokenized
            .iter()
            .map(|b| (b.input_ids.as_slice(), b.attention_mask.as_slice()))
            .collect();
        let start = Instant::now();
        let out = self
            .engine
            .run_batch_with_norm(&slices, false)
            .map_err(RouterError::EmbedFailed)?;
        self.stats.record(out.len(), start.elapsed());
        Ok(out)
    }

    pub fn rerank(
        &self,
        query: &str,
        documents: &[String],
        top_n: Option<usize>,
    ) -> Result<Vec<(usize, f32)>, RouterError> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let mut ranked: Vec<(usize, f32)> = if let Some(head) = &self.rerank_head {
            let pairs: Vec<TokenBatch> = documents
                .iter()
                .map(|doc| self.tokenizer.encode_pair(query, doc, self.max_seq_len))
                .collect();
            let raw_pooled = self.embed_tokenized_unnormalized(pairs)?;
            raw_pooled
                .iter()
                .enumerate()
                .map(|(idx, pooled)| {
                    head.score_embedding(pooled)
                        .map(|s| (idx, s))
                        .map_err(|e| RouterError::EmbedFailed(e.to_string()))
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let mut texts = Vec::with_capacity(documents.len() + 1);
            texts.push(query);
            for doc in documents {
                texts.push(doc.as_str());
            }
            let embeddings = self.embed_batch(&texts)?;
            let q_vec = &embeddings[0];
            embeddings[1..]
                .iter()
                .enumerate()
                .map(|(idx, doc_vec)| {
                    let dot: f32 = q_vec.iter().zip(doc_vec.iter()).map(|(a, b)| a * b).sum();
                    (idx, ((dot + 1.0) * 0.5).clamp(0.0, 1.0))
                })
                .collect()
        };

        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        if let Some(limit) = top_n {
            ranked.truncate(limit);
        }
        Ok(ranked)
    }

    pub fn supports_chat(&self) -> bool {
        self.decoder.is_some()
    }

    pub fn generate_chat_streaming<F>(
        &self,
        prompt: &str,
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
        mut on_delta: F,
    ) -> Result<(String, usize, usize), RouterError>
    where
        F: FnMut(&str) -> bool,
    {
        let Some(decoder) = &self.decoder else {
            return Err(RouterError::EmbedFailed(
                "loaded model is not a causal decoder".to_string(),
            ));
        };
        let batch = self.tokenizer.encode(prompt, self.max_seq_len);
        let prompt_ids: Vec<u32> = batch
            .input_ids
            .into_iter()
            .zip(batch.attention_mask)
            .filter(|(_, m)| *m != 0)
            .map(|(id, _)| id)
            .collect();
        let prompt_tokens = prompt_ids.len();
        let mut gen_ids = Vec::new();
        let mut prev_text = String::new();
        let mut emit_token = |id: u32| -> bool {
            gen_ids.push(id);
            let next_text = self.tokenizer.decode(&gen_ids);
            let cont = if next_text.len() >= prev_text.len() && next_text.starts_with(&prev_text) {
                let delta = &next_text[prev_text.len()..];
                if delta.is_empty() {
                    true
                } else {
                    on_delta(delta)
                }
            } else {
                on_delta(&next_text)
            };
            prev_text = next_text;
            cont
        };
        match &**decoder {
            CausalEngine::Gpu(inner) => {
                let (ctx, dec) = &**inner;
                dec.generate_streaming(ctx, &prompt_ids, sampling, eos_token_id, emit_token)
                    .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
            }
            CausalEngine::Cpu(weights) => {
                let generated = weights
                    .generate_cpu(&prompt_ids, sampling, eos_token_id)
                    .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
                for id in generated {
                    if !emit_token(id) {
                        break;
                    }
                }
            }
        }
        let completion_tokens = gen_ids.len();
        let full_text = self.tokenizer.decode(&gen_ids);
        Ok((full_text, prompt_tokens, completion_tokens))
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
        if let Some(batcher) = &self.batcher
            && batcher.has_pipelined_tokenizer()
        {
            let owned: Vec<String> = texts.iter().map(|s| (*s).to_string()).collect();
            return batcher
                .submit_texts(owned)
                .map_err(RouterError::EmbedFailed);
        }
        let tokenized: Vec<_> = texts
            .iter()
            .map(|text| self.tokenizer.encode(text, self.max_seq_len))
            .collect();
        self.embed_tokenized(tokenized)
    }
}

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use embedroute_core::{
    BertWeights, JsonMaskState, ModelWeights, ModernBertWeights, NomicWeights, RerankHead,
    SamplingParams, TokenBatch, Tokenizer, VitWeights, l2_normalize_cpu, maxsim_cpu,
    sample_next_token_with_history,
};
use embedroute_gpu::{
    BatchSlotFailure, DEFAULT_PREFILL_CHUNK_TOKENS, DecodeActiveSlot, GpuBertModel,
    GpuCausalDecoder, GpuContext, GpuCosineScorer, GpuMemoryBreakdown, GpuModernBertModel,
    GpuNomicModel, GpuVitModel, KvPoolStats, PipelineCausalDecoder, PrefillChunkState, RowOutput,
    RowSampleMode, SpeculativeDecoder, WeightPrecision, maxsim_gpu,
};
use embedroute_router::eval::{RetrievalRerankStrategy, RetrievalReranker};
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

type HiddenBatchOutput = (Vec<Vec<f32>>, Option<Arc<GpuContext>>);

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

    fn run_hidden_batch_with_ctx(
        &self,
        slices: &[(&[u32], &[u32])],
    ) -> Result<HiddenBatchOutput, String> {
        match self {
            ComputeEngine::BertGpu(inner) => {
                let (ctx, model) = &**inner;
                let seqs = model
                    .forward_hidden_batch(ctx, slices)
                    .map_err(|e| e.to_string())?;
                Ok((seqs, Some(ctx.clone())))
            }
            ComputeEngine::BertCpu(weights) => {
                let seqs = slices
                    .iter()
                    .map(|(ids, mask)| {
                        weights
                            .forward_hidden_cpu(ids, mask)
                            .map(|t| t.as_slice().to_vec())
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?;
                Ok((seqs, None))
            }
            ComputeEngine::NomicGpu(inner) => {
                let (ctx, model) = &**inner;
                let seqs = model
                    .forward_hidden_batch(ctx, slices)
                    .map_err(|e| e.to_string())?;
                Ok((seqs, Some(ctx.clone())))
            }
            ComputeEngine::NomicCpu(weights) => {
                let seqs = slices
                    .iter()
                    .map(|(ids, mask)| {
                        weights
                            .forward_hidden_cpu(ids, mask)
                            .map(|t| t.as_slice().to_vec())
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?;
                Ok((seqs, None))
            }
            ComputeEngine::ModernBertGpu(inner) => {
                let (ctx, model) = &**inner;
                let seqs = model
                    .forward_hidden_batch(ctx, slices)
                    .map_err(|e| e.to_string())?;
                Ok((seqs, Some(ctx.clone())))
            }
            ComputeEngine::ModernBertCpu(weights) => {
                let seqs = slices
                    .iter()
                    .map(|(ids, mask)| {
                        weights
                            .forward_hidden_cpu(ids, mask)
                            .map(|t| t.as_slice().to_vec())
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?;
                Ok((seqs, None))
            }
        }
    }
}

const MAX_SLOT_PREEMPTIONS: u8 = 2;

fn build_seen_bitset(seen_tokens: &[u32], vocab_size: usize) -> Vec<u32> {
    let mut bits = vec![0_u32; vocab_size.div_ceil(32)];
    for &tok in seen_tokens {
        let idx = tok as usize;
        if let Some(word) = bits.get_mut(idx / 32) {
            *word |= 1_u32 << (idx % 32);
        }
    }
    bits
}

fn sample_mode_for(
    sampling: SamplingParams,
    json_mask: Option<&JsonMaskState>,
    vocab_pieces: Option<&[String]>,
    eos_token_id: Option<u32>,
    seen_tokens: &[u32],
    vocab_size: usize,
    step: usize,
) -> RowSampleMode {
    let has_top_filter = sampling.top_k > 0 || (sampling.top_p > 0.0 && sampling.top_p < 1.0);
    if has_top_filter {
        return RowSampleMode::HostLogits;
    }
    let has_rep = sampling.repetition_penalty > 1.0 && !seen_tokens.is_empty();
    if json_mask.is_some() || has_rep {
        let allow_bits = match (json_mask, vocab_pieces) {
            (Some(mask), Some(pieces)) => Some(mask.allow_bitset(pieces, eos_token_id)),
            (Some(_), None) => return RowSampleMode::HostLogits,
            (None, _) => None,
        };
        let seen_bits = has_rep.then(|| build_seen_bitset(seen_tokens, vocab_size));
        let inv_temp = (sampling.temperature > 0.0).then(|| 1.0 / sampling.temperature.max(1e-5));
        return RowSampleMode::Masked {
            allow_bits,
            seen_bits,
            inv_temp,
            rep_penalty: sampling.repetition_penalty,
            seed: sampling.seed as u32,
            step: step as u32,
        };
    }
    if sampling.is_greedy_fast_path() {
        return RowSampleMode::Argmax;
    }
    RowSampleMode::GumbelTemp {
        inv_temp: 1.0 / sampling.temperature.max(1e-5),
        seed: sampling.seed as u32,
        step: step as u32,
    }
}

struct ScheduledChatJob {
    prompt_ids: Vec<u32>,
    sampling: SamplingParams,
    eos_token_id: Option<u32>,
    vocab_pieces: Option<Arc<Vec<String>>>,
    json_mask: Option<JsonMaskState>,
    token_tx: mpsc::Sender<Result<Option<u32>, String>>,
    prior_emitted: usize,
    preemptions: u8,
}

struct RunningChatSlot {
    slot: DecodeActiveSlot,
    sampling: SamplingParams,
    eos_token_id: Option<u32>,
    vocab_pieces: Option<Arc<Vec<String>>>,
    json_mask: Option<JsonMaskState>,
    token_tx: mpsc::Sender<Result<Option<u32>, String>>,
    seen_tokens: Vec<u32>,
    emitted: usize,
    preemptions: u8,
}

struct PendingPrefill {
    state: PrefillChunkState,
    job: ScheduledChatJob,
    sample_mode: RowSampleMode,
}

impl RunningChatSlot {
    fn select_from_output(&mut self, out: &RowOutput) -> u32 {
        match out {
            RowOutput::Argmax(id) => {
                if let (Some(mask), Some(pieces)) =
                    (self.json_mask.as_mut(), self.vocab_pieces.as_deref())
                    && Some(*id) != self.eos_token_id
                    && let Some(piece) = pieces.get(*id as usize)
                {
                    mask.feed_str(piece);
                }
                *id
            }
            RowOutput::Logits(logits) => {
                if let (Some(mask), Some(pieces)) =
                    (self.json_mask.as_mut(), self.vocab_pieces.as_deref())
                {
                    let tok = mask.select_next_token(
                        logits,
                        pieces,
                        self.eos_token_id,
                        self.sampling,
                        self.emitted,
                    );
                    if Some(tok) != self.eos_token_id
                        && let Some(piece) = pieces.get(tok as usize)
                    {
                        mask.feed_str(piece);
                    }
                    tok
                } else {
                    sample_next_token_with_history(
                        logits,
                        self.sampling,
                        &self.seen_tokens,
                        self.emitted,
                    )
                }
            }
        }
    }
}

struct CausalScheduler {
    ctx: Arc<GpuContext>,
    decoder: Arc<GpuCausalDecoder>,
    tx: mpsc::SyncSender<ScheduledChatJob>,
    healthy: Arc<AtomicBool>,
    queue_depth: Arc<AtomicUsize>,
    rejected_total: Arc<AtomicU64>,
    preemptions_total: Arc<AtomicU64>,
}

fn resolve_scheduler_queue_cap() -> usize {
    std::env::var("EMBEDROUTE_SCHEDULER_QUEUE_CAP")
        .ok()
        .or_else(|| std::env::var("EMBEDROUTE_BATCHER_QUEUE_CAP").ok())
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(crate::batcher::DEFAULT_BATCHER_QUEUE_CAP)
}

impl CausalScheduler {
    fn new(ctx: Arc<GpuContext>, decoder: GpuCausalDecoder) -> Self {
        Self::from_shared(ctx, Arc::new(decoder))
    }

    fn from_shared(ctx: Arc<GpuContext>, decoder: Arc<GpuCausalDecoder>) -> Self {
        let queue_cap = resolve_scheduler_queue_cap();
        let (tx, rx) = mpsc::sync_channel::<ScheduledChatJob>(queue_cap);
        let worker_ctx = ctx.clone();
        let worker_dec = decoder.clone();
        let healthy = Arc::new(AtomicBool::new(true));
        let worker_healthy = healthy.clone();
        let queue_depth = Arc::new(AtomicUsize::new(0));
        let worker_depth = queue_depth.clone();
        let rejected_total = Arc::new(AtomicU64::new(0));
        let preemptions_total = Arc::new(AtomicU64::new(0));
        let worker_preemptions = preemptions_total.clone();
        let max_ctx = decoder.max_context_len().unwrap_or(1);
        let max_batch = decoder.max_decode_batch().unwrap_or(1);
        let vocab_size = decoder.config().vocab_size;
        let prefill_chunk_tokens = std::env::var("EMBEDROUTE_PREFILL_CHUNK_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_PREFILL_CHUNK_TOKENS)
            .clamp(1, max_ctx);

        let _ = std::thread::Builder::new()
            .name("embedroute-causal-scheduler".to_string())
            .spawn(move || {
                let mut waiting: VecDeque<ScheduledChatJob> = VecDeque::new();
                let mut prefill_queue: VecDeque<PendingPrefill> = VecDeque::new();
                let mut running: Vec<RunningChatSlot> = Vec::new();
                let mut channel_open = true;

                let run_res = catch_unwind(AssertUnwindSafe(|| {
                    while channel_open
                        || !waiting.is_empty()
                        || !prefill_queue.is_empty()
                        || !running.is_empty()
                    {
                        if waiting.is_empty() && prefill_queue.is_empty() && running.is_empty() {
                            match rx.recv() {
                                Ok(job) => {
                                    worker_depth.fetch_sub(1, Ordering::Relaxed);
                                    waiting.push_back(job);
                                }
                                Err(_) => break,
                            }
                        }
                        if channel_open {
                            loop {
                                match rx.try_recv() {
                                    Ok(job) => {
                                        worker_depth.fetch_sub(1, Ordering::Relaxed);
                                        waiting.push_back(job);
                                    }
                                    Err(mpsc::TryRecvError::Empty) => break,
                                    Err(mpsc::TryRecvError::Disconnected) => {
                                        channel_open = false;
                                        break;
                                    }
                                }
                            }
                        }

                        while running.len() + prefill_queue.len() < max_batch {
                            let Some(job) = waiting.pop_front() else {
                                break;
                            };
                            let sample_mode = sample_mode_for(
                                job.sampling,
                                job.json_mask.as_ref(),
                                job.vocab_pieces.as_deref().map(Vec::as_slice),
                                job.eos_token_id,
                                &job.prompt_ids,
                                vocab_size,
                                job.prior_emitted,
                            );
                            match worker_dec.begin_prefill_chunk_for_scheduler(&job.prompt_ids) {
                                Ok(state) => {
                                    prefill_queue.push_back(PendingPrefill {
                                        state,
                                        job,
                                        sample_mode,
                                    });
                                }
                                Err(err) => {
                                    let _ = job.token_tx.send(Err(err.to_string()));
                                }
                            }
                        }

                        if let Some(mut pending) = prefill_queue.pop_front() {
                            match worker_dec.step_prefill_chunk_for_scheduler(
                                &worker_ctx,
                                &mut pending.state,
                                prefill_chunk_tokens,
                                pending.sample_mode.clone(),
                            ) {
                                Ok(None) => {
                                    prefill_queue.push_back(pending);
                                }
                                Ok(Some(row_out)) => {
                                    let initial_seen = pending.job.prompt_ids;
                                    let mut r = RunningChatSlot {
                                        slot: pending.state.slot,
                                        sampling: pending.job.sampling,
                                        eos_token_id: pending.job.eos_token_id,
                                        vocab_pieces: pending.job.vocab_pieces,
                                        json_mask: pending.job.json_mask,
                                        token_tx: pending.job.token_tx,
                                        seen_tokens: initial_seen,
                                        emitted: pending.job.prior_emitted,
                                        preemptions: pending.job.preemptions,
                                    };
                                    let tok = r.select_from_output(&row_out);
                                    let hit_eos = Some(tok) == r.eos_token_id;
                                    let at_cap = r.slot.cur_len >= max_ctx;
                                    if hit_eos || at_cap || r.sampling.max_tokens == 0 {
                                        let _ = r.token_tx.send(Ok(None));
                                        let _ = worker_dec.finish_slot_for_scheduler(r.slot, true);
                                    } else {
                                        r.seen_tokens.push(tok);
                                        r.emitted += 1;
                                        let client_open = r.token_tx.send(Ok(Some(tok))).is_ok();
                                        if !client_open
                                            || r.emitted >= r.sampling.max_tokens
                                            || r.slot.cur_len + 1 >= max_ctx
                                        {
                                            let _ = r.token_tx.send(Ok(None));
                                            let _ =
                                                worker_dec.finish_slot_for_scheduler(r.slot, true);
                                        } else {
                                            r.slot.next_token_pending = Some(tok);
                                            running.push(r);
                                        }
                                    }
                                }
                                Err(err) => {
                                    let _ = pending.job.token_tx.send(Err(err.to_string()));
                                    let _ = worker_dec
                                        .finish_slot_for_scheduler(pending.state.slot, false);
                                }
                            }
                        }

                        if running.is_empty() {
                            continue;
                        }

                        let sample_modes: Vec<RowSampleMode> = running
                            .iter()
                            .map(|r| {
                                sample_mode_for(
                                    r.sampling,
                                    r.json_mask.as_ref(),
                                    r.vocab_pieces.as_deref().map(Vec::as_slice),
                                    r.eos_token_id,
                                    &r.seen_tokens,
                                    vocab_size,
                                    r.emitted,
                                )
                            })
                            .collect();
                        let mut slots: Vec<DecodeActiveSlot> =
                            running.iter().map(|r| r.slot.clone()).collect();
                        match worker_dec.step_batch_isolated_for_scheduler(
                            &worker_ctx,
                            &mut slots,
                            &sample_modes,
                        ) {
                            Ok(outcome) => {
                                let mut active: Vec<Option<RunningChatSlot>> =
                                    running.drain(..).map(Some).collect();
                                for (failed_idx, failure) in outcome.failed {
                                    let Some(bad) = active[failed_idx].take() else {
                                        continue;
                                    };
                                    match failure {
                                        BatchSlotFailure::OutOfPages(_)
                                            if bad.preemptions < MAX_SLOT_PREEMPTIONS =>
                                        {
                                            worker_preemptions.fetch_add(1, Ordering::Relaxed);
                                            waiting.push_back(ScheduledChatJob {
                                                prompt_ids: bad.seen_tokens,
                                                sampling: bad.sampling,
                                                eos_token_id: bad.eos_token_id,
                                                vocab_pieces: bad.vocab_pieces,
                                                json_mask: bad.json_mask,
                                                token_tx: bad.token_tx,
                                                prior_emitted: bad.emitted,
                                                preemptions: bad.preemptions + 1,
                                            });
                                        }
                                        BatchSlotFailure::OutOfPages(msg)
                                        | BatchSlotFailure::Fatal(msg) => {
                                            let _ = bad.token_tx.send(Err(msg));
                                        }
                                    }
                                }
                                let mut next_running = Vec::with_capacity(outcome.outputs.len());
                                for (idx, row_out) in outcome.outputs {
                                    let Some(mut r) = active[idx].take() else {
                                        continue;
                                    };
                                    r.slot = slots[idx].clone();
                                    let tok = r.select_from_output(&row_out);
                                    let hit_eos =
                                        Some(tok) == r.eos_token_id || r.slot.cur_len >= max_ctx;
                                    if hit_eos {
                                        let _ = r.token_tx.send(Ok(None));
                                        let _ = worker_dec.finish_slot_for_scheduler(r.slot, true);
                                        continue;
                                    }
                                    r.seen_tokens.push(tok);
                                    r.emitted += 1;
                                    let client_open = r.token_tx.send(Ok(Some(tok))).is_ok();
                                    if !client_open
                                        || r.emitted >= r.sampling.max_tokens
                                        || r.slot.cur_len + 1 >= max_ctx
                                    {
                                        let _ = r.token_tx.send(Ok(None));
                                        let _ = worker_dec.finish_slot_for_scheduler(r.slot, true);
                                        continue;
                                    }
                                    r.slot.next_token_pending = Some(tok);
                                    next_running.push(r);
                                }
                                running = next_running;
                            }
                            Err(err) => {
                                let msg = err.to_string();
                                for (r, slot) in running.drain(..).zip(slots) {
                                    let _ = r.token_tx.send(Err(msg.clone()));
                                    let _ = worker_dec.finish_slot_for_scheduler(slot, false);
                                }
                            }
                        }
                    }
                    for pending in prefill_queue.drain(..) {
                        let _ = worker_dec.finish_slot_for_scheduler(pending.state.slot, false);
                    }
                    for r in running.drain(..) {
                        let _ = worker_dec.finish_slot_for_scheduler(r.slot, false);
                    }
                }));
                if let Err(payload) = run_res {
                    let msg = if let Some(s) = payload.downcast_ref::<&'static str>() {
                        (*s).to_string()
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown panic payload".to_string()
                    };
                    tracing::error!(error = %msg, "causal scheduler worker panicked");
                    worker_healthy.store(false, Ordering::Release);
                    let err_msg = format!("causal scheduler panicked: {msg}");
                    for job in waiting.drain(..) {
                        let _ = job.token_tx.send(Err(err_msg.clone()));
                    }
                    for pending in prefill_queue.drain(..) {
                        let _ = pending.job.token_tx.send(Err(err_msg.clone()));
                        let _ = worker_dec.finish_slot_for_scheduler(pending.state.slot, false);
                    }
                    for r in running.drain(..) {
                        let _ = r.token_tx.send(Err(err_msg.clone()));
                        let _ = worker_dec.finish_slot_for_scheduler(r.slot, false);
                    }
                    while let Ok(job) = rx.try_recv() {
                        worker_depth.fetch_sub(1, Ordering::Relaxed);
                        let _ = job.token_tx.send(Err(err_msg.clone()));
                    }
                }
            });

        Self {
            ctx,
            decoder,
            tx,
            healthy,
            queue_depth,
            rejected_total,
            preemptions_total,
        }
    }

    fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire) && self.ctx.is_healthy()
    }
}

enum CausalEngine {
    Gpu(Box<CausalScheduler>),
    Cpu(Box<ModernBertWeights>),
    Pipeline(Box<PipelineCausalDecoder>),
    Speculative(Box<(SpeculativeDecoder, CausalScheduler)>),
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
    vocab_pieces_cache: OnceLock<Arc<Vec<String>>>,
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
        Self::from_model_weights_with_adapter(
            weights,
            tokenizer,
            max_seq_len,
            model_name,
            precision,
            force_cpu,
            None,
        )
    }

    pub fn from_model_weights_with_adapter(
        weights: ModelWeights,
        tokenizer: Arc<dyn Tokenizer>,
        max_seq_len: usize,
        model_name: impl Into<String>,
        precision: WeightPrecision,
        force_cpu: bool,
        adapter_selector: Option<&str>,
    ) -> Result<Self, RouterError> {
        let model_name = model_name.into();
        let stats = Arc::new(AtomicEmbedStats::default());
        let env_selector = std::env::var("EMBEDROUTE_ADAPTER").ok();
        let effective_selector = adapter_selector
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(env_selector.as_deref());

        let resolve_precision = |ctx: &GpuContext| match precision {
            WeightPrecision::F32 => "f32",
            WeightPrecision::F16Packed => "f16_packed",
            WeightPrecision::F16Auto if ctx.supports_shader_f16 => "f16_hw",
            WeightPrecision::F16Auto => "f16_packed",
            WeightPrecision::I8Packed => "i8_packed",
            WeightPrecision::I4Packed => "i4_packed",
            WeightPrecision::Q4K => "q4_k",
        };

        match weights {
            ModelWeights::Bert(bert) => {
                let dim = bert.config.hidden_size;
                let arch = if bert.config.position_offset > 0 {
                    "roberta"
                } else {
                    "bert"
                };
                if !force_cpu {
                    match GpuContext::from_adapter_selector(effective_selector) {
                        Ok(ctx) => {
                            let adapter_name = format!(
                                "{} ({:?})",
                                ctx.adapter_info.name, ctx.adapter_info.backend
                            );
                            match GpuBertModel::from_weights_with_precision(&ctx, &bert, precision)
                            {
                                Ok(model) => {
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
                                        engine: Arc::new(ComputeEngine::BertGpu(Box::new((
                                            Arc::new(ctx),
                                            model,
                                        )))),
                                        decoder: None,
                                        vocab_pieces_cache: OnceLock::new(),
                                        rerank_head: None,
                                        stats,
                                        batcher: None,
                                    });
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        model = %model_name,
                                        arch = arch,
                                        adapter = %adapter_name,
                                        requested_precision = ?precision,
                                        error = %err,
                                        "GPU model init failed; falling back to CPU f32"
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                model = %model_name,
                                arch = arch,
                                selector = ?effective_selector,
                                requested_precision = ?precision,
                                error = %err,
                                "GPU context init failed; falling back to CPU f32"
                            );
                        }
                    }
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
                    vocab_pieces_cache: OnceLock::new(),
                    rerank_head: None,
                    stats,
                    batcher: None,
                })
            }
            ModelWeights::Nomic(nomic) => {
                let dim = nomic.config.hidden_size;
                if !force_cpu {
                    match GpuContext::from_adapter_selector(effective_selector) {
                        Ok(ctx) => {
                            let adapter_name = format!(
                                "{} ({:?})",
                                ctx.adapter_info.name, ctx.adapter_info.backend
                            );
                            match GpuNomicModel::from_weights_with_precision(
                                &ctx, &nomic, precision,
                            ) {
                                Ok(model) => {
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
                                        engine: Arc::new(ComputeEngine::NomicGpu(Box::new((
                                            Arc::new(ctx),
                                            model,
                                        )))),
                                        decoder: None,
                                        vocab_pieces_cache: OnceLock::new(),
                                        rerank_head: None,
                                        stats,
                                        batcher: None,
                                    });
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        model = %model_name,
                                        arch = "nomic_bert",
                                        adapter = %adapter_name,
                                        requested_precision = ?precision,
                                        error = %err,
                                        "GPU model init failed; falling back to CPU f32"
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                model = %model_name,
                                arch = "nomic_bert",
                                selector = ?effective_selector,
                                requested_precision = ?precision,
                                error = %err,
                                "GPU context init failed; falling back to CPU f32"
                            );
                        }
                    }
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
                    vocab_pieces_cache: OnceLock::new(),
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
                if !force_cpu {
                    match GpuContext::from_adapter_selector(effective_selector) {
                        Ok(ctx) => {
                            let adapter_name = format!(
                                "{} ({:?})",
                                ctx.adapter_info.name, ctx.adapter_info.backend
                            );
                            if mb.config.is_causal {
                                // Allocate only GpuCausalDecoder (avoid duplicating all
                                // transformer weights + vocab embeddings in GpuModernBertModel,
                                // which doubles VRAM usage and OOMs 2 GB GPUs on Qwen2.5-0.5B).
                                let ctx_arc = Arc::new(ctx);
                                let ctx_cap = std::env::var("EMBEDROUTE_MAX_CONTEXT")
                                    .ok()
                                    .and_then(|v| v.parse::<usize>().ok())
                                    .filter(|&v| v > 0)
                                    .unwrap_or_else(|| {
                                        max_seq_len.clamp(
                                            64,
                                            embedroute_gpu::decoder::DEFAULT_DECODER_MAX_CONTEXT,
                                        )
                                    });
                                let dec_res =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        GpuCausalDecoder::from_weights_with_context(
                                            &ctx_arc, &mb, precision, ctx_cap,
                                        )
                                    }));
                                match dec_res {
                                    Ok(Ok(dec)) => {
                                        let precision_str = resolve_precision(&ctx_arc);
                                        let decoder = Some(Arc::new(CausalEngine::Gpu(Box::new(
                                            CausalScheduler::new(ctx_arc, dec),
                                        ))));
                                        return Ok(Self {
                                            tokenizer,
                                            max_seq_len,
                                            dim,
                                            arch,
                                            precision: precision_str,
                                            model_name,
                                            adapter_name,
                                            backend_kind: "gpu",
                                            engine: Arc::new(ComputeEngine::ModernBertCpu(mb)),
                                            decoder,
                                            vocab_pieces_cache: OnceLock::new(),
                                            rerank_head: None,
                                            stats,
                                            batcher: None,
                                        });
                                    }
                                    Ok(Err(err)) => {
                                        tracing::warn!(
                                            model = %model_name,
                                            arch = arch,
                                            adapter = %adapter_name,
                                            requested_precision = ?precision,
                                            error = %err,
                                            "GPU causal decoder init failed; falling back to CPU f32"
                                        );
                                    }
                                    Err(payload) => {
                                        let msg = payload
                                            .downcast_ref::<&str>()
                                            .copied()
                                            .or_else(|| {
                                                payload.downcast_ref::<String>().map(String::as_str)
                                            })
                                            .unwrap_or("wgpu buffer allocation panicked (likely out of VRAM)");
                                        tracing::warn!(
                                            model = %model_name,
                                            arch = arch,
                                            adapter = %adapter_name,
                                            requested_precision = ?precision,
                                            error = %msg,
                                            "GPU causal decoder allocation panicked (try i8, q4_k, or i4); falling back to CPU f32"
                                        );
                                    }
                                }
                            } else {
                                let model_res =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        GpuModernBertModel::from_weights_with_precision(
                                            &ctx, &mb, precision,
                                        )
                                    }));
                                match model_res {
                                    Ok(Ok(model)) => {
                                        let ctx_arc = Arc::new(ctx);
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
                                            engine: Arc::new(ComputeEngine::ModernBertGpu(
                                                Box::new((ctx_arc, model)),
                                            )),
                                            decoder: None,
                                            vocab_pieces_cache: OnceLock::new(),
                                            rerank_head: None,
                                            stats,
                                            batcher: None,
                                        });
                                    }
                                    Ok(Err(err)) => {
                                        tracing::warn!(
                                            model = %model_name,
                                            arch = arch,
                                            adapter = %adapter_name,
                                            requested_precision = ?precision,
                                            error = %err,
                                            "GPU model init failed; falling back to CPU f32"
                                        );
                                    }
                                    Err(payload) => {
                                        let msg = payload
                                            .downcast_ref::<&str>()
                                            .copied()
                                            .or_else(|| {
                                                payload.downcast_ref::<String>().map(String::as_str)
                                            })
                                            .unwrap_or("wgpu buffer allocation panicked (likely out of VRAM)");
                                        tracing::warn!(
                                            model = %model_name,
                                            arch = arch,
                                            adapter = %adapter_name,
                                            requested_precision = ?precision,
                                            error = %msg,
                                            "GPU model allocation panicked (try i8, q4_k, or i4); falling back to CPU f32"
                                        );
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                model = %model_name,
                                arch = arch,
                                selector = ?effective_selector,
                                requested_precision = ?precision,
                                error = %err,
                                "GPU context init failed; falling back to CPU f32"
                            );
                        }
                    }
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
                    vocab_pieces_cache: OnceLock::new(),
                    rerank_head: None,
                    stats,
                    batcher: None,
                })
            }
        }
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

    pub fn is_healthy(&self) -> bool {
        let gpu_ok = self.gpu_context().is_none_or(|c| c.is_healthy());
        let batcher_ok = self.batcher.as_ref().is_none_or(TokenBatcher::is_healthy);
        let sched_ok = self.decoder.as_deref().is_none_or(|d| match d {
            CausalEngine::Gpu(s) => s.is_healthy(),
            CausalEngine::Speculative(inner) => inner.1.is_healthy(),
            CausalEngine::Cpu(_) | CausalEngine::Pipeline(_) => true,
        });
        gpu_ok && batcher_ok && sched_ok
    }

    pub fn gpu_errors_total(&self) -> u64 {
        self.gpu_context().map_or(0, |c| c.gpu_errors_total())
    }

    pub fn batcher_queue_depth(&self) -> usize {
        let emb_depth = self.batcher.as_ref().map_or(0, TokenBatcher::queue_depth);
        let sched_depth = self.decoder.as_deref().map_or(0, |d| match d {
            CausalEngine::Gpu(s) => s.queue_depth.load(Ordering::Relaxed),
            CausalEngine::Speculative(inner) => inner.1.queue_depth.load(Ordering::Relaxed),
            CausalEngine::Cpu(_) | CausalEngine::Pipeline(_) => 0,
        });
        emb_depth + sched_depth
    }

    pub fn batcher_rejected_total(&self) -> u64 {
        let emb_rej = self
            .batcher
            .as_ref()
            .map_or(0, TokenBatcher::rejected_total);
        let sched_rej = self.decoder.as_deref().map_or(0, |d| match d {
            CausalEngine::Gpu(s) => s.rejected_total.load(Ordering::Relaxed),
            CausalEngine::Speculative(inner) => inner.1.rejected_total.load(Ordering::Relaxed),
            CausalEngine::Cpu(_) | CausalEngine::Pipeline(_) => 0,
        });
        emb_rej + sched_rej
    }

    pub fn gpu_context(&self) -> Option<&Arc<GpuContext>> {
        match &*self.engine {
            ComputeEngine::BertGpu(inner) => Some(&inner.0),
            ComputeEngine::NomicGpu(inner) => Some(&inner.0),
            ComputeEngine::ModernBertGpu(inner) => Some(&inner.0),
            ComputeEngine::BertCpu(_)
            | ComputeEngine::NomicCpu(_)
            | ComputeEngine::ModernBertCpu(_) => self.decoder.as_deref().and_then(|d| match d {
                CausalEngine::Gpu(s) => Some(&s.ctx),
                CausalEngine::Speculative(inner) => Some(&inner.1.ctx),
                CausalEngine::Cpu(_) | CausalEngine::Pipeline(_) => None,
            }),
        }
    }

    pub fn weight_bytes(&self) -> Option<usize> {
        match &*self.engine {
            ComputeEngine::BertGpu(inner) => Some(inner.1.weight_bytes()),
            ComputeEngine::NomicGpu(inner) => Some(inner.1.weight_bytes()),
            ComputeEngine::ModernBertGpu(inner) => Some(inner.1.weight_bytes()),
            ComputeEngine::BertCpu(weights) => Some(weights.weight_bytes()),
            ComputeEngine::NomicCpu(weights) => Some(weights.weight_bytes()),
            ComputeEngine::ModernBertCpu(weights) => {
                if let Some(d) = self.decoder.as_deref() {
                    match d {
                        CausalEngine::Gpu(s) => return Some(s.decoder.weight_bytes()),
                        CausalEngine::Speculative(inner) => {
                            return Some(inner.1.decoder.weight_bytes());
                        }
                        CausalEngine::Cpu(_) | CausalEngine::Pipeline(_) => {}
                    }
                }
                Some(weights.weight_bytes())
            }
        }
    }

    pub fn memory_breakdown(&self) -> Option<GpuMemoryBreakdown> {
        Some(match &*self.engine {
            ComputeEngine::BertGpu(inner) => inner.1.memory_breakdown(),
            ComputeEngine::NomicGpu(inner) => inner.1.memory_breakdown(),
            ComputeEngine::ModernBertGpu(inner) => inner.1.memory_breakdown(),
            ComputeEngine::BertCpu(weights) => GpuMemoryBreakdown {
                weight_bytes: weights.weight_bytes(),
                scratch_bytes: 0,
                kv_cache_bytes: 0,
            },
            ComputeEngine::NomicCpu(weights) => GpuMemoryBreakdown {
                weight_bytes: weights.weight_bytes(),
                scratch_bytes: 0,
                kv_cache_bytes: 0,
            },
            ComputeEngine::ModernBertCpu(weights) => {
                if let Some(d) = self.decoder.as_deref() {
                    match d {
                        CausalEngine::Gpu(s) => return Some(s.decoder.memory_breakdown()),
                        CausalEngine::Speculative(inner) => {
                            return Some(inner.1.decoder.memory_breakdown());
                        }
                        CausalEngine::Cpu(_) | CausalEngine::Pipeline(_) => {}
                    }
                }
                GpuMemoryBreakdown {
                    weight_bytes: weights.weight_bytes(),
                    scratch_bytes: 0,
                    kv_cache_bytes: 0,
                }
            }
        })
    }

    pub fn next_token_logits(&self, prompt: &str) -> Result<Vec<f32>, RouterError> {
        let Some(dec) = self.decoder.as_deref() else {
            return Err(RouterError::EmbedFailed(
                "model is not a causal decoder".to_string(),
            ));
        };
        let encoded = self.tokenizer.encode(prompt, self.max_seq_len.max(16));
        match dec {
            CausalEngine::Gpu(sched) => sched
                .decoder
                .next_token_logits_gpu(&sched.ctx, &encoded.input_ids)
                .map_err(|e| RouterError::EmbedFailed(e.to_string())),
            CausalEngine::Speculative(inner) => inner
                .1
                .decoder
                .next_token_logits_gpu(&inner.1.ctx, &encoded.input_ids)
                .map_err(|e| RouterError::EmbedFailed(e.to_string())),
            CausalEngine::Cpu(weights) => weights
                .next_token_logits_cpu(&encoded.input_ids)
                .map_err(|e| RouterError::EmbedFailed(e.to_string())),
            CausalEngine::Pipeline(_) => Err(RouterError::EmbedFailed(
                "next_token_logits not supported on sharded pipeline".to_string(),
            )),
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

    pub fn with_draft_weights(
        mut self,
        draft_weights: &ModernBertWeights,
        draft_k: usize,
        draft_precision: WeightPrecision,
    ) -> Result<Self, RouterError> {
        let Some(dec) = &self.decoder else {
            return Err(RouterError::EmbedFailed(
                "with_draft_weights requires a causal decoder".to_string(),
            ));
        };
        if let CausalEngine::Gpu(sched) = &**dec {
            let draft_dec = Arc::new(
                GpuCausalDecoder::from_weights_with_precision(
                    &sched.ctx,
                    draft_weights,
                    draft_precision,
                )
                .map_err(|e| RouterError::EmbedFailed(e.to_string()))?,
            );
            let spec = SpeculativeDecoder::new(
                sched.ctx.clone(),
                draft_dec,
                sched.ctx.clone(),
                sched.decoder.clone(),
                draft_k,
            )
            .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
            let target_sched =
                CausalScheduler::from_shared(sched.ctx.clone(), sched.decoder.clone());
            self.decoder = Some(Arc::new(CausalEngine::Speculative(Box::new((
                spec,
                target_sched,
            )))));
        }
        Ok(self)
    }

    pub fn with_pipeline_adapters(
        mut self,
        weights: &ModernBertWeights,
        precision: WeightPrecision,
        selectors: &[&str],
    ) -> Result<Self, RouterError> {
        if !weights.config.is_causal || selectors.len() < 2 {
            return Ok(self);
        }
        let mut ctxs = Vec::with_capacity(selectors.len());
        for sel in selectors {
            let ctx = GpuContext::from_adapter_selector(Some(sel))
                .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
            ctxs.push(Arc::new(ctx));
        }
        let pipeline = PipelineCausalDecoder::from_weights(&ctxs, weights, precision)
            .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
        self.adapter_name = pipeline
            .shards()
            .iter()
            .map(|s| s.adapter_name())
            .collect::<Vec<_>>()
            .join(" -> ");
        self.decoder = Some(Arc::new(CausalEngine::Pipeline(Box::new(pipeline))));
        Ok(self)
    }

    pub fn rerank(
        &self,
        query: &str,
        documents: &[String],
        top_n: Option<usize>,
    ) -> Result<Vec<(usize, f32)>, RouterError> {
        self.rerank_with_strategy(query, documents, top_n, None)
    }

    pub fn encode_hidden_norm(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, RouterError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let batches: Vec<_> = texts
            .iter()
            .map(|t| self.tokenizer.encode(t, self.max_seq_len))
            .collect();
        let slices: Vec<(&[u32], &[u32])> = batches
            .iter()
            .map(|b| (b.input_ids.as_slice(), b.attention_mask.as_slice()))
            .collect();
        let (raw_seqs, _) = self
            .engine
            .run_hidden_batch_with_ctx(&slices)
            .map_err(RouterError::EmbedFailed)?;
        let dim = self.dim;
        Ok(raw_seqs
            .into_iter()
            .map(|flat| {
                let mut out = Vec::with_capacity(flat.len());
                for chunk in flat.chunks_exact(dim) {
                    out.extend_from_slice(&l2_normalize_cpu(chunk));
                }
                out
            })
            .collect())
    }

    pub fn score_maxsim_preencoded(
        &self,
        q_toks: &[f32],
        doc_vecs: &[&[f32]],
    ) -> Result<Vec<f32>, RouterError> {
        if doc_vecs.is_empty() {
            return Ok(Vec::new());
        }
        let dim = self.dim;
        let q_len = q_toks.len() / dim;
        let doc_lens: Vec<usize> = doc_vecs.iter().map(|v| v.len() / dim).collect();
        let max_doc_len = doc_lens.iter().copied().max().unwrap_or(1).max(1);
        let mut docs_flat = vec![0.0_f32; doc_vecs.len() * max_doc_len * dim];
        for (idx, vec) in doc_vecs.iter().enumerate() {
            let dst = &mut docs_flat[idx * max_doc_len * dim..idx * max_doc_len * dim + vec.len()];
            dst.copy_from_slice(vec);
        }
        let scores = if let Some(ctx) = self.gpu_context() {
            maxsim_gpu(ctx, q_toks, q_len, &docs_flat, &doc_lens, max_doc_len, dim)
                .map_err(|e| RouterError::EmbedFailed(e.to_string()))?
        } else {
            maxsim_cpu(q_toks, q_len, &docs_flat, &doc_lens, max_doc_len, dim)
                .map_err(|e| RouterError::EmbedFailed(e.to_string()))?
        };
        Ok(scores
            .into_iter()
            .map(|s| ((s + 1.0) * 0.5).clamp(0.0, 1.0))
            .collect())
    }

    pub fn rerank_with_strategy(
        &self,
        query: &str,
        documents: &[String],
        top_n: Option<usize>,
        strategy: Option<&str>,
    ) -> Result<Vec<(usize, f32)>, RouterError> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let use_maxsim = strategy.is_some_and(|s| s.eq_ignore_ascii_case("maxsim"));
        let mut ranked: Vec<(usize, f32)> = if use_maxsim {
            let mut batches = Vec::with_capacity(documents.len() + 1);
            batches.push(self.tokenizer.encode(query, self.max_seq_len));
            for doc in documents {
                batches.push(self.tokenizer.encode(doc, self.max_seq_len));
            }
            let slices: Vec<(&[u32], &[u32])> = batches
                .iter()
                .map(|b| (b.input_ids.as_slice(), b.attention_mask.as_slice()))
                .collect();
            let (raw_seqs, _) = self
                .engine
                .run_hidden_batch_with_ctx(&slices)
                .map_err(RouterError::EmbedFailed)?;
            let dim = self.dim;
            let normed: Vec<Vec<f32>> = raw_seqs
                .into_iter()
                .map(|flat| {
                    let mut out = Vec::with_capacity(flat.len());
                    for chunk in flat.chunks_exact(dim) {
                        out.extend_from_slice(&l2_normalize_cpu(chunk));
                    }
                    out
                })
                .collect();
            let doc_refs: Vec<&[f32]> = normed[1..].iter().map(Vec::as_slice).collect();
            let scores = self.score_maxsim_preencoded(&normed[0], &doc_refs)?;
            scores.into_iter().enumerate().collect()
        } else if let Some(head) = &self.rerank_head {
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

    pub fn kv_pool_stats(&self) -> Option<(KvPoolStats, u64)> {
        let dec = self.decoder.as_ref()?;
        match &**dec {
            CausalEngine::Gpu(sched) => sched
                .decoder
                .kv_pool_stats()
                .ok()
                .map(|s| (s, sched.preemptions_total.load(Ordering::Relaxed))),
            CausalEngine::Speculative(inner) => inner
                .1
                .decoder
                .kv_pool_stats()
                .ok()
                .map(|s| (s, inner.1.preemptions_total.load(Ordering::Relaxed))),
            CausalEngine::Cpu(_) | CausalEngine::Pipeline(_) => None,
        }
    }

    fn cached_vocab_pieces(&self, vocab_size: usize) -> Arc<Vec<String>> {
        self.vocab_pieces_cache
            .get_or_init(|| Arc::new(self.tokenizer.vocab_pieces(vocab_size)))
            .clone()
    }

    pub fn generate_chat_batch(
        &self,
        prompts: &[&str],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
    ) -> Result<Vec<(String, usize, usize)>, RouterError> {
        let Some(decoder) = &self.decoder else {
            return Err(RouterError::EmbedFailed(
                "loaded model is not a causal decoder".to_string(),
            ));
        };
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        let encoded_prompts: Vec<Vec<u32>> = prompts
            .iter()
            .map(|prompt| {
                let batch = self.tokenizer.encode(prompt, self.max_seq_len);
                batch
                    .input_ids
                    .into_iter()
                    .zip(batch.attention_mask)
                    .filter(|(_, m)| *m != 0)
                    .map(|(id, _)| id)
                    .collect()
            })
            .collect();
        let eos = eos_token_id.or_else(|| self.tokenizer.eos_token_id());
        let generated_lists = match &**decoder {
            CausalEngine::Gpu(sched) => {
                let refs: Vec<&[u32]> = encoded_prompts.iter().map(Vec::as_slice).collect();
                sched
                    .decoder
                    .generate_batch(&sched.ctx, &refs, sampling, eos)
                    .map_err(|e| RouterError::EmbedFailed(e.to_string()))?
            }
            CausalEngine::Cpu(weights) => encoded_prompts
                .iter()
                .map(|p| weights.generate_cpu(p, sampling, eos))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| RouterError::EmbedFailed(e.to_string()))?,
            CausalEngine::Pipeline(pipe) => encoded_prompts
                .iter()
                .map(|p| pipe.generate(p, sampling, eos))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| RouterError::EmbedFailed(e.to_string()))?,
            CausalEngine::Speculative(inner) => {
                let (spec, sched) = &**inner;
                if sampling.temperature <= 0.0 {
                    encoded_prompts
                        .iter()
                        .map(|p| {
                            spec.generate(p, sampling.max_tokens, eos)
                                .map(|(ids, _)| ids)
                        })
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|e| RouterError::EmbedFailed(e.to_string()))?
                } else {
                    let refs: Vec<&[u32]> = encoded_prompts.iter().map(Vec::as_slice).collect();
                    sched
                        .decoder
                        .generate_batch(&sched.ctx, &refs, sampling, eos)
                        .map_err(|e| RouterError::EmbedFailed(e.to_string()))?
                }
            }
        };
        Ok(encoded_prompts
            .into_iter()
            .zip(generated_lists)
            .map(|(prompt_ids, gen_ids)| {
                let text = self.tokenizer.decode(&gen_ids);
                (text, prompt_ids.len(), gen_ids.len())
            })
            .collect())
    }

    pub fn generate_chat_streaming<F>(
        &self,
        prompt: &str,
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
        on_delta: F,
    ) -> Result<(String, usize, usize), RouterError>
    where
        F: FnMut(&str) -> bool,
    {
        self.generate_chat_streaming_with_format(prompt, sampling, eos_token_id, false, on_delta)
    }

    pub fn generate_chat_streaming_with_format<F>(
        &self,
        prompt: &str,
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
        force_json: bool,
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
        let eos = eos_token_id.or_else(|| self.tokenizer.eos_token_id());
        let vocab_size = match &**decoder {
            CausalEngine::Gpu(sched) => sched.decoder.config().vocab_size,
            CausalEngine::Cpu(weights) => weights.config.vocab_size,
            CausalEngine::Pipeline(_) => self.dim.max(1),
            CausalEngine::Speculative(inner) => inner.1.decoder.config().vocab_size,
        };
        let vocab_pieces = if force_json {
            Some(self.cached_vocab_pieces(vocab_size))
        } else {
            None
        };
        let json_mask = force_json.then(JsonMaskState::new);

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
        let run_scheduled = |sched: &CausalScheduler,
                             prompt_ids: Vec<u32>,
                             vocab_pieces: Option<Arc<Vec<String>>>,
                             json_mask: Option<JsonMaskState>,
                             emit: &mut dyn FnMut(u32) -> bool|
         -> Result<(), RouterError> {
            if !sched.is_healthy() {
                return Err(RouterError::EmbedFailed(
                    "causal scheduler is unhealthy".to_string(),
                ));
            }
            let (token_tx, token_rx) = mpsc::channel();
            sched.queue_depth.fetch_add(1, Ordering::Relaxed);
            match sched.tx.try_send(ScheduledChatJob {
                prompt_ids,
                sampling,
                eos_token_id: eos,
                vocab_pieces,
                json_mask,
                token_tx,
                prior_emitted: 0,
                preemptions: 0,
            }) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(_)) => {
                    sched.queue_depth.fetch_sub(1, Ordering::Relaxed);
                    sched.rejected_total.fetch_add(1, Ordering::Relaxed);
                    return Err(RouterError::EmbedFailed(
                        "causal scheduler queue is full".to_string(),
                    ));
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    sched.queue_depth.fetch_sub(1, Ordering::Relaxed);
                    sched.healthy.store(false, Ordering::Release);
                    return Err(RouterError::EmbedFailed(
                        "causal scheduler stopped".to_string(),
                    ));
                }
            }
            while let Ok(msg) = token_rx.recv() {
                match msg {
                    Ok(Some(id)) => {
                        if !emit(id) {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(err) => return Err(RouterError::EmbedFailed(err)),
                }
            }
            Ok(())
        };
        match &**decoder {
            CausalEngine::Gpu(sched) => {
                run_scheduled(sched, prompt_ids, vocab_pieces, json_mask, &mut emit_token)?;
            }
            CausalEngine::Pipeline(pipe) => {
                let generated = pipe
                    .generate(&prompt_ids, sampling, eos)
                    .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
                for id in generated {
                    if !emit_token(id) {
                        break;
                    }
                }
            }
            CausalEngine::Speculative(inner) => {
                let (spec, sched) = &**inner;
                if sampling.temperature <= 0.0 && json_mask.is_none() {
                    let (generated, _) = spec
                        .generate(&prompt_ids, sampling.max_tokens, eos)
                        .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
                    for id in generated {
                        if !emit_token(id) {
                            break;
                        }
                    }
                } else {
                    run_scheduled(sched, prompt_ids, vocab_pieces, json_mask, &mut emit_token)?;
                }
            }
            CausalEngine::Cpu(weights) => {
                if let (Some(mut mask), Some(pieces)) = (json_mask, vocab_pieces) {
                    let mut seq = prompt_ids;
                    for step in 0..sampling.max_tokens {
                        let logits = weights
                            .next_token_logits_cpu(&seq)
                            .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
                        let next_id = mask.select_next_token(&logits, &pieces, eos, sampling, step);
                        if Some(next_id) == eos || seq.len() >= weights.config.max_seq_len {
                            break;
                        }
                        if let Some(piece) = pieces.get(next_id as usize) {
                            mask.feed_str(piece);
                        }
                        seq.push(next_id);
                        if !emit_token(next_id) {
                            break;
                        }
                    }
                } else {
                    let generated = weights
                        .generate_cpu(&prompt_ids, sampling, eos)
                        .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
                    for id in generated {
                        if !emit_token(id) {
                            break;
                        }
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

impl RetrievalReranker for BertEmbedder {
    fn rerank_candidates(
        &self,
        query: &str,
        documents: &[String],
        top_k: usize,
        strategy: RetrievalRerankStrategy,
    ) -> Result<Vec<(usize, f32)>, RouterError> {
        match strategy {
            RetrievalRerankStrategy::None => Ok(documents
                .iter()
                .enumerate()
                .take(top_k)
                .map(|(idx, _)| (idx, 0.0))
                .collect()),
            RetrievalRerankStrategy::MaxSim => {
                self.rerank_with_strategy(query, documents, Some(top_k), Some("maxsim"))
            }
            RetrievalRerankStrategy::CrossEncoder => {
                if !self.has_rerank_head() {
                    return Err(RouterError::EmbedFailed(
                        "cross_encoder reranking requires a model with a rerank head".to_string(),
                    ));
                }
                self.rerank_with_strategy(query, documents, Some(top_k), None)
            }
        }
    }
}

enum VisionEngine {
    Gpu(Box<(Arc<GpuContext>, GpuVitModel)>),
    Cpu(Box<VitWeights>),
}

pub struct VisionEmbedder {
    engine: VisionEngine,
    model_name: String,
    precision_kind: &'static str,
    adapter_name: String,
    image_size: usize,
    patch_size: usize,
    num_channels: usize,
    seq_len: usize,
    dim: usize,
}

impl VisionEmbedder {
    pub fn from_vit_weights(
        weights: VitWeights,
        model_name: impl Into<String>,
        precision: WeightPrecision,
        force_cpu: bool,
    ) -> Result<Self, RouterError> {
        Self::from_vit_weights_with_adapter(weights, model_name, precision, force_cpu, None)
    }

    pub fn from_vit_weights_with_adapter(
        weights: VitWeights,
        model_name: impl Into<String>,
        precision: WeightPrecision,
        force_cpu: bool,
        adapter_selector: Option<&str>,
    ) -> Result<Self, RouterError> {
        let image_size = weights.config.image_size;
        let patch_size = weights.config.patch_size;
        let num_channels = weights.config.num_channels;
        let seq_len = weights.config.seq_len();
        let dim = weights.output_dim();
        let model_name = model_name.into();
        if force_cpu {
            return Ok(Self {
                engine: VisionEngine::Cpu(Box::new(weights)),
                model_name,
                precision_kind: "cpu_f32",
                adapter_name: "cpu_reference".to_string(),
                image_size,
                patch_size,
                num_channels,
                seq_len,
                dim,
            });
        }
        let env_selector = std::env::var("EMBEDROUTE_ADAPTER").ok();
        let effective_selector = adapter_selector
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(env_selector.as_deref());
        let ctx = Arc::new(
            GpuContext::from_adapter_selector(effective_selector)
                .map_err(|e| RouterError::EmbedFailed(e.to_string()))?,
        );
        let gpu = GpuVitModel::from_weights_with_precision(&ctx, &weights, precision)
            .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
        let precision_kind = match gpu.precision {
            WeightPrecision::F32 => "f32",
            WeightPrecision::F16Packed => "f16_packed",
            WeightPrecision::F16Auto => "f16_hw",
            WeightPrecision::I8Packed => "i8_packed",
            WeightPrecision::I4Packed => "i4_packed",
            WeightPrecision::Q4K => "q4_k",
        };
        let adapter_name = format!("{} ({:?})", ctx.adapter_info.name, ctx.adapter_info.backend);
        Ok(Self {
            engine: VisionEngine::Gpu(Box::new((ctx, gpu))),
            model_name,
            precision_kind,
            adapter_name,
            image_size,
            patch_size,
            num_channels,
            seq_len,
            dim,
        })
    }

    pub fn embed_image(&self, pixels_chw: &[f32]) -> Result<Vec<f32>, RouterError> {
        match &self.engine {
            VisionEngine::Gpu(inner) => {
                let (ctx, model) = &**inner;
                model
                    .forward_image(ctx, pixels_chw)
                    .map_err(|e| RouterError::EmbedFailed(e.to_string()))
            }
            VisionEngine::Cpu(weights) => weights
                .forward_image_cpu(pixels_chw)
                .map_err(|e| RouterError::EmbedFailed(e.to_string())),
        }
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn arch_kind(&self) -> &'static str {
        "vit"
    }

    pub fn precision_kind(&self) -> &'static str {
        self.precision_kind
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn image_size(&self) -> usize {
        self.image_size
    }

    pub fn patch_size(&self) -> usize {
        self.patch_size
    }

    pub fn num_channels(&self) -> usize {
        self.num_channels
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn output_dim(&self) -> usize {
        self.dim
    }
}

#[cfg(test)]
mod gpu_telemetry_tests {
    use super::*;
    use embedroute_core::{
        BertConfig, BertLayerWeights, ModernBertConfig, ModernBertLayerWeights, NomicConfig,
        NomicLayerWeights, PoolingStrategy, Tensor, TensorShape,
    };

    struct DummyTokenizer;

    impl Tokenizer for DummyTokenizer {
        fn encode(&self, _text: &str, _max_len: usize) -> TokenBatch {
            TokenBatch {
                input_ids: vec![0],
                attention_mask: vec![1],
            }
        }

        fn encode_pair(&self, _query: &str, _document: &str, _max_len: usize) -> TokenBatch {
            self.encode("", 0)
        }

        fn decode(&self, _ids: &[u32]) -> String {
            String::new()
        }
    }

    fn zeros(dims: &[usize]) -> Tensor {
        Tensor::zeros(TensorShape::new(dims.to_vec()).unwrap())
    }

    fn make_bert() -> BertWeights {
        let h = 16;
        let inter = 32;
        BertWeights {
            config: BertConfig {
                vocab_size: 32,
                hidden_size: h,
                num_hidden_layers: 1,
                num_attention_heads: 4,
                intermediate_size: inter,
                max_position_embeddings: 16,
                type_vocab_size: 2,
                layer_norm_eps: 1e-12,
                pooling: PoolingStrategy::Mean,
                position_offset: 0,
            },
            word_embeddings: zeros(&[32, h]),
            position_embeddings: zeros(&[16, h]),
            token_type_embeddings: zeros(&[2, h]),
            emb_ln_gamma: zeros(&[h]),
            emb_ln_beta: zeros(&[h]),
            layers: vec![BertLayerWeights {
                w_q: zeros(&[h, h]),
                b_q: zeros(&[h]),
                w_k: zeros(&[h, h]),
                b_k: zeros(&[h]),
                w_v: zeros(&[h, h]),
                b_v: zeros(&[h]),
                w_o: zeros(&[h, h]),
                b_o: zeros(&[h]),
                attn_ln_gamma: zeros(&[h]),
                attn_ln_beta: zeros(&[h]),
                w_1: zeros(&[h, inter]),
                b_1: zeros(&[inter]),
                w_2: zeros(&[inter, h]),
                b_2: zeros(&[h]),
                ffn_ln_gamma: zeros(&[h]),
                ffn_ln_beta: zeros(&[h]),
            }],
        }
    }

    fn make_nomic() -> NomicWeights {
        let h = 16;
        let inter = 32;
        NomicWeights {
            config: NomicConfig {
                vocab_size: 32,
                hidden_size: h,
                num_hidden_layers: 1,
                num_attention_heads: 4,
                intermediate_size: inter,
                max_seq_len: 16,
                type_vocab_size: 2,
                layer_norm_eps: 1e-12,
                rope_theta: 10_000.0,
                pooling: PoolingStrategy::Mean,
            },
            word_embeddings: zeros(&[32, h]),
            token_type_embeddings: zeros(&[2, h]),
            emb_ln_gamma: zeros(&[h]),
            emb_ln_beta: zeros(&[h]),
            layers: vec![NomicLayerWeights {
                w_q: zeros(&[h, h]),
                b_q: zeros(&[h]),
                w_k: zeros(&[h, h]),
                b_k: zeros(&[h]),
                w_v: zeros(&[h, h]),
                b_v: zeros(&[h]),
                w_o: zeros(&[h, h]),
                b_o: zeros(&[h]),
                attn_ln_gamma: zeros(&[h]),
                attn_ln_beta: zeros(&[h]),
                w_gate: zeros(&[h, inter]),
                b_gate: zeros(&[inter]),
                w_up: zeros(&[h, inter]),
                b_up: zeros(&[inter]),
                w_down: zeros(&[inter, h]),
                b_down: zeros(&[h]),
                ffn_ln_gamma: zeros(&[h]),
                ffn_ln_beta: zeros(&[h]),
            }],
        }
    }

    fn make_modernbert() -> ModernBertWeights {
        let h = 16;
        let kv_h = 8;
        let inter = 32;
        ModernBertWeights {
            config: ModernBertConfig {
                vocab_size: 32,
                hidden_size: h,
                num_hidden_layers: 1,
                num_attention_heads: 4,
                num_kv_heads: 2,
                intermediate_size: inter,
                max_seq_len: 16,
                norm_eps: 1e-5,
                rope_theta: 10_000.0,
                pooling: PoolingStrategy::Mean,
                is_causal: false,
            },
            word_embeddings: zeros(&[32, h]),
            final_norm_w: zeros(&[h]),
            lm_head_w: None,
            layers: vec![ModernBertLayerWeights {
                attn_norm_w: zeros(&[h]),
                w_q: zeros(&[h, h]),
                b_q: zeros(&[h]),
                w_k: zeros(&[h, kv_h]),
                b_k: zeros(&[kv_h]),
                w_v: zeros(&[h, kv_h]),
                b_v: zeros(&[kv_h]),
                w_o: zeros(&[h, h]),
                b_o: zeros(&[h]),
                ffn_norm_w: zeros(&[h]),
                w_gate: zeros(&[h, inter]),
                b_gate: zeros(&[inter]),
                w_up: zeros(&[h, inter]),
                b_up: zeros(&[inter]),
                w_down: zeros(&[inter, h]),
                b_down: zeros(&[h]),
            }],
        }
    }

    #[test]
    fn backend_weight_bytes_all() {
        let tok: Arc<dyn Tokenizer> = Arc::new(DummyTokenizer);

        let bert = make_bert();
        let nomic = make_nomic();
        let mb = make_modernbert();

        let bert_cpu_bytes = bert.weight_bytes();
        let nomic_cpu_bytes = nomic.weight_bytes();
        let mb_cpu_bytes = mb.weight_bytes();

        let bert_cpu = BertEmbedder::from_weights_with_precision(
            bert.clone(),
            tok.clone(),
            16,
            "bert-cpu",
            WeightPrecision::F32,
            true,
        )
        .unwrap();
        let nomic_cpu = BertEmbedder::from_nomic_weights(
            nomic.clone(),
            tok.clone(),
            16,
            "nomic-cpu",
            WeightPrecision::F32,
            true,
        )
        .unwrap();
        let mb_cpu = BertEmbedder::from_modernbert_weights(
            mb.clone(),
            tok.clone(),
            16,
            "mb-cpu",
            WeightPrecision::F32,
            true,
        )
        .unwrap();

        assert_eq!(bert_cpu.backend_kind(), "cpu");
        assert_eq!(bert_cpu.weight_bytes(), Some(bert_cpu_bytes));
        assert_eq!(nomic_cpu.backend_kind(), "cpu");
        assert_eq!(nomic_cpu.weight_bytes(), Some(nomic_cpu_bytes));
        assert_eq!(mb_cpu.backend_kind(), "cpu");
        assert_eq!(mb_cpu.weight_bytes(), Some(mb_cpu_bytes));

        let bert_gpu = BertEmbedder::from_weights_with_precision(
            bert,
            tok.clone(),
            16,
            "bert-gpu",
            WeightPrecision::F32,
            false,
        )
        .unwrap();
        let nomic_gpu = BertEmbedder::from_nomic_weights(
            nomic,
            tok.clone(),
            16,
            "nomic-gpu",
            WeightPrecision::F32,
            false,
        )
        .unwrap();
        let mb_gpu = BertEmbedder::from_modernbert_weights(
            mb,
            tok,
            16,
            "mb-gpu",
            WeightPrecision::F32,
            false,
        )
        .unwrap();

        assert_eq!(bert_gpu.backend_kind(), "gpu");
        assert!(bert_gpu.weight_bytes().is_some_and(|b| b > 0));
        assert_eq!(nomic_gpu.backend_kind(), "gpu");
        assert_eq!(nomic_gpu.weight_bytes(), Some(nomic_cpu_bytes));
        assert_eq!(mb_gpu.backend_kind(), "gpu");
        assert_eq!(
            mb_gpu.weight_bytes(),
            Some(mb_cpu_bytes + 16 * std::mem::size_of::<f32>())
        );
    }

    #[test]
    fn backend_memory_breakdown_cpu_and_gpu() {
        let tok: Arc<dyn Tokenizer> = Arc::new(DummyTokenizer);
        let bert = make_bert();
        let cpu_bytes = bert.weight_bytes();

        let bert_cpu = BertEmbedder::from_weights_with_precision(
            bert.clone(),
            tok.clone(),
            16,
            "bert-cpu",
            WeightPrecision::F32,
            true,
        )
        .unwrap();
        let cpu_bd = bert_cpu.memory_breakdown().unwrap();
        assert_eq!(cpu_bd.weight_bytes, cpu_bytes);
        assert_eq!(cpu_bd.scratch_bytes, 0);
        assert_eq!(cpu_bd.kv_cache_bytes, 0);
        assert_eq!(cpu_bd.peak_vram_estimate_bytes(), cpu_bytes as u64);

        let bert_gpu = BertEmbedder::from_weights_with_precision(
            bert,
            tok,
            16,
            "bert-gpu",
            WeightPrecision::F32,
            false,
        )
        .unwrap();
        let gpu_bd = bert_gpu.memory_breakdown().unwrap();
        assert_eq!(Some(gpu_bd.weight_bytes), bert_gpu.weight_bytes());
        assert_eq!(gpu_bd.kv_cache_bytes, 0);
        assert_eq!(
            gpu_bd.peak_vram_estimate_bytes(),
            (gpu_bd.weight_bytes as u64).saturating_add(gpu_bd.scratch_bytes)
        );
    }
}

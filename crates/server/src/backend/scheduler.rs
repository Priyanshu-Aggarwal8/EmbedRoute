use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

use embedroute_core::{JsonMaskState, SamplingParams, sample_next_token_with_history};
use embedroute_gpu::{
    BatchSlotFailure, DEFAULT_PREFILL_CHUNK_TOKENS, DecodeActiveSlot, GpuCausalDecoder, GpuContext,
    PrefillChunkState, RowOutput, RowSampleMode,
};

pub(super) const MAX_SLOT_PREEMPTIONS: u8 = 2;

pub(super) fn build_seen_bitset(seen_tokens: &[u32], vocab_size: usize) -> Vec<u32> {
    let mut bits = vec![0_u32; vocab_size.div_ceil(32)];
    for &tok in seen_tokens {
        let idx = tok as usize;
        if let Some(word) = bits.get_mut(idx / 32) {
            *word |= 1_u32 << (idx % 32);
        }
    }
    bits
}

pub(super) fn sample_mode_for(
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

pub(super) struct ScheduledChatJob {
    pub(super) prompt_ids: Vec<u32>,
    pub(super) sampling: SamplingParams,
    pub(super) eos_token_id: Option<u32>,
    pub(super) vocab_pieces: Option<Arc<Vec<String>>>,
    pub(super) json_mask: Option<JsonMaskState>,
    pub(super) token_tx: mpsc::Sender<Result<Option<u32>, String>>,
    pub(super) prior_emitted: usize,
    pub(super) preemptions: u8,
}

pub(super) struct RunningChatSlot {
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

pub(super) struct PendingPrefill {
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

pub(super) struct CausalScheduler {
    pub(super) ctx: Arc<GpuContext>,
    pub(super) decoder: Arc<GpuCausalDecoder>,
    pub(super) tx: mpsc::SyncSender<ScheduledChatJob>,
    pub(super) healthy: Arc<AtomicBool>,
    pub(super) queue_depth: Arc<AtomicUsize>,
    pub(super) rejected_total: Arc<AtomicU64>,
    pub(super) preemptions_total: Arc<AtomicU64>,
}

pub(super) fn resolve_scheduler_queue_cap() -> usize {
    std::env::var("EMBEDROUTE_SCHEDULER_QUEUE_CAP")
        .ok()
        .or_else(|| std::env::var("EMBEDROUTE_BATCHER_QUEUE_CAP").ok())
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(crate::batcher::DEFAULT_BATCHER_QUEUE_CAP)
}

impl CausalScheduler {
    pub(super) fn new(ctx: Arc<GpuContext>, decoder: GpuCausalDecoder) -> Self {
        Self::from_shared(ctx, Arc::new(decoder))
    }

    pub(super) fn from_shared(ctx: Arc<GpuContext>, decoder: Arc<GpuCausalDecoder>) -> Self {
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
                    let msg = crate::panic_payload_message(&*payload, "unknown panic payload");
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

    pub(super) fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire) && self.ctx.is_healthy()
    }
}

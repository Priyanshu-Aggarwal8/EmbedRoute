mod kernels;
mod session;
mod types;

use kernels::{DecoderKernels, PagedSubchunkRequest, PrefillStepRequest};
pub(crate) use session::DecoderSessionState;
use types::pick_next_token;
pub use types::{
    BatchSlotFailure, BatchStepOutcome, DecodeActiveSlot, KvPoolStats, PrefillChunkState,
    RowOutput, RowSampleMode,
};

use std::sync::Mutex;

use embedroute_core::{
    CoreError, JsonMaskState, KV_PAGE_SIZE, KvCachePrecision, ModernBertConfig, ModernBertWeights,
    SamplingParams, Tensor, TensorShape,
};

use crate::bert::{
    LayerNormParams, MAX_WG_1D, MatmulParams, U32PairParams, WeightPrecision, concat_qkv_weights,
    upload_linear_and_bias, varlen_attention_workgroups,
};
use crate::kernels::argmax::{ArgmaxParams, RowMaskedConfig, RowSampleConfig, SampleMaskedParams};
use crate::kernels::attention::AttentionParams;
use crate::kernels::paged_attention::{PagedAttentionParams, ReshapeAndCacheParams};
use crate::modernbert::{GpuModernLayerWeights, RopeParams};
use crate::{GpuContext, GpuError, GpuMemoryBreakdown, buffer};

pub(super) const WG_64: u32 = 64;
pub const DEFAULT_DECODER_MAX_CONTEXT: usize = 2048;
pub const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 512;
pub(super) const DEFAULT_PREFIX_CACHE_ENTRIES: usize = 16;

pub struct GpuCausalDecoder {
    config: ModernBertConfig,
    precision: WeightPrecision,
    kv_precision: KvCachePrecision,
    kernels: DecoderKernels,
    word_embeddings: wgpu::Buffer,
    zero_type_embeddings: wgpu::Buffer,
    final_norm_w: wgpu::Buffer,
    lm_head_w: wgpu::Buffer,
    lm_head_b: wgpu::Buffer,
    layers: Vec<GpuModernLayerWeights>,
    session: Mutex<DecoderSessionState>,
}

impl GpuCausalDecoder {
    pub fn from_weights(ctx: &GpuContext, weights: &ModernBertWeights) -> Result<Self, GpuError> {
        Self::from_weights_with_precision(ctx, weights, WeightPrecision::F32)
    }

    pub fn from_weights_with_precision(
        ctx: &GpuContext,
        weights: &ModernBertWeights,
        precision: WeightPrecision,
    ) -> Result<Self, GpuError> {
        let env_cap = std::env::var("EMBEDROUTE_MAX_CONTEXT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_DECODER_MAX_CONTEXT);
        let kv_precision = std::env::var("EMBEDROUTE_KV_CACHE")
            .map(|v| KvCachePrecision::from_label(&v))
            .unwrap_or(KvCachePrecision::F32);
        Self::from_weights_full(ctx, weights, precision, kv_precision, env_cap)
    }

    pub fn from_weights_with_context(
        ctx: &GpuContext,
        weights: &ModernBertWeights,
        precision: WeightPrecision,
        max_context_limit: usize,
    ) -> Result<Self, GpuError> {
        let kv_precision = std::env::var("EMBEDROUTE_KV_CACHE")
            .map(|v| KvCachePrecision::from_label(&v))
            .unwrap_or(KvCachePrecision::F32);
        Self::from_weights_full(ctx, weights, precision, kv_precision, max_context_limit)
    }

    pub fn from_weights_full(
        ctx: &GpuContext,
        weights: &ModernBertWeights,
        precision: WeightPrecision,
        kv_precision: KvCachePrecision,
        max_context_limit: usize,
    ) -> Result<Self, GpuError> {
        weights.config.validate()?;
        if !weights.config.is_causal {
            return Err(CoreError::InvalidConfig(
                "GpuCausalDecoder requires is_causal=true model config".to_string(),
            )
            .into());
        }

        let head_dim = weights.config.hidden_size / weights.config.num_attention_heads;
        let kernels = DecoderKernels::new(ctx, precision, kv_precision, head_dim);
        let h = weights.config.hidden_size;
        let word_embeddings =
            buffer::storage_read_f32(ctx, "dec-word-emb", weights.word_embeddings.as_slice());
        let zeros = vec![0.0_f32; h];
        let zero_type_embeddings = buffer::storage_read_f32(ctx, "dec-type-zero", &zeros);
        let final_norm_w =
            buffer::storage_read_f32(ctx, "dec-final-norm-w", weights.final_norm_w.as_slice());
        let lm_head_tensor = weights.effective_lm_head()?;
        let lm_bias_zeros = Tensor::new(
            vec![0.0_f32; weights.config.vocab_size],
            TensorShape::new(vec![weights.config.vocab_size])?,
        )?;
        let (lm_head_w, lm_head_b, _) = upload_linear_and_bias(
            ctx,
            "dec-lm-head-w",
            "dec-lm-head-b",
            &lm_head_tensor,
            &lm_bias_zeros,
            precision,
        )?;

        let mut layers = Vec::with_capacity(weights.layers.len());
        for (i, l) in weights.layers.iter().enumerate() {
            let (w_qkv_tensor, b_qkv_tensor) =
                concat_qkv_weights(&l.w_q, &l.w_k, &l.w_v, &l.b_q, &l.b_k, &l.b_v)?;
            let (w_qkv, b_qkv, _) = upload_linear_and_bias(
                ctx,
                &format!("dec-l{i}-wqkv"),
                &format!("dec-l{i}-bqkv"),
                &w_qkv_tensor,
                &b_qkv_tensor,
                precision,
            )?;
            let (w_o, b_o, _) = upload_linear_and_bias(
                ctx,
                &format!("dec-l{i}-wo"),
                &format!("dec-l{i}-bo"),
                &l.w_o,
                &l.b_o,
                precision,
            )?;
            let (w_gate, b_gate, _) = upload_linear_and_bias(
                ctx,
                &format!("dec-l{i}-wg"),
                &format!("dec-l{i}-bg"),
                &l.w_gate,
                &l.b_gate,
                precision,
            )?;
            let (w_up, b_up, _) = upload_linear_and_bias(
                ctx,
                &format!("dec-l{i}-wu"),
                &format!("dec-l{i}-bu"),
                &l.w_up,
                &l.b_up,
                precision,
            )?;
            let (w_down, b_down, _) = upload_linear_and_bias(
                ctx,
                &format!("dec-l{i}-wd"),
                &format!("dec-l{i}-bd"),
                &l.w_down,
                &l.b_down,
                precision,
            )?;
            layers.push(GpuModernLayerWeights {
                attn_norm_w: buffer::storage_read_f32(
                    ctx,
                    &format!("dec-l{i}-attn-nw"),
                    l.attn_norm_w.as_slice(),
                ),
                w_qkv,
                b_qkv,
                w_o,
                b_o,
                ffn_norm_w: buffer::storage_read_f32(
                    ctx,
                    &format!("dec-l{i}-ffn-nw"),
                    l.ffn_norm_w.as_slice(),
                ),
                w_gate,
                b_gate,
                w_up,
                b_up,
                w_down,
                b_down,
            });
        }

        let mut decoder = Self {
            config: weights.config.clone(),
            precision,
            kv_precision,
            kernels,
            word_embeddings,
            zero_type_embeddings,
            final_norm_w,
            lm_head_w,
            lm_head_b,
            layers,
            session: Mutex::new(DecoderSessionState::empty(ctx)?),
        };
        let val_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let state_res = DecoderSessionState::new(ctx, &decoder, max_context_limit);
        let oom_err = pollster::block_on(oom_scope.pop());
        let val_err = pollster::block_on(val_scope.pop());
        if let Some(err) = oom_err {
            return Err(GpuError::Allocation(format!(
                "out of VRAM while allocating causal decoder KV/scratch buffers (max_context={max_context_limit}): {err}"
            )));
        }
        if let Some(err) = val_err {
            return Err(GpuError::Allocation(format!(
                "validation error while initializing causal decoder (max_context={max_context_limit}): {err}"
            )));
        }
        let state = state_res?;
        decoder.session = Mutex::new(state);
        Ok(decoder)
    }

    pub fn config(&self) -> &ModernBertConfig {
        &self.config
    }

    pub fn kv_precision(&self) -> KvCachePrecision {
        self.kv_precision
    }

    pub fn cached_prefix_count(&self) -> Result<usize, GpuError> {
        let session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        Ok(session.prefix_cache.len())
    }

    pub fn kv_pool_stats(&self) -> Result<KvPoolStats, GpuError> {
        let session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let total = session.alloc.total_pages();
        let free = session.alloc.free_pages();
        Ok(KvPoolStats {
            used_pages: total.saturating_sub(free),
            total_pages: total,
            cached_prefixes: session.prefix_cache.len(),
        })
    }

    pub fn max_context_len(&self) -> Result<usize, GpuError> {
        let session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        Ok(session.max_seq_len)
    }

    pub fn max_decode_batch(&self) -> Result<usize, GpuError> {
        let session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        Ok(session.max_decode_batch)
    }

    pub fn weight_bytes(&self) -> usize {
        let mut total = [
            &self.word_embeddings,
            &self.zero_type_embeddings,
            &self.final_norm_w,
            &self.lm_head_w,
            &self.lm_head_b,
        ]
        .into_iter()
        .map(wgpu::Buffer::size)
        .fold(0_u64, u64::saturating_add);
        for l in &self.layers {
            total = [
                &l.attn_norm_w,
                &l.w_qkv,
                &l.b_qkv,
                &l.w_o,
                &l.b_o,
                &l.ffn_norm_w,
                &l.w_gate,
                &l.b_gate,
                &l.w_up,
                &l.b_up,
                &l.w_down,
                &l.b_down,
            ]
            .into_iter()
            .map(wgpu::Buffer::size)
            .fold(total, u64::saturating_add);
        }
        usize::try_from(total).unwrap_or(usize::MAX)
    }

    pub fn memory_breakdown(&self) -> GpuMemoryBreakdown {
        let (scratch_bytes, kv_cache_bytes) = self
            .session
            .lock()
            .map(|s| (s.scratch_bytes, s.kv_cache_bytes))
            .unwrap_or((0, 0));
        GpuMemoryBreakdown {
            weight_bytes: self.weight_bytes(),
            scratch_bytes,
            kv_cache_bytes,
        }
    }

    pub fn next_token_logits_gpu(
        &self,
        ctx: &GpuContext,
        prompt_ids: &[u32],
    ) -> Result<Vec<f32>, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.validate_prompt(prompt_ids, s.max_seq_len)?;
        let needed_blocks = prompt_ids.len().div_ceil(KV_PAGE_SIZE);
        s.prefix_cache
            .evict_lru_for_pages(&mut s.alloc, needed_blocks);
        let seq_id = s.next_seq_id;
        s.next_seq_id += 1;
        let table = s.alloc.allocate_for_seq(seq_id, prompt_ids.len())?.to_vec();
        let res = self.run_prefill_step(
            ctx,
            s,
            PrefillStepRequest {
                tokens: prompt_ids,
                block_table: &table,
                trailing_rows: 1,
                emit_lm_head: true,
                sample_modes: &[RowSampleMode::HostLogits],
            },
        );
        s.alloc.free_seq(seq_id);
        match res?.and_then(|mut rows| rows.pop()) {
            Some(RowOutput::Logits(v)) => Ok(v),
            Some(RowOutput::Argmax(_)) | None => {
                Err(CoreError::InvalidConfig("expected logits row from prefill".into()).into())
            }
        }
    }

    pub fn verify_trailing_argmax_gpu(
        &self,
        ctx: &GpuContext,
        tokens: &[u32],
        trailing_count: usize,
    ) -> Result<Vec<u32>, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.validate_prompt(tokens, s.max_seq_len)?;
        if trailing_count == 0
            || trailing_count > tokens.len()
            || trailing_count > s.max_decode_batch
        {
            return Err(CoreError::InvalidConfig(format!(
                "verify_trailing_argmax count {trailing_count} invalid for len {} / batch cap {}",
                tokens.len(),
                s.max_decode_batch
            ))
            .into());
        }
        let needed_blocks = tokens.len().div_ceil(KV_PAGE_SIZE);
        s.prefix_cache
            .evict_lru_for_pages(&mut s.alloc, needed_blocks);
        let seq_id = s.next_seq_id;
        s.next_seq_id += 1;
        let table = s.alloc.allocate_for_seq(seq_id, tokens.len())?.to_vec();
        let argmax_flags = vec![RowSampleMode::Argmax; trailing_count];
        let res = self.run_prefill_step(
            ctx,
            s,
            PrefillStepRequest {
                tokens,
                block_table: &table,
                trailing_rows: trailing_count,
                emit_lm_head: true,
                sample_modes: &argmax_flags,
            },
        );
        s.alloc.free_seq(seq_id);
        let rows = res?.ok_or_else(|| {
            GpuError::from(CoreError::InvalidConfig(
                "expected argmax rows from prefill".into(),
            ))
        })?;
        rows.into_iter()
            .map(|r| match r {
                RowOutput::Argmax(id) => Ok(id),
                RowOutput::Logits(_) => {
                    Err(CoreError::InvalidConfig("expected argmax row".into()).into())
                }
            })
            .collect()
    }

    pub fn generate(
        &self,
        ctx: &GpuContext,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
    ) -> Result<Vec<u32>, GpuError> {
        self.generate_streaming(ctx, prompt_ids, sampling, eos_token_id, |_| true)
    }

    pub fn generate_streaming<F>(
        &self,
        ctx: &GpuContext,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
        on_token: F,
    ) -> Result<Vec<u32>, GpuError>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_streaming_with_mask(
            ctx,
            prompt_ids,
            sampling,
            eos_token_id,
            None,
            None,
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with_mask<F>(
        &self,
        ctx: &GpuContext,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
        vocab_pieces: Option<&[String]>,
        mut json_mask: Option<JsonMaskState>,
        mut on_token: F,
    ) -> Result<Vec<u32>, GpuError>
    where
        F: FnMut(u32) -> bool,
    {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.validate_prompt(prompt_ids, s.max_seq_len)?;

        let use_gpu_argmax = sampling.is_greedy_fast_path() && json_mask.is_none();
        let (mut slot, first_out) = self.begin_slot(ctx, s, prompt_ids, use_gpu_argmax)?;

        let mut seen = prompt_ids.to_vec();
        let mut cur_row_out = first_out;
        let run_result = (|| -> Result<Vec<u32>, GpuError> {
            let mut generated = Vec::new();
            for step in 0..sampling.max_tokens {
                let next_id = pick_next_token(
                    &cur_row_out,
                    sampling,
                    &seen,
                    step,
                    eos_token_id,
                    vocab_pieces,
                    json_mask.as_mut(),
                );
                if Some(next_id) == eos_token_id || slot.cur_len >= s.max_seq_len {
                    break;
                }
                generated.push(next_id);
                seen.push(next_id);
                if !on_token(next_id) || generated.len() >= sampling.max_tokens {
                    break;
                }
                if slot.cur_len + 1 >= s.max_seq_len {
                    break;
                }
                slot.next_token_pending = Some(next_id);
                let outcome = self.step_slots_decode_isolated(
                    ctx,
                    s,
                    std::slice::from_mut(&mut slot),
                    &[RowSampleMode::from_bool(use_gpu_argmax)],
                )?;
                if let Some((_, fail)) = outcome.failed.into_iter().next() {
                    return Err(CoreError::InvalidConfig(fail.message().to_string()).into());
                }
                cur_row_out = outcome
                    .outputs
                    .into_iter()
                    .next()
                    .map(|(_, out)| out)
                    .ok_or_else(|| {
                        GpuError::from(CoreError::InvalidConfig("missing decode output".into()))
                    })?;
            }
            Ok(generated)
        })();

        match run_result {
            Ok(g) => {
                self.finish_slot(s, slot, true);
                Ok(g)
            }
            Err(err) => {
                self.finish_slot(s, slot, false);
                Err(err)
            }
        }
    }

    pub fn generate_batch(
        &self,
        ctx: &GpuContext,
        prompts: &[&[u32]],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
    ) -> Result<Vec<Vec<u32>>, GpuError> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        if prompts.len() > s.max_decode_batch {
            return Err(CoreError::InvalidConfig(format!(
                "generate_batch size {} exceeds max_decode_batch {}",
                prompts.len(),
                s.max_decode_batch
            ))
            .into());
        }
        for p in prompts {
            self.validate_prompt(p, s.max_seq_len)?;
        }

        let use_gpu_argmax = sampling.is_greedy_fast_path();
        let mut active: Vec<Option<DecodeActiveSlot>> = Vec::with_capacity(prompts.len());
        let mut row_outs: Vec<Option<RowOutput>> = Vec::with_capacity(prompts.len());
        let mut generated = vec![Vec::new(); prompts.len()];
        let mut seen_all: Vec<Vec<u32>> = prompts.iter().map(|p| p.to_vec()).collect();

        for p in prompts {
            match self.begin_slot(ctx, s, p, use_gpu_argmax) {
                Ok((slot, out)) => {
                    active.push(Some(slot));
                    row_outs.push(Some(out));
                }
                Err(err) => {
                    for slot in active.into_iter().flatten() {
                        self.finish_slot(s, slot, false);
                    }
                    return Err(err);
                }
            }
        }

        for step in 0..sampling.max_tokens {
            let mut live_indices = Vec::new();
            for (idx, maybe_slot) in active.iter_mut().enumerate() {
                let Some(slot) = maybe_slot.as_mut() else {
                    continue;
                };
                let out_ref = row_outs[idx].as_ref().expect("active slot has output");
                let next_id = pick_next_token(
                    out_ref,
                    sampling,
                    &seen_all[idx],
                    step,
                    eos_token_id,
                    None,
                    None,
                );
                if Some(next_id) == eos_token_id || slot.cur_len >= s.max_seq_len {
                    let done = maybe_slot.take().unwrap();
                    self.finish_slot(s, done, true);
                    continue;
                }
                generated[idx].push(next_id);
                seen_all[idx].push(next_id);
                if generated[idx].len() >= sampling.max_tokens || slot.cur_len + 1 >= s.max_seq_len
                {
                    let done = maybe_slot.take().unwrap();
                    self.finish_slot(s, done, true);
                    continue;
                }
                slot.next_token_pending = Some(next_id);
                live_indices.push(idx);
            }

            if live_indices.is_empty() {
                break;
            }

            let mut batch_slots: Vec<DecodeActiveSlot> = live_indices
                .iter()
                .map(|&idx| active[idx].take().unwrap())
                .collect();
            let argmax_flags = vec![RowSampleMode::from_bool(use_gpu_argmax); batch_slots.len()];
            match self.step_slots_decode_isolated(ctx, s, &mut batch_slots, &argmax_flags) {
                Ok(outcome) => {
                    if let Some((_, fail)) = outcome.failed.into_iter().next() {
                        for slot in batch_slots {
                            self.finish_slot(s, slot, false);
                        }
                        for slot in active.into_iter().flatten() {
                            self.finish_slot(s, slot, false);
                        }
                        return Err(CoreError::InvalidConfig(fail.message().to_string()).into());
                    }
                    let mut out_map: Vec<Option<RowOutput>> =
                        (0..batch_slots.len()).map(|_| None).collect();
                    for (local_idx, out) in outcome.outputs {
                        out_map[local_idx] = Some(out);
                    }
                    for ((idx, slot), maybe_out) in
                        live_indices.into_iter().zip(batch_slots).zip(out_map)
                    {
                        active[idx] = Some(slot);
                        row_outs[idx] = maybe_out;
                    }
                }
                Err(err) => {
                    for slot in batch_slots {
                        self.finish_slot(s, slot, false);
                    }
                    for slot in active.into_iter().flatten() {
                        self.finish_slot(s, slot, false);
                    }
                    return Err(err);
                }
            }
        }

        for slot in active.into_iter().flatten() {
            self.finish_slot(s, slot, true);
        }
        Ok(generated)
    }

    pub fn begin_prefill_chunk_for_scheduler(
        &self,
        prompt_ids: &[u32],
    ) -> Result<PrefillChunkState, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.begin_prefill_chunk_inner(s, prompt_ids)
    }

    pub fn step_prefill_chunk_for_scheduler(
        &self,
        ctx: &GpuContext,
        state: &mut PrefillChunkState,
        chunk_tokens: usize,
        sample_mode: RowSampleMode,
    ) -> Result<Option<RowOutput>, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.step_prefill_chunk_inner(ctx, s, state, chunk_tokens, sample_mode)
    }

    pub fn step_batch_isolated_for_scheduler(
        &self,
        ctx: &GpuContext,
        slots: &mut [DecodeActiveSlot],
        sample_modes: &[RowSampleMode],
    ) -> Result<BatchStepOutcome, GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.step_slots_decode_isolated(ctx, s, slots, sample_modes)
    }

    pub fn finish_slot_for_scheduler(
        &self,
        slot: DecodeActiveSlot,
        save_prefix: bool,
    ) -> Result<(), GpuError> {
        let mut session = self.session.lock().map_err(|_| GpuError::ScratchPoisoned)?;
        let s = &mut *session;
        self.finish_slot(s, slot, save_prefix);
        Ok(())
    }

    fn validate_prompt(&self, prompt_ids: &[u32], max_seq_len: usize) -> Result<(), GpuError> {
        if prompt_ids.is_empty() || prompt_ids.len() > max_seq_len {
            return Err(CoreError::InvalidConfig(format!(
                "prompt length {} outside [1, {}]",
                prompt_ids.len(),
                max_seq_len
            ))
            .into());
        }
        for &tok in prompt_ids {
            if (tok as usize) >= self.config.vocab_size {
                return Err(CoreError::InvalidConfig(format!(
                    "token id {tok} exceeds vocab_size {}",
                    self.config.vocab_size
                ))
                .into());
            }
        }
        Ok(())
    }

    fn begin_prefill_chunk_inner(
        &self,
        s: &mut DecoderSessionState,
        prompt_ids: &[u32],
    ) -> Result<PrefillChunkState, GpuError> {
        self.validate_prompt(prompt_ids, s.max_seq_len)?;
        let seq_id = s.next_seq_id;
        s.next_seq_id += 1;

        let shared_blocks = if let Some((prefix_seq_id, reuse_blocks)) =
            s.prefix_cache.match_longest(prompt_ids, KV_PAGE_SIZE)
        {
            s.alloc.fork_prefix(prefix_seq_id, seq_id, reuse_blocks)?;
            reuse_blocks
        } else {
            0
        };

        let needed_blocks = prompt_ids.len().div_ceil(KV_PAGE_SIZE);
        let extra_blocks = needed_blocks.saturating_sub(shared_blocks);
        if extra_blocks > 0 {
            s.prefix_cache
                .evict_lru_for_pages(&mut s.alloc, extra_blocks);
        }

        let table = match s.alloc.allocate_for_seq(seq_id, prompt_ids.len()) {
            Ok(t) => t.to_vec(),
            Err(err) => {
                s.alloc.free_seq(seq_id);
                return Err(err.into());
            }
        };

        let cursor = shared_blocks * KV_PAGE_SIZE;
        Ok(PrefillChunkState {
            slot: DecodeActiveSlot {
                seq_id,
                prompt_ids: prompt_ids.to_vec(),
                cur_len: cursor,
                next_token_pending: None,
                block_table: table,
            },
            cursor,
        })
    }

    fn step_prefill_chunk_inner(
        &self,
        ctx: &GpuContext,
        s: &mut DecoderSessionState,
        state: &mut PrefillChunkState,
        chunk_tokens: usize,
        sample_mode: RowSampleMode,
    ) -> Result<Option<RowOutput>, GpuError> {
        let total_len = state.slot.prompt_ids.len();
        if state.cursor >= total_len {
            return Err(CoreError::InvalidConfig("prefill chunk already complete".into()).into());
        }
        let budget = chunk_tokens.max(1);
        let out = if state.cursor == 0 {
            let end = budget.min(total_len);
            let is_final = end == total_len;
            let res = self.run_prefill_step(
                ctx,
                s,
                PrefillStepRequest {
                    tokens: &state.slot.prompt_ids[..end],
                    block_table: &state.slot.block_table,
                    trailing_rows: 1,
                    emit_lm_head: is_final,
                    sample_modes: &[sample_mode],
                },
            )?;
            state.cursor = end;
            state.slot.cur_len = end;
            res.and_then(|mut rows| rows.pop())
        } else {
            let sub_limit = budget.min(s.max_decode_batch);
            let end = (state.cursor + sub_limit).min(total_len);
            let is_final = end == total_len;
            let res = self.run_prefill_paged_subchunk(
                ctx,
                s,
                PagedSubchunkRequest {
                    tokens: &state.slot.prompt_ids[state.cursor..end],
                    start_pos: state.cursor,
                    block_table: &state.slot.block_table,
                    emit_lm_head: is_final,
                    sample_mode,
                },
            )?;
            state.cursor = end;
            state.slot.cur_len = end;
            res
        };
        Ok(out)
    }

    fn begin_slot(
        &self,
        ctx: &GpuContext,
        s: &mut DecoderSessionState,
        prompt_ids: &[u32],
        use_gpu_argmax: bool,
    ) -> Result<(DecodeActiveSlot, RowOutput), GpuError> {
        let mut state = self.begin_prefill_chunk_inner(s, prompt_ids)?;
        let chunk_budget = prompt_ids.len().max(1);
        let mode = RowSampleMode::from_bool(use_gpu_argmax);
        loop {
            match self.step_prefill_chunk_inner(ctx, s, &mut state, chunk_budget, mode.clone()) {
                Ok(Some(out)) => return Ok((state.slot, out)),
                Ok(None) => continue,
                Err(err) => {
                    s.alloc.free_seq(state.slot.seq_id);
                    return Err(err);
                }
            }
        }
    }

    fn finish_slot(&self, s: &mut DecoderSessionState, slot: DecodeActiveSlot, save_prefix: bool) {
        if save_prefix {
            let prompt_blocks = slot.prompt_ids.len() / KV_PAGE_SIZE;
            if prompt_blocks > 0 {
                let new_prefix_id = s.next_seq_id;
                s.next_seq_id += 1;
                if s.alloc
                    .fork_prefix(slot.seq_id, new_prefix_id, prompt_blocks)
                    .is_ok()
                {
                    let saved_len = prompt_blocks * KV_PAGE_SIZE;
                    s.prefix_cache.insert_or_replace(
                        &mut s.alloc,
                        slot.prompt_ids[..saved_len].to_vec(),
                        new_prefix_id,
                        KV_PAGE_SIZE,
                    );
                }
            }
        }
        s.alloc.free_seq(slot.seq_id);
    }

    fn step_slots_decode_isolated(
        &self,
        ctx: &GpuContext,
        s: &mut DecoderSessionState,
        slots: &mut [DecodeActiveSlot],
        sample_modes: &[RowSampleMode],
    ) -> Result<BatchStepOutcome, GpuError> {
        if slots.len() != sample_modes.len() {
            return Err(CoreError::InvalidConfig(format!(
                "slot count {} != sample mode count {}",
                slots.len(),
                sample_modes.len()
            ))
            .into());
        }
        let mut healthy_indices = Vec::with_capacity(slots.len());
        let mut healthy_slots = Vec::with_capacity(slots.len());
        let mut healthy_modes = Vec::with_capacity(slots.len());
        let mut failed = Vec::new();

        for (idx, slot) in slots.iter_mut().enumerate() {
            if slot.next_token_pending.is_none() {
                s.alloc.free_seq(slot.seq_id);
                failed.push((
                    idx,
                    BatchSlotFailure::Fatal("missing pending token for decode slot".to_string()),
                ));
                continue;
            }
            let next_len = slot.cur_len + 1;
            if slot.cur_len >= s.max_seq_len {
                s.alloc.free_seq(slot.seq_id);
                failed.push((
                    idx,
                    BatchSlotFailure::Fatal(format!("slot exceeded max_seq_len {}", s.max_seq_len)),
                ));
                continue;
            }
            let needed_blocks = next_len.div_ceil(KV_PAGE_SIZE);
            if needed_blocks > slot.block_table.len() {
                let delta = needed_blocks - slot.block_table.len();
                s.prefix_cache.evict_lru_for_pages(&mut s.alloc, delta);
                if s.alloc.free_pages() < delta {
                    s.alloc.free_seq(slot.seq_id);
                    failed.push((
                        idx,
                        BatchSlotFailure::OutOfPages(format!(
                            "KV pool exhausted: need {delta} pages, {} free",
                            s.alloc.free_pages()
                        )),
                    ));
                    continue;
                }
                match s.alloc.allocate_for_seq(slot.seq_id, next_len) {
                    Ok(t) => slot.block_table = t.to_vec(),
                    Err(err) => {
                        s.alloc.free_seq(slot.seq_id);
                        failed.push((idx, BatchSlotFailure::OutOfPages(err.to_string())));
                        continue;
                    }
                }
            }
            if slot.cur_len / KV_PAGE_SIZE >= slot.block_table.len() {
                s.alloc.free_seq(slot.seq_id);
                failed.push((
                    idx,
                    BatchSlotFailure::Fatal("slot block table out of bounds".to_string()),
                ));
                continue;
            }
            healthy_indices.push(idx);
            healthy_slots.push(slot.clone());
            healthy_modes.push(sample_modes[idx].clone());
        }

        if healthy_slots.is_empty() {
            return Ok(BatchStepOutcome {
                outputs: Vec::new(),
                failed,
            });
        }

        let rows = self.dispatch_batched_decode_raw(ctx, s, &mut healthy_slots, &healthy_modes)?;
        let mut outputs = Vec::with_capacity(rows.len());
        for (idx, row_out) in healthy_indices.into_iter().zip(rows) {
            slots[idx].cur_len += 1;
            slots[idx].next_token_pending = None;
            outputs.push((idx, row_out));
        }
        Ok(BatchStepOutcome { outputs, failed })
    }

    fn run_prefill_step(
        &self,
        ctx: &GpuContext,
        session: &mut DecoderSessionState,
        req: PrefillStepRequest<'_>,
    ) -> Result<Option<Vec<RowOutput>>, GpuError> {
        let PrefillStepRequest {
            tokens,
            block_table,
            trailing_rows,
            emit_lm_head,
            sample_modes,
        } = req;
        let num_tokens_usize = tokens.len();
        let trailing = trailing_rows.clamp(1, num_tokens_usize.min(session.max_decode_batch));
        let positions: Vec<u32> = (0..num_tokens_usize).map(|i| i as u32).collect();
        let slots: Vec<u32> = (0..num_tokens_usize)
            .map(|p| {
                let phys_blk = block_table[p / KV_PAGE_SIZE];
                (phys_blk * KV_PAGE_SIZE + (p % KV_PAGE_SIZE)) as u32
            })
            .collect();
        let seq_idx = vec![0_u32; num_tokens_usize];
        let cu_seqlens = [0_u32, num_tokens_usize as u32];

        ctx.queue
            .write_buffer(&session.ids_buf, 0, bytemuck::cast_slice(tokens));
        ctx.queue
            .write_buffer(&session.pos_buf, 0, bytemuck::cast_slice(&positions));
        ctx.queue
            .write_buffer(&session.slot_mapping_buf, 0, bytemuck::cast_slice(&slots));
        ctx.queue
            .write_buffer(&session.seq_idx_buf, 0, bytemuck::cast_slice(&seq_idx));
        ctx.queue.write_buffer(
            &session.cu_seqlens_buf,
            0,
            bytemuck::cast_slice(&cu_seqlens),
        );

        self.write_common_uniforms(ctx, session, num_tokens_usize, trailing);
        ctx.queue.write_buffer(
            &session.attn_varlen_params,
            0,
            bytemuck::bytes_of(&AttentionParams {
                seq_len: num_tokens_usize as u32,
                hidden_size: self.config.hidden_size as u32,
                num_heads: self.config.num_attention_heads as u32,
                head_dim: (self.config.hidden_size / self.config.num_attention_heads) as u32,
                is_causal: 1,
                num_kv_heads: self.config.effective_kv_heads() as u32,
                kv_hidden: (self.config.effective_kv_heads()
                    * (self.config.hidden_size / self.config.num_attention_heads))
                    as u32,
                _pad2: 0,
            }),
        );

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dec-prefill"),
            });
        self.encode_transformer_stack(&mut encoder, session, num_tokens_usize, 1, true, false);

        if !emit_lm_head {
            ctx.queue.submit(Some(encoder.finish()));
            return Ok(None);
        }

        let row_bytes = (self.config.hidden_size * 4) as u64;
        let start_offset = ((num_tokens_usize - trailing) * self.config.hidden_size * 4) as u64;
        encoder.copy_buffer_to_buffer(
            &session.norm_buf,
            start_offset,
            &session.last_norm_buf,
            0,
            row_bytes * trailing as u64,
        );
        self.encode_lm_head_and_readback_selective(ctx, session, encoder, trailing, sample_modes)
            .map(Some)
    }

    fn run_prefill_paged_subchunk(
        &self,
        ctx: &GpuContext,
        session: &mut DecoderSessionState,
        req: PagedSubchunkRequest<'_>,
    ) -> Result<Option<RowOutput>, GpuError> {
        let PagedSubchunkRequest {
            tokens,
            start_pos,
            block_table,
            emit_lm_head,
            sample_mode,
        } = req;
        let sub_len = tokens.len();
        if sub_len == 0 || sub_len > session.max_decode_batch {
            return Err(CoreError::InvalidConfig(format!(
                "paged prefill subchunk len {sub_len} outside [1, {}]",
                session.max_decode_batch
            ))
            .into());
        }
        let mut positions = Vec::with_capacity(sub_len);
        let mut kv_slots = Vec::with_capacity(sub_len);
        let mut context_lens = Vec::with_capacity(sub_len);
        let mut bt_padded = vec![0_u32; sub_len * session.max_blocks];
        for i in 0..sub_len {
            let pos = start_pos + i;
            let phys_blk = block_table[pos / KV_PAGE_SIZE];
            positions.push(pos as u32);
            kv_slots.push((phys_blk * KV_PAGE_SIZE + (pos % KV_PAGE_SIZE)) as u32);
            context_lens.push((pos + 1) as u32);
            for (col, &pblk) in block_table.iter().enumerate() {
                bt_padded[i * session.max_blocks + col] = pblk as u32;
            }
        }

        ctx.queue
            .write_buffer(&session.ids_buf, 0, bytemuck::cast_slice(tokens));
        ctx.queue
            .write_buffer(&session.pos_buf, 0, bytemuck::cast_slice(&positions));
        ctx.queue.write_buffer(
            &session.slot_mapping_buf,
            0,
            bytemuck::cast_slice(&kv_slots),
        );
        ctx.queue.write_buffer(
            &session.block_table_buf,
            0,
            bytemuck::cast_slice(&bt_padded),
        );
        ctx.queue.write_buffer(
            &session.context_len_buf,
            0,
            bytemuck::cast_slice(&context_lens),
        );

        let heads = self.config.num_attention_heads as u32;
        let kv_heads = self.config.effective_kv_heads() as u32;
        let head_dim = (self.config.hidden_size / self.config.num_attention_heads) as u32;
        self.write_common_uniforms(ctx, session, sub_len, 1);
        ctx.queue.write_buffer(
            &session.attn_paged_params,
            0,
            bytemuck::bytes_of(&PagedAttentionParams {
                num_heads: heads,
                head_dim,
                max_blocks_per_seq: session.max_blocks as u32,
                page_size: KV_PAGE_SIZE as u32,
                num_kv_heads: kv_heads,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
        );

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dec-prefill-chunk"),
            });
        self.encode_transformer_stack(&mut encoder, session, sub_len, sub_len, false, false);

        if !emit_lm_head {
            ctx.queue.submit(Some(encoder.finish()));
            return Ok(None);
        }

        let row_bytes = (self.config.hidden_size * 4) as u64;
        let last_offset = ((sub_len - 1) * self.config.hidden_size * 4) as u64;
        encoder.copy_buffer_to_buffer(
            &session.norm_buf,
            last_offset,
            &session.last_norm_buf,
            0,
            row_bytes,
        );
        let mut rows =
            self.encode_lm_head_and_readback_selective(ctx, session, encoder, 1, &[sample_mode])?;
        Ok(rows.pop())
    }

    fn dispatch_batched_decode_raw(
        &self,
        ctx: &GpuContext,
        session: &mut DecoderSessionState,
        slots_data: &mut [DecodeActiveSlot],
        sample_modes: &[RowSampleMode],
    ) -> Result<Vec<RowOutput>, GpuError> {
        let batch_size = slots_data.len();
        let mut tokens = Vec::with_capacity(batch_size);
        let mut positions = Vec::with_capacity(batch_size);
        let mut kv_slots = Vec::with_capacity(batch_size);
        let mut context_lens = Vec::with_capacity(batch_size);
        let mut bt_padded = vec![0_u32; batch_size * session.max_blocks];

        for (b, slot) in slots_data.iter().enumerate() {
            let tok = slot
                .next_token_pending
                .ok_or_else(|| GpuError::from(CoreError::InvalidConfig("missing token".into())))?;
            let pos = slot.cur_len;
            let phys_blk = slot.block_table[pos / KV_PAGE_SIZE];
            tokens.push(tok);
            positions.push(pos as u32);
            kv_slots.push((phys_blk * KV_PAGE_SIZE + (pos % KV_PAGE_SIZE)) as u32);
            context_lens.push((pos + 1) as u32);
            for (col, &pblk) in slot.block_table.iter().enumerate() {
                bt_padded[b * session.max_blocks + col] = pblk as u32;
            }
        }

        ctx.queue
            .write_buffer(&session.ids_buf, 0, bytemuck::cast_slice(&tokens));
        ctx.queue
            .write_buffer(&session.pos_buf, 0, bytemuck::cast_slice(&positions));
        ctx.queue.write_buffer(
            &session.slot_mapping_buf,
            0,
            bytemuck::cast_slice(&kv_slots),
        );
        ctx.queue.write_buffer(
            &session.block_table_buf,
            0,
            bytemuck::cast_slice(&bt_padded),
        );
        ctx.queue.write_buffer(
            &session.context_len_buf,
            0,
            bytemuck::cast_slice(&context_lens),
        );

        let heads = self.config.num_attention_heads as u32;
        let kv_heads = self.config.effective_kv_heads() as u32;
        let head_dim = (self.config.hidden_size / self.config.num_attention_heads) as u32;

        self.write_common_uniforms(ctx, session, batch_size, batch_size);
        ctx.queue.write_buffer(
            &session.attn_paged_params,
            0,
            bytemuck::bytes_of(&PagedAttentionParams {
                num_heads: heads,
                head_dim,
                max_blocks_per_seq: session.max_blocks as u32,
                page_size: KV_PAGE_SIZE as u32,
                num_kv_heads: kv_heads,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
        );

        let max_ctx_in_batch = context_lens.iter().copied().max().unwrap_or(0) as usize;
        let use_splitk = self.kv_precision == KvCachePrecision::F32
            && session.splitk_splits > 1
            && max_ctx_in_batch >= session.splitk_min_ctx;
        if use_splitk {
            ctx.queue.write_buffer(
                &session.attn_splitk_params,
                0,
                bytemuck::bytes_of(&PagedAttentionParams {
                    num_heads: heads,
                    head_dim,
                    max_blocks_per_seq: session.max_blocks as u32,
                    page_size: KV_PAGE_SIZE as u32,
                    num_kv_heads: kv_heads,
                    _pad0: session.splitk_splits,
                    _pad1: 0,
                    _pad2: 0,
                }),
            );
        }

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dec-batch-step"),
            });
        self.encode_transformer_stack(
            &mut encoder,
            session,
            batch_size,
            batch_size,
            false,
            use_splitk,
        );

        let batch_hidden_bytes = (batch_size * self.config.hidden_size * 4) as u64;
        encoder.copy_buffer_to_buffer(
            &session.norm_buf,
            0,
            &session.last_norm_buf,
            0,
            batch_hidden_bytes,
        );
        self.encode_lm_head_and_readback_selective(ctx, session, encoder, batch_size, sample_modes)
    }

    fn write_common_uniforms(
        &self,
        ctx: &GpuContext,
        session: &DecoderSessionState,
        num_tokens_usize: usize,
        lm_rows_usize: usize,
    ) {
        let num_tokens = num_tokens_usize as u32;
        let lm_rows = lm_rows_usize as u32;
        let hidden = self.config.hidden_size as u32;
        let inter = self.config.intermediate_size as u32;
        let vocab = self.config.vocab_size as u32;
        let heads = self.config.num_attention_heads as u32;
        let kv_heads = self.config.effective_kv_heads() as u32;
        let head_dim = hidden / heads;
        let kv_hidden = kv_heads * head_dim;
        let qkv_hidden = hidden + 2 * kv_hidden;
        ctx.queue.write_buffer(
            &session.emb_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: num_tokens,
                b: hidden,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        ctx.queue.write_buffer(
            &session.ln_params,
            0,
            bytemuck::bytes_of(&LayerNormParams {
                rows: num_tokens,
                cols: hidden,
                eps: self.config.norm_eps,
                _pad: 0,
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_qkv_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: qkv_hidden,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(qkv_hidden, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_hh_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: hidden,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(hidden, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_hi_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: inter,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(inter, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_ih_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: num_tokens,
                n: hidden,
                k: inter,
                n_pairs: self.precision.matmul_n_pairs(hidden, inter),
            }),
        );
        ctx.queue.write_buffer(
            &session.mm_hv_params,
            0,
            bytemuck::bytes_of(&MatmulParams {
                m: lm_rows,
                n: vocab,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(vocab, hidden),
            }),
        );
        ctx.queue.write_buffer(
            &session.rope_params,
            0,
            bytemuck::bytes_of(&RopeParams {
                seq_len: num_tokens,
                hidden_size: hidden,
                head_dim,
                base_theta: self.config.rope_theta,
                kv_hidden,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
        );
        ctx.queue.write_buffer(
            &session.reshape_params,
            0,
            bytemuck::bytes_of(&ReshapeAndCacheParams {
                num_tokens,
                num_kv_heads: kv_heads,
                head_dim,
                page_size: KV_PAGE_SIZE as u32,
            }),
        );
        ctx.queue.write_buffer(
            &session.swiglu_params,
            0,
            bytemuck::bytes_of(&U32PairParams {
                a: num_tokens * inter,
                b: 0,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        ctx.queue.write_buffer(
            &session.argmax_params,
            0,
            bytemuck::bytes_of(&ArgmaxParams {
                rows: lm_rows,
                cols: vocab,
                _pad0: 0,
                _pad1: 0,
            }),
        );
    }

    fn encode_transformer_stack(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        session: &DecoderSessionState,
        num_tokens_usize: usize,
        batch_size_usize: usize,
        is_prefill: bool,
        use_splitk: bool,
    ) {
        let num_tokens = num_tokens_usize as u32;
        let batch_size = batch_size_usize as u32;
        let hidden = self.config.hidden_size as u32;
        let inter = self.config.intermediate_size as u32;
        let heads = self.config.num_attention_heads as u32;
        let kv_heads = self.config.effective_kv_heads() as u32;
        let head_dim = hidden / heads;
        let kv_hidden = kv_heads * head_dim;
        let qkv_hidden = hidden + 2 * kv_hidden;

        let wg_emb = [hidden.div_ceil(WG_64), num_tokens, 1];
        let wg_i = [(num_tokens * inter).div_ceil(WG_64).min(MAX_WG_1D), 1, 1];
        let wg_split_rope = [(hidden / 2).div_ceil(WG_64), num_tokens, 1];
        let reshape_items = match self.kv_precision {
            KvCachePrecision::F32 => num_tokens * kv_hidden,
            KvCachePrecision::F16 => num_tokens * kv_heads * (head_dim / 2),
        };
        let wg_reshape = [reshape_items.div_ceil(WG_64), 1, 1];
        let wg_mm_qkv = self.precision.matmul_workgroups(qkv_hidden, num_tokens);
        let wg_mm_hh = self.precision.matmul_workgroups(hidden, num_tokens);
        let wg_mm_hi = self.precision.matmul_workgroups(inter, num_tokens);
        let wg_mm_ih = self.precision.matmul_workgroups(hidden, num_tokens);

        self.kernels
            .embed_lookup
            .encode_bound(encoder, "dec-embed", &session.embed_bg, wg_emb);
        self.kernels.rms_norm.encode_bound(
            encoder,
            "dec-init-norm",
            &session.init_norm_bg,
            [num_tokens, 1, 1],
        );

        for bgs in &session.layer_bgs {
            self.kernels
                .matmul_bias
                .encode_bound(encoder, "dec-qkv", &bgs.qkv, wg_mm_qkv);
            self.kernels.split_qkv_rope.encode_bound(
                encoder,
                "dec-split-qkv-rope",
                &bgs.split_qkv_rope,
                wg_split_rope,
            );
            self.kernels.reshape_and_cache.encode_bound(
                encoder,
                "dec-reshape-cache",
                &bgs.reshape_and_cache,
                wg_reshape,
            );
            if is_prefill {
                self.kernels.attention_varlen.encode_bound(
                    encoder,
                    "dec-attn-varlen",
                    &bgs.attn_varlen,
                    varlen_attention_workgroups(self.kernels.use_fa2_d64, num_tokens, heads),
                );
            } else if use_splitk
                && let (Some(sk_k), Some(sk_r), Some(sk_bg), Some(skr_bg)) = (
                    self.kernels.attention_paged_splitk.as_ref(),
                    self.kernels.attention_paged_splitk_reduce.as_ref(),
                    bgs.attn_splitk.as_ref(),
                    bgs.attn_splitk_reduce.as_ref(),
                )
            {
                sk_k.encode_bound(
                    encoder,
                    "dec-attn-splitk",
                    sk_bg,
                    [batch_size, heads, session.splitk_splits],
                );
                sk_r.encode_bound(
                    encoder,
                    "dec-attn-splitk-reduce",
                    skr_bg,
                    [batch_size, heads, 1],
                );
            } else {
                self.kernels.attention_paged.encode_bound(
                    encoder,
                    "dec-attn-paged",
                    &bgs.attn_paged,
                    [batch_size, heads, 1],
                );
            }
            self.kernels
                .matmul_bias
                .encode_bound(encoder, "dec-attn-o", &bgs.attn_o, wg_mm_hh);
            self.kernels.residual_rms_norm_fused.encode_bound(
                encoder,
                "dec-attn-res-ffn-norm",
                &bgs.attn_res_ffn_norm,
                [num_tokens, 1, 1],
            );
            self.kernels
                .matmul_bias
                .encode_bound(encoder, "dec-ffn-gate", &bgs.ffn_gate, wg_mm_hi);
            self.kernels
                .matmul_bias
                .encode_bound(encoder, "dec-ffn-up", &bgs.ffn_up, wg_mm_hi);
            self.kernels
                .swiglu
                .encode_bound(encoder, "dec-swiglu", &bgs.ffn_swiglu, wg_i);
            self.kernels
                .matmul_bias
                .encode_bound(encoder, "dec-ffn-down", &bgs.ffn_down, wg_mm_ih);
            self.kernels.residual_rms_norm_fused.encode_bound(
                encoder,
                "dec-ffn-res-next-norm",
                &bgs.ffn_res_next_norm,
                [num_tokens, 1, 1],
            );
        }
    }

    fn encode_lm_head_and_readback_selective(
        &self,
        ctx: &GpuContext,
        session: &DecoderSessionState,
        mut encoder: wgpu::CommandEncoder,
        lm_rows: usize,
        sample_modes: &[RowSampleMode],
    ) -> Result<Vec<RowOutput>, GpuError> {
        if sample_modes.len() != lm_rows {
            return Err(CoreError::InvalidConfig(format!(
                "sample mode len {} != lm_rows {lm_rows}",
                sample_modes.len()
            ))
            .into());
        }
        let vocab = self.config.vocab_size as u32;
        let wg_mm_hv = self.precision.matmul_workgroups(vocab, lm_rows as u32);
        self.kernels.matmul_bias.encode_bound(
            &mut encoder,
            "dec-lm-head",
            &session.lm_head_bg,
            wg_mm_hv,
        );
        let any_argmax = sample_modes
            .iter()
            .any(|m| matches!(m, RowSampleMode::Argmax));
        let any_gumbel = sample_modes
            .iter()
            .any(|m| matches!(m, RowSampleMode::GumbelTemp { .. }));
        let any_masked = sample_modes
            .iter()
            .any(|m| matches!(m, RowSampleMode::Masked { .. }));
        let any_device_id = any_argmax || any_gumbel || any_masked;

        if any_argmax {
            self.kernels.argmax_vocab.encode_bound(
                &mut encoder,
                "dec-argmax",
                &session.argmax_bg,
                [lm_rows as u32, 1, 1],
            );
        }
        if any_gumbel {
            let cfgs: Vec<RowSampleConfig> = sample_modes
                .iter()
                .map(|m| match *m {
                    RowSampleMode::GumbelTemp {
                        inv_temp,
                        seed,
                        step,
                    } => RowSampleConfig {
                        seed,
                        step,
                        inv_temp,
                        enabled: 1,
                    },
                    RowSampleMode::Argmax
                    | RowSampleMode::Masked { .. }
                    | RowSampleMode::HostLogits => RowSampleConfig {
                        seed: 0,
                        step: 0,
                        inv_temp: 1.0,
                        enabled: 0,
                    },
                })
                .collect();
            ctx.queue.write_buffer(
                &session.sample_row_configs_buf,
                0,
                bytemuck::cast_slice(&cfgs),
            );
            self.kernels.sample_gumbel.encode_bound(
                &mut encoder,
                "dec-sample-gumbel",
                &session.sample_gumbel_bg,
                [lm_rows as u32, 1, 1],
            );
        }
        if any_masked {
            let bw = session.vocab_bitset_words;
            ctx.queue.write_buffer(
                &session.sample_masked_params,
                0,
                bytemuck::bytes_of(&SampleMaskedParams {
                    rows: lm_rows as u32,
                    cols: vocab,
                    bitset_words: bw as u32,
                    _pad0: 0,
                }),
            );
            let mut m_cfgs = Vec::with_capacity(lm_rows);
            for (row, mode) in sample_modes.iter().enumerate() {
                if let RowSampleMode::Masked {
                    allow_bits,
                    seen_bits,
                    inv_temp,
                    rep_penalty,
                    seed,
                    step,
                } = mode
                {
                    let mut flags = 8_u32;
                    if let Some(ab) = allow_bits {
                        if ab.len() != bw {
                            return Err(CoreError::InvalidConfig(format!(
                                "allow_bits len {} != expected {bw}",
                                ab.len()
                            ))
                            .into());
                        }
                        ctx.queue.write_buffer(
                            &session.sample_allow_buf,
                            (row * bw * 4) as u64,
                            bytemuck::cast_slice(ab),
                        );
                        flags |= 1;
                    }
                    if let Some(sb) = seen_bits {
                        if sb.len() != bw {
                            return Err(CoreError::InvalidConfig(format!(
                                "seen_bits len {} != expected {bw}",
                                sb.len()
                            ))
                            .into());
                        }
                        if *rep_penalty > 1.0 {
                            ctx.queue.write_buffer(
                                &session.sample_seen_buf,
                                (row * bw * 4) as u64,
                                bytemuck::cast_slice(sb),
                            );
                            flags |= 2;
                        }
                    }
                    let eff_inv_temp = match inv_temp {
                        Some(t) => {
                            flags |= 4;
                            *t
                        }
                        None => 1.0,
                    };
                    m_cfgs.push(RowMaskedConfig {
                        seed: *seed,
                        step: *step,
                        inv_temp: eff_inv_temp,
                        rep_penalty: *rep_penalty,
                        flags,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    });
                } else {
                    m_cfgs.push(RowMaskedConfig {
                        seed: 0,
                        step: 0,
                        inv_temp: 1.0,
                        rep_penalty: 1.0,
                        flags: 0,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    });
                }
            }
            ctx.queue.write_buffer(
                &session.sample_masked_cfg_buf,
                0,
                bytemuck::cast_slice(&m_cfgs),
            );
            self.kernels.sample_masked.encode_bound(
                &mut encoder,
                "dec-sample-masked",
                &session.sample_masked_bg,
                [lm_rows as u32, 1, 1],
            );
        }
        if any_device_id {
            let bytes = (lm_rows * 4) as u64;
            encoder.copy_buffer_to_buffer(
                &session.argmax_ids_buf,
                0,
                &session.argmax_staging,
                0,
                bytes,
            );
        }

        let row_bytes = (self.config.vocab_size * 4) as u64;
        let host_rows: Vec<usize> = sample_modes
            .iter()
            .enumerate()
            .filter_map(|(idx, m)| matches!(m, RowSampleMode::HostLogits).then_some(idx))
            .collect();

        if host_rows.len() == lm_rows {
            encoder.copy_buffer_to_buffer(
                &session.logits_buf,
                0,
                &session.logits_staging,
                0,
                lm_rows as u64 * row_bytes,
            );
        } else {
            for (packed_idx, &row) in host_rows.iter().enumerate() {
                encoder.copy_buffer_to_buffer(
                    &session.logits_buf,
                    row as u64 * row_bytes,
                    &session.logits_staging,
                    packed_idx as u64 * row_bytes,
                    row_bytes,
                );
            }
        }

        ctx.queue.submit(Some(encoder.finish()));

        let device_ids = if any_device_id {
            buffer::map_readback_u32_range(ctx, &session.argmax_staging, (lm_rows * 4) as u64)?
        } else {
            Vec::new()
        };
        let packed_logits = if host_rows.is_empty() {
            Vec::new()
        } else {
            buffer::map_readback_f32_range(
                ctx,
                &session.logits_staging,
                host_rows.len() as u64 * row_bytes,
            )?
        };

        let mut packed_cursor = 0usize;
        let mut out = Vec::with_capacity(lm_rows);
        for (row, mode) in sample_modes.iter().enumerate() {
            match mode {
                RowSampleMode::Argmax
                | RowSampleMode::GumbelTemp { .. }
                | RowSampleMode::Masked { .. } => {
                    out.push(RowOutput::Argmax(device_ids[row]));
                }
                RowSampleMode::HostLogits => {
                    let start = packed_cursor * self.config.vocab_size;
                    let end = start + self.config.vocab_size;
                    out.push(RowOutput::Logits(packed_logits[start..end].to_vec()));
                    packed_cursor += 1;
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests;

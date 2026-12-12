use std::sync::Arc;

use embedroute_core::{CoreError, SamplingParams};

use crate::{GpuCausalDecoder, GpuContext, GpuError};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    pub proposed_draft_tokens: usize,
    pub accepted_draft_tokens: usize,
    pub target_passes: usize,
}

pub struct SpeculativeDecoder {
    draft_ctx: Arc<GpuContext>,
    draft: Arc<GpuCausalDecoder>,
    target_ctx: Arc<GpuContext>,
    target: Arc<GpuCausalDecoder>,
    draft_k: usize,
}

impl SpeculativeDecoder {
    pub fn new(
        draft_ctx: Arc<GpuContext>,
        draft: Arc<GpuCausalDecoder>,
        target_ctx: Arc<GpuContext>,
        target: Arc<GpuCausalDecoder>,
        draft_k: usize,
    ) -> Result<Self, GpuError> {
        if draft.config().vocab_size != target.config().vocab_size {
            return Err(CoreError::InvalidConfig(format!(
                "draft vocab {} differs from target vocab {}",
                draft.config().vocab_size,
                target.config().vocab_size
            ))
            .into());
        }
        let cap = target.max_decode_batch()?.saturating_sub(1).max(1);
        Ok(Self {
            draft_ctx,
            draft,
            target_ctx,
            target,
            draft_k: draft_k.clamp(1, cap),
        })
    }

    pub fn generate(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: Option<u32>,
    ) -> Result<(Vec<u32>, SpeculativeStats), GpuError> {
        let mut stats = SpeculativeStats::default();
        if prompt_ids.is_empty() {
            return Err(CoreError::InvalidConfig("prompt_ids cannot be empty".into()).into());
        }
        let max_ctx = self
            .target
            .max_context_len()?
            .min(self.draft.max_context_len()?);
        if prompt_ids.len() >= max_ctx {
            return Ok((Vec::new(), stats));
        }

        let mut seq = prompt_ids.to_vec();
        let mut generated = Vec::new();

        while generated.len() < max_tokens && seq.len() < max_ctx {
            let remaining = max_tokens - generated.len();
            let room = max_ctx - seq.len();
            let k = self
                .draft_k
                .min(remaining)
                .min(room.saturating_sub(1).max(1));

            let draft_tokens = self.draft.generate(
                &self.draft_ctx,
                &seq,
                SamplingParams {
                    max_tokens: k,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: 1,
                },
                eos_token_id,
            )?;

            let mut verify_seq = Vec::with_capacity(seq.len() + draft_tokens.len());
            verify_seq.extend_from_slice(&seq);
            verify_seq.extend_from_slice(&draft_tokens);
            let verify_count = draft_tokens.len() + 1;

            stats.target_passes += 1;
            let target_preds = self.target.verify_trailing_argmax_gpu(
                &self.target_ctx,
                &verify_seq,
                verify_count,
            )?;

            stats.proposed_draft_tokens += draft_tokens.len();
            let mut all_accepted = true;
            for (i, &d_tok) in draft_tokens.iter().enumerate() {
                let t_tok = target_preds[i];
                if Some(t_tok) == eos_token_id || seq.len() >= max_ctx {
                    return Ok((generated, stats));
                }
                generated.push(t_tok);
                seq.push(t_tok);
                if t_tok == d_tok {
                    stats.accepted_draft_tokens += 1;
                } else {
                    all_accepted = false;
                    break;
                }
                if generated.len() >= max_tokens || seq.len() >= max_ctx {
                    return Ok((generated, stats));
                }
            }

            if all_accepted && generated.len() < max_tokens && seq.len() < max_ctx {
                let bonus = target_preds[draft_tokens.len()];
                if Some(bonus) == eos_token_id {
                    break;
                }
                generated.push(bonus);
                seq.push(bonus);
            }
        }

        Ok((generated, stats))
    }
}

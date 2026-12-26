use embedroute_core::{JsonMaskState, SamplingParams, sample_next_token_with_history};

#[derive(Debug, Clone)]
pub enum RowSampleMode {
    Argmax,
    GumbelTemp {
        inv_temp: f32,
        seed: u32,
        step: u32,
    },
    Masked {
        allow_bits: Option<Vec<u32>>,
        seen_bits: Option<Vec<u32>>,
        inv_temp: Option<f32>,
        rep_penalty: f32,
        seed: u32,
        step: u32,
    },
    HostLogits,
}

impl RowSampleMode {
    pub(super) fn from_bool(use_argmax: bool) -> Self {
        if use_argmax {
            Self::Argmax
        } else {
            Self::HostLogits
        }
    }
}

#[derive(Debug, Clone)]
pub enum RowOutput {
    Argmax(u32),
    Logits(Vec<f32>),
}

#[derive(Debug, Clone)]
pub enum BatchSlotFailure {
    OutOfPages(String),
    Fatal(String),
}

impl BatchSlotFailure {
    pub fn message(&self) -> &str {
        match self {
            Self::OutOfPages(msg) | Self::Fatal(msg) => msg,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct KvPoolStats {
    pub used_pages: usize,
    pub total_pages: usize,
    pub cached_prefixes: usize,
}

#[derive(Debug)]
pub struct BatchStepOutcome {
    pub outputs: Vec<(usize, RowOutput)>,
    pub failed: Vec<(usize, BatchSlotFailure)>,
}

#[derive(Debug, Clone)]
pub struct PrefillChunkState {
    pub slot: DecodeActiveSlot,
    pub cursor: usize,
}

#[derive(Debug, Clone)]
pub struct DecodeActiveSlot {
    pub seq_id: u64,
    pub prompt_ids: Vec<u32>,
    pub cur_len: usize,
    pub next_token_pending: Option<u32>,
    pub block_table: Vec<usize>,
}

pub(super) fn pick_next_token(
    out: &RowOutput,
    sampling: SamplingParams,
    seen_tokens: &[u32],
    step: usize,
    eos_token_id: Option<u32>,
    vocab_pieces: Option<&[String]>,
    json_mask: Option<&mut JsonMaskState>,
) -> u32 {
    match out {
        RowOutput::Argmax(id) => *id,
        RowOutput::Logits(row_logits) => {
            if let (Some(mask), Some(pieces)) = (json_mask, vocab_pieces) {
                let tok = mask.select_next_token(row_logits, pieces, eos_token_id, sampling, step);
                if Some(tok) != eos_token_id
                    && let Some(piece) = pieces.get(tok as usize)
                {
                    mask.feed_str(piece);
                }
                tok
            } else {
                sample_next_token_with_history(row_logits, sampling, seen_tokens, step)
            }
        }
    }
}

pub mod bert;
pub mod buffer;
pub mod context;
pub mod decoder;
pub mod dispatch;
pub mod error;
pub mod kernels;
pub mod modernbert;
pub mod nomic;
pub mod pipeline;
pub mod speculative;
pub mod vit;

pub use bert::{GpuBertModel, WeightPrecision};
pub use context::{AdapterInfoSummary, GpuContext};
pub use decoder::{
    BatchSlotFailure, BatchStepOutcome, DEFAULT_PREFILL_CHUNK_TOKENS, DecodeActiveSlot,
    GpuCausalDecoder, KvPoolStats, PrefillChunkState, RowOutput, RowSampleMode,
};
pub use error::GpuError;
pub use kernels::argmax::{
    RowMaskedConfig, RowSampleConfig, SampleMaskedParams, SampleMaskedRequest, argmax_vocab_gpu,
    sample_gumbel_gpu, sample_masked_gpu,
};
pub use kernels::attention::{
    attention_gpu, attention_gqa_with_causal_gpu, attention_with_causal_gpu,
};
pub use kernels::cosine::{GpuCosineScorer, cosine_scores_gpu};
pub use kernels::gelu::gelu_gpu;
pub use kernels::layer_norm::{
    layer_norm_gpu, residual_layer_norm_gpu, residual_rms_norm_fused_gpu, residual_rms_norm_gpu,
    rms_norm_gpu,
};
pub use kernels::matmul::{
    matmul_bias_f16_gpu, matmul_bias_gpu, matmul_bias_hw_f16_gpu, matmul_bias_i4_gpu,
    matmul_bias_i8_gpu, matmul_bias_q4_k_gpu, matmul_gpu,
};
pub use kernels::maxsim::maxsim_gpu;
pub use kernels::paged_attention::{
    attention_paged_f16_gpu, attention_paged_gpu, attention_paged_gqa_gpu,
    attention_paged_splitk_gpu, reshape_and_cache_f16_gpu, reshape_and_cache_gpu,
};
pub use kernels::rope::rope_gpu;
pub use kernels::softmax::softmax_gpu;
pub use kernels::swiglu::swiglu_gpu;
pub use kernels::vec_add::vec_add_gpu;
pub use modernbert::GpuModernBertModel;
pub use nomic::GpuNomicModel;
pub use pipeline::{PipelineCausalDecoder, PipelineShard};
pub use speculative::{SpeculativeDecoder, SpeculativeStats};
pub use vit::GpuVitModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuMemoryBreakdown {
    pub weight_bytes: usize,
    pub scratch_bytes: u64,
    pub kv_cache_bytes: u64,
}

impl GpuMemoryBreakdown {
    pub fn peak_vram_estimate_bytes(&self) -> u64 {
        (self.weight_bytes as u64)
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.kv_cache_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::GpuMemoryBreakdown;

    #[test]
    fn peak_vram_estimate_sums_and_saturates() {
        let breakdown = GpuMemoryBreakdown {
            weight_bytes: 1024,
            scratch_bytes: 2048,
            kv_cache_bytes: 512,
        };
        assert_eq!(breakdown.peak_vram_estimate_bytes(), 3584);

        let overflowing = GpuMemoryBreakdown {
            weight_bytes: usize::MAX,
            scratch_bytes: u64::MAX,
            kv_cache_bytes: 1,
        };
        assert_eq!(overflowing.peak_vram_estimate_bytes(), u64::MAX);
    }
}

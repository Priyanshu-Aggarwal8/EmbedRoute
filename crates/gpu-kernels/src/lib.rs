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
pub use decoder::{DecodeActiveSlot, GpuCausalDecoder};
pub use error::GpuError;
pub use kernels::argmax::argmax_vocab_gpu;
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

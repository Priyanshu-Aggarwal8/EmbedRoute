pub mod bert;
pub mod config;
pub mod error;
pub mod gguf;
pub mod json_mask;
pub mod modernbert;
pub mod nomic;
pub mod ops;
pub mod paged_kv;
pub mod tensor;
pub mod tokenizer;
pub mod vit;

pub use bert::{BertConfig, BertLayerWeights, BertWeights, PoolingStrategy, RerankHead, pool_cpu};
pub use config::{ModelConfig, ModelWeights};
pub use error::CoreError;
pub use gguf::{
    GgmlType, GgufFile, is_gguf_bytes, load_modernbert_from_gguf_bytes,
    load_modernbert_from_gguf_file, pack_q4_k_matrix_row_major,
};
pub use json_mask::JsonMaskState;
pub use modernbert::{
    ModernBertConfig, ModernBertLayerWeights, ModernBertWeights, SamplingParams, sample_next_token,
    sample_next_token_with_history,
};
pub use nomic::{NomicConfig, NomicLayerWeights, NomicWeights};
pub use ops::{
    I4_GROUP_SIZE, add_bias_cpu, argmax_vocab_cpu, f16_bits_to_f32, f32_to_f16_bits, gelu_cpu,
    l2_normalize_cpu, layer_norm_cpu, matmul_bias_cpu, matmul_bias_f16_cpu, matmul_bias_i4_cpu,
    matmul_bias_i8_cpu, matmul_bias_q4_k_cpu, matmul_cpu, max_abs_diff, maxsim_cpu,
    multi_head_attention_cpu, multi_head_attention_with_causal_cpu, pack_f16_matrix_row_major,
    pack_i4_matrix_row_major, pack_i8_matrix_row_major, residual_rms_norm_fused_cpu, rms_norm_cpu,
    rope_cpu, rope_with_offset_cpu, softmax_cpu, swiglu_cpu, transpose_2d_cpu, vec_add_cpu,
};
pub use paged_kv::{
    KV_PAGE_SIZE, KvCachePrecision, PagedBlockAllocator, PrefixCache, PrefixCacheEntry,
    paged_attention_cpu, paged_attention_gqa_cpu, reshape_and_cache_cpu,
};
pub use tensor::{Tensor, TensorShape};
pub use tokenizer::{
    AnyTokenizer, BpeTokenizer, TokenBatch, Tokenizer, UnigramTokenizer, WordPieceTokenizer,
};
pub use vit::{VitConfig, VitLayerWeights, VitWeights, extract_patches_im2col_cpu};

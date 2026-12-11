pub mod error;
pub mod ops;
pub mod tensor;

pub use error::CoreError;
pub use ops::{gelu_cpu, layer_norm_cpu, matmul_cpu, max_abs_diff, softmax_cpu, vec_add_cpu};
pub use tensor::{Tensor, TensorShape};

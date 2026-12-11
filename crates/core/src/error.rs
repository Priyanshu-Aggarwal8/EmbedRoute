use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("shape mismatch: expected {expected} elements for shape {shape:?}, got {actual}")]
    ShapeDataMismatch {
        shape: Vec<usize>,
        expected: usize,
        actual: usize,
    },
    #[error("empty tensor shape is not supported")]
    EmptyShape,
    #[error("zero-sized dimension at axis {axis} in shape {shape:?}")]
    ZeroDimension { axis: usize, shape: Vec<usize> },
    #[error("length mismatch: left has {left} elements, right has {right}")]
    LengthMismatch { left: usize, right: usize },
    #[error("rank mismatch: expected {expected}D tensor, got {actual}D")]
    RankMismatch { expected: usize, actual: usize },
    #[error("matmul inner dimension mismatch: left k={left_k}, right k={right_k}")]
    MatmulDimMismatch { left_k: usize, right_k: usize },
    #[error("parameter length mismatch: expected {expected}, got {actual}")]
    ParamLengthMismatch { expected: usize, actual: usize },
    #[error("invalid bert config: {0}")]
    InvalidConfig(String),
    #[error("missing or invalid tensor '{name}': {reason}")]
    WeightLoad { name: String, reason: String },
    #[error("safetensors parse error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

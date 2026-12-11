use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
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
}

use serde::{Deserialize, Serialize};

use crate::CoreError;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorShape {
    dims: Vec<usize>,
}

impl TensorShape {
    pub fn new(dims: Vec<usize>) -> Result<Self, CoreError> {
        if dims.is_empty() {
            return Err(CoreError::EmptyShape);
        }
        for (axis, &dim) in dims.iter().enumerate() {
            if dim == 0 {
                return Err(CoreError::ZeroDimension { axis, shape: dims });
            }
        }
        Ok(Self { dims })
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: TensorShape,
}

impl Tensor {
    pub fn new(data: Vec<f32>, shape: TensorShape) -> Result<Self, CoreError> {
        let expected = shape.numel();
        if data.len() != expected {
            return Err(CoreError::ShapeDataMismatch {
                shape: shape.dims().to_vec(),
                expected,
                actual: data.len(),
            });
        }
        Ok(Self { data, shape })
    }

    pub fn zeros(shape: TensorShape) -> Self {
        let data = vec![0.0_f32; shape.numel()];
        Self { data, shape }
    }

    pub fn from_slice(data: &[f32], dims: Vec<usize>) -> Result<Self, CoreError> {
        let shape = TensorShape::new(dims)?;
        Self::new(data.to_vec(), shape)
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }

    pub fn shape(&self) -> &TensorShape {
        &self.shape
    }

    pub fn dims_1d(&self) -> Result<usize, CoreError> {
        let dims = self.shape.dims();
        if dims.len() != 1 {
            return Err(CoreError::RankMismatch {
                expected: 1,
                actual: dims.len(),
            });
        }
        Ok(dims[0])
    }

    pub fn dims_2d(&self) -> Result<(usize, usize), CoreError> {
        let dims = self.shape.dims();
        if dims.len() != 2 {
            return Err(CoreError::RankMismatch {
                expected: 2,
                actual: dims.len(),
            });
        }
        Ok((dims[0], dims[1]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_and_zero_shapes() {
        assert!(matches!(
            TensorShape::new(vec![]),
            Err(CoreError::EmptyShape)
        ));
        assert!(matches!(
            TensorShape::new(vec![2, 0]),
            Err(CoreError::ZeroDimension { axis: 1, .. })
        ));
    }

    #[test]
    fn validates_data_length_against_shape() {
        let shape = TensorShape::new(vec![2, 3]).unwrap();
        let err = Tensor::new(vec![1.0; 5], shape).unwrap_err();
        assert!(matches!(
            err,
            CoreError::ShapeDataMismatch {
                expected: 6,
                actual: 5,
                ..
            }
        ));
    }
}

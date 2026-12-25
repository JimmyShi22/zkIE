//! Mapping of source MLE coordinates to tensor axes.
use crate::pcs::whir::Scalar;

/// Maps source MLE coordinates into tensor coordinates for a complete,
/// unmasked broadcast. Masked or padded valid regions must be constrained by
/// the enclosing relation; dropping coordinates alone does not prove a mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxisMap {
    tensor_variables: usize,
    source_to_tensor: Vec<usize>,
    fixed_zero_variables: usize,
}
impl AxisMap {
    pub fn new(
        tensor_variables: usize,
        source_to_tensor: Vec<usize>,
    ) -> Result<Self, &'static str> {
        if tensor_variables > crate::protocols::shape::MAX_VARIABLES
            || source_to_tensor.len() > tensor_variables
        {
            return Err("broadcast dimensions");
        }
        let mut seen = vec![false; tensor_variables];
        for &axis in &source_to_tensor {
            if axis >= tensor_variables || seen[axis] {
                return Err("broadcast axis mapping");
            }
            seen[axis] = true;
        }
        Ok(Self {
            tensor_variables,
            source_to_tensor,
            fixed_zero_variables: 0,
        })
    }
    /// Additional backend-only padding coordinates are fixed at zero.
    pub fn with_fixed_zeros(mut self, count: usize) -> Result<Self, &'static str> {
        if self
            .source_to_tensor
            .len()
            .checked_add(count)
            .ok_or("broadcast dimensions")?
            > crate::protocols::shape::MAX_VARIABLES
        {
            return Err("broadcast dimensions");
        }
        self.fixed_zero_variables = count;
        Ok(self)
    }
    pub fn fixed_zero_variables(&self) -> usize {
        self.fixed_zero_variables
    }
    pub fn source_variables(&self) -> usize {
        self.source_to_tensor.len() + self.fixed_zero_variables
    }
    pub fn tensor_variables(&self) -> usize {
        self.tensor_variables
    }
    pub fn axes(&self) -> &[usize] {
        &self.source_to_tensor
    }
    pub fn source_point(&self, tensor_point: &[Scalar]) -> Result<Vec<Scalar>, &'static str> {
        if tensor_point.len() != self.tensor_variables {
            return Err("broadcast point shape");
        }
        let mut point: Vec<_> = self
            .source_to_tensor
            .iter()
            .map(|&axis| tensor_point[axis])
            .collect();
        point.resize(self.source_variables(), Scalar::new(0));
        Ok(point)
    }
}

#[cfg(test)]
mod axis_map_tests {
    use super::*;
    #[test]
    fn maps_rows_columns_and_permuted_bits() {
        let p: Vec<_> = (1..=5).map(Scalar::new).collect();
        assert_eq!(
            AxisMap::new(5, vec![3, 4])
                .unwrap()
                .source_point(&p)
                .unwrap(),
            vec![p[3], p[4]]
        );
        assert_eq!(
            AxisMap::new(5, vec![0, 1, 2])
                .unwrap()
                .source_point(&p)
                .unwrap(),
            vec![p[0], p[1], p[2]]
        );
        assert_eq!(
            AxisMap::new(5, vec![4, 0, 2])
                .unwrap()
                .source_point(&p)
                .unwrap(),
            vec![p[4], p[0], p[2]]
        );
        assert!(AxisMap::new(5, vec![1, 1]).is_err());
        assert!(AxisMap::new(5, vec![5]).is_err());
        assert!(AxisMap::new(5, vec![0])
            .unwrap()
            .source_point(&p[..4])
            .is_err());
    }
}

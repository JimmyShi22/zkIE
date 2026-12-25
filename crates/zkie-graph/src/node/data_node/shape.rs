//! Data-owned fixed axes, multilinear layout and request-specific causal domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorShape {
    axes: Box<[usize]>,
    padded_axes: Box<[usize]>,
    variables: u32,
}
impl TensorShape {
    pub fn new(axes: &[usize]) -> Result<Self, &'static str> {
        if axes.is_empty() || axes.contains(&0) {
            return Err("empty tensor axis");
        }
        let padded_axes: Vec<_> = axes
            .iter()
            .map(|n| n.checked_next_power_of_two().ok_or("tensor axis overflow"))
            .collect::<Result<_, _>>()?;
        let capacity = padded_axes
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or("tensor capacity overflow")?;
        Ok(Self {
            axes: axes.into(),
            padded_axes: padded_axes.into(),
            variables: capacity.trailing_zeros(),
        })
    }
    pub fn axes(&self) -> &[usize] {
        &self.axes
    }
    pub fn padded_axes(&self) -> &[usize] {
        &self.padded_axes
    }
    pub fn variables(&self) -> u32 {
        self.variables
    }
    pub fn check_port_shape(&self, shape: &[u64]) -> Result<(), &'static str> {
        if shape.len() != self.axes.len()
            || self
                .axes
                .iter()
                .zip(shape)
                .any(|(&a, &b)| u64::try_from(a).ok() != Some(b))
        {
            return Err("port shape differs from data node");
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CausalRegion {
    pub heads: usize,
    pub capacity: usize,
    pub length: usize,
}
impl CausalRegion {
    pub fn new(heads: usize, capacity: usize, length: usize) -> Result<Self, &'static str> {
        if heads == 0 || capacity == 0 || length == 0 || length > capacity {
            return Err("invalid causal valid region");
        }
        Ok(Self {
            heads,
            capacity,
            length,
        })
    }
    pub fn contains(&self, head: usize, row: usize, col: usize) -> bool {
        head < self.heads && row < self.length && col < self.length && col <= row
    }
    pub fn valid_count(&self) -> Option<usize> {
        self.length
            .checked_mul(self.length.checked_add(1)?)?
            .checked_div(2)?
            .checked_mul(self.heads)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_layouts_keep_token_and_feature_axes_distinct() {
        for (t, q, score, c) in [(16, 14, 12, 8), (64, 16, 16, 10), (512, 19, 22, 13)] {
            assert_eq!(TensorShape::new(&[12, t, 64]).unwrap().variables(), q);
            assert_eq!(TensorShape::new(&[12, t, t]).unwrap().variables(), score);
            assert_eq!(TensorShape::new(&[12, t, 1]).unwrap().variables(), c);
        }
        let a = TensorShape::new(&[12, 16, 64]).unwrap();
        assert!(a.check_port_shape(&[12, 16, 64]).is_ok());
        assert!(a.check_port_shape(&[12, 64, 16]).is_err());
        assert!(TensorShape::new(&[0, 1]).is_err());
        assert!(TensorShape::new(&[usize::MAX]).is_err());
    }
    #[test]
    fn every_length_obeys_causal_and_padding_domain() {
        for l in 1..=512 {
            let t = if l <= 16 {
                16
            } else if l <= 64 {
                64
            } else {
                512
            };
            let r = CausalRegion::new(12, t, l).unwrap();
            let mut count = 0usize;
            for i in 0..t {
                for j in 0..t {
                    let expected = i < l && j < l && j <= i;
                    assert_eq!(r.contains(0, i, j), expected);
                    assert_eq!(r.contains(11, i, j), expected);
                    assert!(!r.contains(12, i, j));
                    count += usize::from(expected);
                }
            }
            assert_eq!(r.valid_count(), Some(12 * count));
            assert_eq!(count, l * (l + 1) / 2);
        }
        let r = CausalRegion::new(12, 64, 60).unwrap();
        assert_eq!(r.valid_count(), Some(21960));
        assert_eq!(12 * 60 * 60 - 21960, 21240);
        assert_eq!(12 * (64 * 64 - 60 * 60), 5952);
        assert!(CausalRegion::new(12, 64, 0).is_err());
        assert!(CausalRegion::new(12, 64, 65).is_err());
    }
}

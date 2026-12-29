//! Checked integer batched matrix multiplication without requantization.
//! Proof callers must establish these bounds on the same input tensors.
use crate::node::op_node::linear::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub batches: usize,
    pub rows: usize,
    pub inner: usize,
    pub columns: usize,
    pub left_fraction_bits: u8,
    pub right_fraction_bits: u8,
    pub scale_down_bits: u8,
    pub left_range: Range,
    pub right_range: Range,
    pub range_strategy: zkie_core::protocols::range::strategy::Strategy,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchedMatMul {
    config: Config,
    output_fraction_bits: u8,
    accumulator_abs: i128,
}
fn magnitude(r: Range) -> Result<i128, &'static str> {
    if r.min > r.max {
        return Err("invalid matmul range");
    }
    Ok(i128::from(r.min).abs().max(i128::from(r.max).abs()))
}
impl BatchedMatMul {
    pub fn new(config: Config) -> Result<Self, &'static str> {
        if [config.batches, config.rows, config.inner, config.columns].contains(&0) {
            return Err("empty matmul shape");
        }
        for dims in [
            [config.batches, config.rows, config.inner],
            [config.batches, config.columns, config.inner],
            [config.batches, config.rows, config.columns],
        ] {
            dims.into_iter()
                .try_fold(1usize, |a, b| a.checked_mul(b))
                .ok_or("matmul shape overflow")?;
        }
        let output_fraction_bits = config
            .left_fraction_bits
            .checked_add(config.right_fraction_bits)
            .and_then(|v| v.checked_add(config.scale_down_bits))
            .ok_or("matmul precision overflow")?;
        let accumulator_abs = magnitude(config.left_range)?
            .checked_mul(magnitude(config.right_range)?)
            .and_then(|v| v.checked_mul(i128::try_from(config.inner).ok()?))
            .ok_or("matmul bound overflow")?;
        if accumulator_abs > crate::numeric::contract::CENTERED_MAX.min(i128::from(i64::MAX)) {
            return Err("matmul field wrap");
        }
        Ok(Self {
            config,
            output_fraction_bits,
            accumulator_abs,
        })
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn output_fraction_bits(&self) -> u8 {
        self.output_fraction_bits
    }
    pub fn accumulator_abs(&self) -> i128 {
        self.accumulator_abs
    }
    /// Transpose [batch,inner,column] into [batch,column,inner].
    pub fn transpose_right(&self, right: &[i64]) -> Result<Vec<i64>, &'static str> {
        let c = self.config;
        let expected = c
            .batches
            .checked_mul(c.inner)
            .and_then(|v| v.checked_mul(c.columns))
            .ok_or("matmul shape overflow")?;
        if right.len() != expected {
            return Err("matmul right tensor shape");
        }
        let mut result = vec![0; expected];
        for batch in 0..c.batches {
            for k in 0..c.inner {
                for col in 0..c.columns {
                    result[(batch * c.columns + col) * c.inner + k] =
                        right[(batch * c.inner + k) * c.columns + col];
                }
            }
        }
        Ok(result)
    }
    /// Compute [batch,row,inner] × [batch,inner,column] in row-major order.
    pub fn compute_row_major(&self, left: &[i64], right: &[i64]) -> Result<Vec<i64>, &'static str> {
        self.compute(left, &self.transpose_right(right)?)
    }
    /// Left [batch,row,inner], right [batch,column,inner], output [batch,row,column].
    /// Right is transposed; scaling is represented in the output binary point.
    pub fn compute(&self, left: &[i64], right: &[i64]) -> Result<Vec<i64>, &'static str> {
        let c = self.config;
        if left.len() != c.batches * c.rows * c.inner
            || right.len() != c.batches * c.columns * c.inner
        {
            return Err("matmul tensor shape");
        }
        if left.iter().any(|&v| !c.left_range.contains(v))
            || right.iter().any(|&v| !c.right_range.contains(v))
        {
            return Err("matmul tensor range");
        }
        let mut out = vec![0; c.batches * c.rows * c.columns];
        for batch in 0..c.batches {
            for row in 0..c.rows {
                for col in 0..c.columns {
                    let mut sum = 0i128;
                    for k in 0..c.inner {
                        sum += i128::from(left[(batch * c.rows + row) * c.inner + k])
                            * i128::from(right[(batch * c.columns + col) * c.inner + k]);
                    }
                    out[(batch * c.rows + row) * c.columns + col] =
                        i64::try_from(sum).map_err(|_| "matmul accumulator overflow")?;
                }
            }
        }
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> Config {
        Config {
            batches: 2,
            rows: 1,
            inner: 2,
            columns: 2,
            left_fraction_bits: 24,
            right_fraction_bits: 24,
            scale_down_bits: 3,
            left_range: Range { min: -8, max: 8 },
            right_range: Range { min: -8, max: 8 },
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        }
    }
    #[test]
    fn signed_batch() {
        let op = BatchedMatMul::new(config()).unwrap();
        assert_eq!(op.output_fraction_bits(), 51);
        assert_eq!(
            op.compute(&[1, -2, 3, 4], &[3, 4, -1, 2, 1, 2, 3, -4])
                .unwrap(),
            vec![-5, -5, 11, -7]
        );
    }
    #[test]
    fn rectangular_row_major_and_q44_bounds() {
        let mut c = config();
        c.batches = 1;
        c.rows = 2;
        c.inner = 3;
        c.columns = 2;
        c.left_fraction_bits = 20;
        c.right_fraction_bits = 24;
        c.scale_down_bits = 0;
        c.left_range = Range {
            min: 0,
            max: 1 << 20,
        };
        c.right_range = Range {
            min: -(1 << 27),
            max: (1 << 27) - 1,
        };
        let op = BatchedMatMul::new(c).unwrap();
        assert_eq!(op.output_fraction_bits(), 44);
        assert_eq!(
            op.compute_row_major(&[1, 2, 3, 4, 5, 6], &[1, -1, 2, -2, 3, -3])
                .unwrap(),
            vec![14, -14, 32, -32]
        );
        assert!(op.compute_row_major(&[0; 6], &[0; 5]).is_err());
        c.inner = 512;
        let op = BatchedMatMul::new(c).unwrap();
        assert_eq!(op.accumulator_abs(), 1i128 << 56);
    }
    #[test]
    fn signed29_accumulator_endpoints_are_checked() {
        let mut c = config();
        c.batches = 1;
        c.rows = 1;
        c.columns = 1;
        c.inner = 64;
        let m = 1i64 << 28;
        c.left_range = Range {
            min: -m,
            max: m - 1,
        };
        c.right_range = c.left_range;
        let op = BatchedMatMul::new(c).unwrap();
        assert_eq!(op.accumulator_abs(), 1i128 << 62);
        assert_eq!(
            op.compute(&vec![-m; 64], &vec![-m; 64]).unwrap(),
            vec![1i64 << 62]
        );
        assert_eq!(
            op.compute(&vec![-m; 64], &vec![m - 1; 64]).unwrap(),
            vec![-(1i64 << 62) + 64 * m]
        );
        let mut bad = vec![-m; 64];
        bad[0] -= 1;
        assert!(op.compute(&bad, &vec![-m; 64]).is_err());
    }
    #[test]
    fn rejects_wrap_shape_range() {
        let op = BatchedMatMul::new(config()).unwrap();
        assert!(op.compute(&[9, 0, 0, 0], &[0; 8]).is_err());
        assert!(op.compute(&[0; 3], &[0; 8]).is_err());
        let mut c = config();
        c.inner = 64;
        c.left_range = Range {
            min: -(1 << 29),
            max: (1 << 29) - 1,
        };
        c.right_range = c.left_range;
        assert!(BatchedMatMul::new(c).is_err());
        c.left_range = Range {
            min: -(1 << 28),
            max: (1 << 28) - 1,
        };
        c.right_range = c.left_range;
        assert!(BatchedMatMul::new(c).is_ok());
    }
}
pub mod proof;

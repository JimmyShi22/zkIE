//! Tensor attention × value integer computation.
//! Proof callers must enforce the same range and mask requirements and
//! close both operand claims against their producers.
use super::batched_matmul::{BatchedMatMul, Config as MatConfig};
use super::linear::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub heads: usize,
    pub tokens: usize,
    pub head_dimension: usize,
    pub probability_fraction_bits: u8,
    pub value_fraction_bits: u8,
    pub probability_range: Range,
    pub value_range: Range,
    pub range_strategy: zkie_core::protocols::range::strategy::Strategy,
}
pub struct AttentionValue {
    config: Config,
    matmul: BatchedMatMul,
}
impl AttentionValue {
    pub fn new(c: Config) -> Result<Self, &'static str> {
        if !c.tokens.is_power_of_two() || !c.head_dimension.is_power_of_two() {
            return Err("attention value shape");
        }
        let matmul = BatchedMatMul::new(MatConfig {
            batches: c.heads,
            rows: c.tokens,
            inner: c.tokens,
            columns: c.head_dimension,
            left_fraction_bits: c.probability_fraction_bits,
            right_fraction_bits: c.value_fraction_bits,
            scale_down_bits: 0,
            left_range: c.probability_range,
            right_range: c.value_range,
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        })?;
        Ok(Self { config: c, matmul })
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn matmul(&self) -> &BatchedMatMul {
        &self.matmul
    }
    pub fn output_fraction_bits(&self) -> u8 {
        self.matmul.output_fraction_bits()
    }
    pub fn accumulator_abs(&self) -> i128 {
        self.matmul.accumulator_abs()
    }

    /// P is [head,query,key], V is [head,key,feature]. Invalid rows,
    /// future keys and padding keys must have probability exactly zero.
    pub fn compute(
        &self,
        probabilities: &[i64],
        values: &[i64],
        valid_length: usize,
    ) -> Result<Vec<i64>, &'static str> {
        let c = self.config;
        if valid_length == 0 || valid_length > c.tokens {
            return Err("attention value valid length");
        }
        let expected = c
            .heads
            .checked_mul(c.tokens)
            .and_then(|x| x.checked_mul(c.tokens))
            .ok_or("attention value shape")?;
        if probabilities.len() != expected {
            return Err("attention value probability shape");
        }
        for h in 0..c.heads {
            for i in 0..c.tokens {
                for j in 0..c.tokens {
                    if (i >= valid_length || j >= valid_length || j > i)
                        && probabilities[(h * c.tokens + i) * c.tokens + j] != 0
                    {
                        return Err("attention value mask");
                    }
                }
            }
        }
        self.matmul.compute_row_major(probabilities, values)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn config(tokens: usize, features: usize) -> Config {
        Config {
            heads: 2,
            tokens,
            head_dimension: features,
            probability_fraction_bits: 20,
            value_fraction_bits: 24,
            probability_range: Range {
                min: 0,
                max: 1 << 20,
            },
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
            value_range: Range {
                min: -(1 << 27),
                max: (1 << 27) - 1,
            },
        }
    }
    #[test]
    fn rectangular_causal_and_padding() {
        let op = AttentionValue::new(config(4, 2)).unwrap();
        let mut p = vec![0; 2 * 4 * 4];
        for h in 0..2 {
            for i in 0..3 {
                p[(h * 4 + i) * 4] = 1 << 20;
            }
        }
        let v = vec![1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8];
        assert_eq!(
            op.compute(&p, &v, 3).unwrap(),
            vec![
                1 << 20,
                -(1 << 20),
                1 << 20,
                -(1 << 20),
                1 << 20,
                -(1 << 20),
                0,
                0,
                5 << 20,
                -(5 << 20),
                5 << 20,
                -(5 << 20),
                5 << 20,
                -(5 << 20),
                0,
                0
            ]
        );
        assert_eq!(op.output_fraction_bits(), 44);
        let mut oversized = v.clone();
        oversized[0] = 1 << 27;
        assert!(op.compute(&p, &oversized, 3).is_err());
        p[1] = 1;
        assert_eq!(op.compute(&p, &v, 3), Err("attention value mask"));
    }
    #[test]
    fn bucket_shapes_and_range() {
        for t in [16, 64, 512] {
            let op = AttentionValue::new(config(t, 64)).unwrap();
            assert_eq!(op.accumulator_abs(), (t as i128) * (1i128 << 47));
        }
        assert!(AttentionValue::new(config(15, 64)).is_err());
    }
}

pub mod proof;

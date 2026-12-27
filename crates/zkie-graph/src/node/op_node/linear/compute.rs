use super::Linear;

impl Linear {
    /// Compute row-major X[rows,input] * W[input,output] plus bias.
    /// Division is Euclidean floor, including for negative accumulators.
    pub fn compute(
        &self,
        input: &[i64],
        weights: &[i64],
        bias: &[i64],
    ) -> Result<Vec<i64>, &'static str> {
        Ok(self.compute_with_witness(input, weights, bias)?.0)
    }

    /// Preserve the accumulator as a reusable execution witness.
    pub fn compute_with_witness(
        &self,
        input: &[i64],
        weights: &[i64],
        bias: &[i64],
    ) -> Result<(Vec<i64>, Vec<i64>), &'static str> {
        let c = self.config;
        if input.len() != c.rows * c.input_features {
            return Err("linear tensor shape");
        }
        self.compute_with_view(
            c.rows,
            c.input_features,
            |row, feature| input[row * c.input_features + feature],
            weights,
            bias,
        )
    }

    /// Compute from an indexed logical row/feature view without materializing
    /// a reordered tensor. The view is an immutable, deterministic mapping.
    pub fn compute_with_view(
        &self,
        rows: usize,
        features: usize,
        input: impl Fn(usize, usize) -> i64,
        weights: &[i64],
        bias: &[i64],
    ) -> Result<(Vec<i64>, Vec<i64>), &'static str> {
        let c = self.config;
        self.check_static_weights(weights)?;
        self.check_static_bias(bias)?;
        if rows != c.rows
            || features != c.input_features
            || weights.len() != c.input_features * c.output_features
            || bias.len() != c.output_features
        {
            return Err("linear tensor shape");
        }
        for row in 0..rows {
            for feature in 0..features {
                if !c.input.contains(input(row, feature)) {
                    return Err("linear tensor range");
                }
            }
        }
        if weights.iter().any(|&v| !c.weight.contains(v))
            || bias.iter().any(|&v| !c.bias.contains(v))
        {
            return Err("linear tensor range");
        }
        let mut output = vec![0; c.rows * c.output_features];
        let mut accumulators = vec![0; c.rows * c.output_features];

        for row in 0..c.rows {
            for col in 0..c.output_features {
                let mut sum = 0i128;
                for feature in 0..c.input_features {
                    sum += i128::from(input(row, feature))
                        * i128::from(weights[feature * c.output_features + col]);
                }
                accumulators[row * c.output_features + col] =
                    i64::try_from(sum).map_err(|_| "linear accumulator overflow")?;
                output[row * c.output_features + col] = i64::try_from(
                    zkie_core::protocols::division::constant_floor::requantize(
                        sum,
                        self.bounds.right_shift,
                        zkie_core::protocols::division::constant_floor::Rounding::Floor,
                    )? + i128::from(bias[col]),
                )
                .map_err(|_| "linear output overflow")?;
            }
        }
        Ok((output, accumulators))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::op_node::linear::{Config, Range};

    fn config() -> Config {
        Config {
            rows: 2,
            input_features: 3,
            output_features: 2,
            input_fraction_bits: 2,
            weight_fraction_bits: 2,
            output_fraction_bits: 2,
            quality_budget_numerator: 1,
            quality_budget_denominator: 64,
            input: Range { min: -8, max: 8 },
            weight: Range { min: -8, max: 8 },
            bias: Range { min: -8, max: 8 },
        }
    }

    #[test]
    fn signed_floor_and_bias_for_fused_columns() {
        let linear = Linear::new(config()).unwrap();
        let output = linear
            .compute(&[1, -2, 3, -1, 2, -3], &[3, -1, 2, 4, -1, 2], &[1, -1])
            .unwrap();
        assert_eq!(output, vec![0, -2, 2, -1]);
        let feature_major = [1, -1, -2, 2, 3, -3];
        let viewed = linear
            .compute_with_view(
                2,
                3,
                |row, feature| feature_major[feature * 2 + row],
                &[3, -1, 2, 4, -1, 2],
                &[1, -1],
            )
            .unwrap()
            .0;
        assert_eq!(viewed, output);
        assert!(linear
            .compute_with_view(3, 2, |_, _| 0, &[0; 6], &[0; 2])
            .is_err());
        assert!(linear
            .compute_with_view(2, 3, |_, _| 9, &[0; 6], &[0; 2])
            .is_err());
    }

    #[test]
    fn rejects_invalid_shapes_ranges_and_wrap() {
        let linear = Linear::new(config()).unwrap();
        assert!(linear.compute(&[0; 5], &[0; 6], &[0; 2]).is_err());
        assert!(linear.compute(&[9; 6], &[0; 6], &[0; 2]).is_err());
        let mut bad = config();
        bad.input = Range {
            min: i64::MIN,
            max: i64::MAX,
        };
        bad.weight = bad.input;
        assert!(Linear::new(bad).is_err());
        let mut bad = config();
        bad.output_fraction_bits = 5;
        assert!(Linear::new(bad).is_err());
    }
}

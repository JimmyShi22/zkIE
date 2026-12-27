//! Configurable deterministic integer tensor linear calculation.
//!
//! Projection proof components return input claims that must be closed by
//! the caller against the upstream tensor relation. Ranges must be established
//! by the surrounding model and its graph contracts.
mod compute;
pub mod matrix;
pub mod proof;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub min: i64,
    pub max: i64,
}
impl Range {
    pub fn contains(self, value: i64) -> bool {
        self.min <= value && value <= self.max
    }
    fn magnitude(self) -> Result<i128, &'static str> {
        if self.min > self.max {
            return Err("invalid linear range");
        }
        Ok(i128::from(self.min).abs().max(i128::from(self.max).abs()))
    }
}

/// Per-instance tensor shape, integer encoding and legal ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub rows: usize,
    pub input_features: usize,
    pub output_features: usize,
    pub input_fraction_bits: u8,
    pub weight_fraction_bits: u8,
    pub output_fraction_bits: u8,
    /// Design-time absolute-error budget against the configured reference; not a proof bound.
    pub quality_budget_numerator: u64,
    pub quality_budget_denominator: u64,
    pub input: Range,
    pub weight: Range,
    pub bias: Range,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    pub accumulator_abs: i128,
    pub output_abs: i128,
    pub right_shift: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Linear {
    config: Config,
    bounds: Bounds,
    static_parameters: Option<([u8; 32], [u8; 32])>,
}

impl Linear {
    /// Freeze the configuration and screen its integer and field bounds.
    pub fn new(config: Config) -> Result<Self, &'static str> {
        if config.quality_budget_denominator == 0 {
            return Err("invalid linear quality budget");
        }
        if config.rows == 0 || config.input_features == 0 || config.output_features == 0 {
            return Err("empty linear shape");
        }
        config
            .rows
            .checked_mul(config.input_features)
            .ok_or("linear shape overflow")?;
        config
            .input_features
            .checked_mul(config.output_features)
            .ok_or("linear shape overflow")?;
        config
            .rows
            .checked_mul(config.output_features)
            .ok_or("linear shape overflow")?;
        let shift = config
            .input_fraction_bits
            .checked_add(config.weight_fraction_bits)
            .and_then(|v| v.checked_sub(config.output_fraction_bits))
            .filter(|v| *v <= 62)
            .ok_or("unsupported linear precision")?;
        let product = config
            .input
            .magnitude()?
            .checked_mul(config.weight.magnitude()?)
            .and_then(|v| v.checked_mul(i128::try_from(config.input_features).ok()?))
            .ok_or("linear accumulator overflow")?;
        let scale = 1i128 << shift;
        let quotient = product
            .checked_add(scale - 1)
            .ok_or("linear rounding bound")?
            / scale;
        let output = quotient
            .checked_add(config.bias.magnitude()?)
            .ok_or("linear output overflow")?;
        let limit = crate::numeric::contract::CENTERED_MAX.min(i128::from(i64::MAX));
        if product > limit || output > limit {
            return Err("linear field wrap");
        }
        Ok(Self {
            config,
            bounds: Bounds {
                accumulator_abs: product,
                output_abs: output,
                right_shift: shift,
            },
            static_parameters: None,
        })
    }
    /// Tight bounds using exact static weight columns and bias. The caller must
    /// bind the returned digests to the frozen graph and authenticate the PCS
    /// commitments against these same parameters before verification.
    pub fn new_with_static_parameters(
        config: Config,
        weights: &[i64],
        bias: &[i64],
    ) -> Result<Self, &'static str> {
        if config.quality_budget_denominator == 0
            || config.rows == 0
            || config.input_features == 0
            || config.output_features == 0
        {
            return Err("invalid linear configuration");
        }
        config
            .rows
            .checked_mul(config.input_features)
            .ok_or("linear shape overflow")?;
        config
            .rows
            .checked_mul(config.output_features)
            .ok_or("linear shape overflow")?;
        let len = config
            .input_features
            .checked_mul(config.output_features)
            .ok_or("linear shape overflow")?;
        if weights.len() != len
            || bias.len() != config.output_features
            || weights.iter().any(|&v| !config.weight.contains(v))
            || bias.iter().any(|&v| !config.bias.contains(v))
        {
            return Err("linear static parameters");
        }
        let shift = config
            .input_fraction_bits
            .checked_add(config.weight_fraction_bits)
            .and_then(|x| x.checked_sub(config.output_fraction_bits))
            .filter(|x| *x <= 62)
            .ok_or("unsupported linear precision")?;
        let input = config.input.magnitude()?;
        config.weight.magnitude()?;
        config.bias.magnitude()?;
        let mut acc = 0i128;
        let mut out = 0i128;
        let scale = 1i128 << shift;
        for col in 0..config.output_features {
            let mut sum = 0i128;
            for row in 0..config.input_features {
                sum = sum
                    .checked_add(i128::from(weights[row * config.output_features + col]).abs())
                    .ok_or("linear accumulator overflow")?;
            }
            let product = input
                .checked_mul(sum)
                .ok_or("linear accumulator overflow")?;
            let quotient = product
                .checked_add(scale - 1)
                .ok_or("linear rounding bound")?
                / scale;
            let result = quotient
                .checked_add(i128::from(bias[col]).abs())
                .ok_or("linear output overflow")?;
            acc = acc.max(product);
            out = out.max(result);
        }
        let limit = crate::numeric::contract::CENTERED_MAX.min(i128::from(i64::MAX));
        if acc > limit || out > limit {
            return Err("linear field wrap");
        }
        Ok(Self {
            config,
            bounds: Bounds {
                accumulator_abs: acc,
                output_abs: out,
                right_shift: shift,
            },
            static_parameters: Some((Self::digest(weights), Self::digest(bias))),
        })
    }
    fn digest(values: &[i64]) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update((values.len() as u64).to_le_bytes());
        for x in values {
            h.update(x.to_le_bytes());
        }
        h.finalize().into()
    }
    /// These hashes are identities, not commitments or proof of their opening.
    pub fn static_parameter_digests(&self) -> Option<([u8; 32], [u8; 32])> {
        self.static_parameters
    }
    fn check_static_weights(&self, weights: &[i64]) -> Result<(), &'static str> {
        if self
            .static_parameters
            .is_some_and(|(w, _)| Self::digest(weights) != w)
        {
            return Err("linear static weight mismatch");
        }
        Ok(())
    }
    fn check_static_bias(&self, bias: &[i64]) -> Result<(), &'static str> {
        if self
            .static_parameters
            .is_some_and(|(_, b)| Self::digest(bias) != b)
        {
            return Err("linear static bias mismatch");
        }
        Ok(())
    }
    /// Minimum capacity for native row/inner axes of this instance.
    pub fn minimum_backend_variables(&self) -> Result<usize, &'static str> {
        let rows = self
            .config
            .rows
            .checked_next_power_of_two()
            .ok_or("linear shape")?;
        let inner = self
            .config
            .input_features
            .checked_next_power_of_two()
            .ok_or("linear shape")?;
        let lanes = rows.checked_mul(inner).ok_or("linear shape")?;
        Ok(lanes.trailing_zeros() as usize)
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn bounds(&self) -> Bounds {
        self.bounds
    }
}

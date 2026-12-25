//! Configurable deterministic integer tensor linear calculation.
//!
//! Projection proof components return input claims that must be closed by
//! the caller against the upstream tensor relation. Ranges must be established
//! by the surrounding model and its graph contracts.
mod compute;
pub mod matrix;
pub mod proof;
pub mod rescaling;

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
        })
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn bounds(&self) -> Bounds {
        self.bounds
    }
}

use sha2::{Digest, Sha256};
// Supported protocol constants; unsupported instance configurations are rejected.
pub const SCORE_FRACTION_BITS: u8 = 51;
pub const PROBABILITY_FRACTION_BITS: u8 = 20;
pub const EXP_CLIP_MAGNITUDE: u8 = 16;

/// Numerical contract for one tensor node; unsupported scales are rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub rounding: zkie_core::protocols::division::constant_floor::Rounding,
    pub heads: usize,
    pub tokens: usize,
    pub score_fraction_bits: u8,
    pub score_bound_bits: u8,
    pub c_extra: i64,
    pub range_chunk_bits: u8,
    pub exp_fraction_bits: u8,
    pub probability_fraction_bits: u8,
    pub exp_clip_magnitude: u8,
    pub normalization_tolerance: u32,
    pub probability_error_budget: u32,
    pub output_table_sha256: [u8; 32],
}
impl Config {
    /// Compatibility helper for the previously published 64-token graph.
    pub fn recommended_tolerance(bits: u8) -> Option<u32> {
        Self::recommended_tolerance_for_tokens(bits, 64)
    }
    /// Sufficient tolerance in output-scale integer units.
    pub fn recommended_tolerance_for_tokens(bits: u8, tokens: usize) -> Option<u32> {
        Self::recommended_tolerance_for_precision(bits, PROBABILITY_FRACTION_BITS, tokens)
    }
    pub fn recommended_tolerance_for_precision(
        bits: u8,
        output_bits: u8,
        tokens: usize,
    ) -> Option<u32> {
        if !matches!(bits, 10 | 12 | 14)
            || !(10..=20).contains(&output_bits)
            || tokens == 0
            || tokens > 1024
        {
            return None;
        }
        let numerator = 2u64.checked_mul(1u64.checked_shl(output_bits.into())?)?;
        let grid = 1u64.checked_shl(bits.into())?;
        u32::try_from(numerator.div_ceil(grid).checked_add(tokens as u64)?).ok()
    }
    /// Compatibility helper for the previously published Q20 graph.
    pub fn required_error_budget(bits: u8, tolerance: u32) -> Option<u32> {
        Self::required_error_budget_for_tokens(bits, tolerance, 64)
    }
    pub fn required_error_budget_for_tokens(
        bits: u8,
        tolerance: u32,
        tokens: usize,
    ) -> Option<u32> {
        Self::required_error_budget_for_precision(
            bits,
            PROBABILITY_FRACTION_BITS,
            tolerance,
            tokens,
        )
    }
    /// Conservative per-probability bound in the selected output's units.
    pub fn required_error_budget_for_precision(
        bits: u8,
        output_bits: u8,
        tolerance: u32,
        tokens: usize,
    ) -> Option<u32> {
        if !matches!(bits, 10 | 12 | 14)
            || !(10..=20).contains(&output_bits)
            || tolerance >= (1 << (output_bits - 1))
            || tokens == 0
            || tokens > 1024
        {
            return None;
        }
        let a = (1u64 << (bits + 1)) - 1;
        let round_terms = u64::try_from(tokens).ok()?.div_ceil(2);
        let numerator = 2 * (1u64 << output_bits) + (u64::from(tolerance) + round_terms) * (a + 1);
        let denominator = 2 * (a - 1);
        u32::try_from((2 * numerator + (a - 1)).div_ceil(denominator)).ok()
    }
}
pub struct Tables<'a> {
    pub output: &'a [i64],
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Witness {
    pub c: Vec<i64>,
    pub output_index: Vec<i64>,
}
pub struct CausalSoftmax {
    config: Config,
}
fn requantize(
    value: i128,
    shift: u8,
    rounding: zkie_core::protocols::division::constant_floor::Rounding,
) -> Result<i128, &'static str> {
    use zkie_core::protocols::division::constant_floor::requantize;
    requantize(value, shift, rounding)
}
fn lookup(delta: i128, cfg: Config, table: &[i64]) -> Result<(i64, i64), &'static str> {
    let index = requantize(
        delta,
        cfg.score_fraction_bits - cfg.exp_fraction_bits,
        cfg.rounding,
    )?;
    if index > 0 {
        return Err("softmax positive exp index");
    }
    let lower = -(i128::from(cfg.exp_clip_magnitude) << cfg.exp_fraction_bits);
    let value = if index < lower {
        0
    } else {
        *table
            .get(usize::try_from(index - lower).map_err(|_| "softmax index")?)
            .ok_or("softmax index")?
    };
    Ok((i64::try_from(index).map_err(|_| "softmax index")?, value))
}
impl CausalSoftmax {
    pub fn new(config: Config) -> Result<Self, &'static str> {
        if ![0, 8, 12, 16].contains(&config.range_chunk_bits) {
            return Err("softmax range strategy");
        }
        if config.rounding
            != zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity
        {
            return Err("softmax rounding budget unsupported");
        }
        let minimum = Config::recommended_tolerance_for_precision(
            config.exp_fraction_bits,
            config.probability_fraction_bits,
            config.tokens,
        )
        .ok_or("softmax exp precision")?;
        let error_min = Config::required_error_budget_for_precision(
            config.exp_fraction_bits,
            config.probability_fraction_bits,
            config.normalization_tolerance,
            config.tokens,
        )
        .ok_or("softmax error budget")?;
        if config.probability_error_budget < error_min
            || config.probability_error_budget > (1 << config.probability_fraction_bits)
        {
            return Err("softmax error budget");
        }
        if !(56..=62).contains(&config.score_bound_bits)
            || config.score_fraction_bits != SCORE_FRACTION_BITS
        {
            return Err("softmax score bound or precision");
        }
        let bound = 1i128 << config.score_bound_bits;
        let extra = i128::from(config.c_extra);
        let min_extra = i128::from(config.exp_clip_magnitude) << config.score_fraction_bits;
        if extra < min_extra
            || extra >= bound
            || bound + extra > crate::numeric::contract::CENTERED_MAX
        {
            return Err("softmax C bound");
        }
        if config.heads == 0
            || !(1..=1024).contains(&config.tokens)
            || !(56..=62).contains(&config.score_bound_bits)
            || config.score_fraction_bits != SCORE_FRACTION_BITS
            || !(10..=20).contains(&config.probability_fraction_bits)
            || !(1..=EXP_CLIP_MAGNITUDE).contains(&config.exp_clip_magnitude)
            || config.normalization_tolerance < minimum
            || config.normalization_tolerance >= (1 << (config.probability_fraction_bits - 1))
        {
            return Err("softmax configuration");
        }
        config
            .heads
            .checked_mul(config.tokens)
            .and_then(|v| v.checked_mul(config.tokens))
            .ok_or("softmax shape")?;
        Ok(Self { config })
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn validate_tables(&self, tables: Tables<'_>) -> Result<(), &'static str> {
        let cfg = self.config;
        let len = (usize::from(cfg.exp_clip_magnitude) << cfg.exp_fraction_bits) + 1;
        let one = 1i64 << cfg.probability_fraction_bits;
        if tables.output.len() != len
            || tables.output.first() != Some(&0)
            || tables.output.last() != Some(&one)
            || tables.output.iter().any(|&x| !(0..=one).contains(&x))
            || tables.output.windows(2).any(|p| p[0] > p[1])
        {
            return Err("softmax table shape or order");
        }
        let mut h = Sha256::new();
        for &x in tables.output {
            h.update(x.to_le_bytes());
        }
        let digest: [u8; 32] = h.finalize().into();
        if digest != cfg.output_table_sha256 {
            return Err("softmax table digest");
        }
        Ok(())
    }
    pub fn compute(
        &self,
        scores: &[i64],
        tables: Tables<'_>,
    ) -> Result<(Output, Witness), &'static str> {
        self.compute_with_length(scores, tables, self.config.tokens)
    }
    /// Compute a fixed-capacity tensor with a request-specific valid prefix.
    pub fn compute_with_length(
        &self,
        scores: &[i64],
        tables: Tables<'_>,
        valid_length: usize,
    ) -> Result<(Output, Witness), &'static str> {
        let cfg = self.config;
        if valid_length == 0 || valid_length > cfg.tokens {
            return Err("softmax valid length");
        }
        let length = cfg.heads * cfg.tokens * cfg.tokens;
        let score_bound = 1i64 << cfg.score_bound_bits;
        if scores.len() != length
            || scores
                .iter()
                .any(|&v| i128::from(v).abs() > i128::from(score_bound))
        {
            return Err("softmax score shape or bound");
        }
        self.validate_tables(Tables {
            output: tables.output,
        })?;
        let mut out = vec![0; length];
        let mut cs = Vec::with_capacity(cfg.heads * cfg.tokens);
        let mut indices = vec![0; length];
        let step = 1_i128 << (cfg.score_fraction_bits - cfg.exp_fraction_bits);
        let limit = u32::from(cfg.exp_clip_magnitude) << cfg.exp_fraction_bits;
        let one = 1_i64 << cfg.probability_fraction_bits;
        for head in 0..cfg.heads {
            for row in 0..cfg.tokens {
                let start = (head * cfg.tokens + row) * cfg.tokens;
                if row >= valid_length {
                    cs.push(-score_bound);
                    continue;
                }
                let input = &scores[start..start + row + 1];
                let max = i128::from(*input.iter().max().ok_or("softmax empty row")?);
                let sum_at = |offset: u32| -> Result<i64, &'static str> {
                    let c = max + i128::from(offset) * step;
                    input.iter().try_fold(0i64, |sum, &x| {
                        sum.checked_add(lookup(i128::from(x) - c, cfg, tables.output)?.1)
                            .ok_or("softmax sum")
                    })
                };
                if sum_at(limit)? > one {
                    return Err("softmax search upper bound");
                }
                let (mut lo, mut hi) = (0, limit);
                while lo < hi {
                    let m = lo + (hi - lo) / 2;
                    if sum_at(m)? <= one {
                        hi = m
                    } else {
                        lo = m + 1
                    }
                }
                let c = max + i128::from(lo) * step;
                let sum = sum_at(lo)?;
                if one - sum > i64::from(cfg.normalization_tolerance) {
                    return Err("softmax normalization tolerance");
                }
                cs.push(i64::try_from(c).map_err(|_| "softmax C overflow")?);
                for (j, &x) in input.iter().enumerate() {
                    let (index, value) = lookup(i128::from(x) - c, cfg, tables.output)?;
                    indices[start + j] = index;
                    out[start + j] = value;
                }
            }
        }
        Ok((
            Output(out),
            Witness {
                c: cs,
                output_index: indices,
            },
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn configuration_rejects_understated_budget_and_incompatible_scales() {
        let tol = Config::recommended_tolerance_for_tokens(10, 2).unwrap();
        let budget = Config::required_error_budget_for_tokens(10, tol, 2).unwrap();
        let cfg = Config {
            heads: 1,
            tokens: 2,
            score_fraction_bits: 51,
            score_bound_bits: 60,
            c_extra: 1i64 << 55,
            range_chunk_bits: 0,
            exp_fraction_bits: 10,
            probability_fraction_bits: 20,
            rounding: zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,            exp_clip_magnitude: 16,
            normalization_tolerance: tol,
            probability_error_budget: budget,
            output_table_sha256: [0; 32],
        };
        assert!(CausalSoftmax::new(cfg).is_ok());
        assert!(CausalSoftmax::new(Config {
            probability_error_budget: budget - 1,
            ..cfg
        })
        .is_err());
        assert!(CausalSoftmax::new(Config {
            score_fraction_bits: 50,
            ..cfg
        })
        .is_err());
        assert!(CausalSoftmax::new(Config {
            c_extra: (1i64 << 55) - 1,
            range_chunk_bits: 0,
            ..cfg
        })
        .is_err());
        assert!(CausalSoftmax::new(Config {
            score_bound_bits: 55,
            ..cfg
        })
        .is_err());
        assert!(CausalSoftmax::new(Config {
            score_fraction_bits: 255,
            ..cfg
        })
        .is_err());
        assert!(CausalSoftmax::new(Config {
            normalization_tolerance: tol - 1,
            ..cfg
        })
        .is_err());
    }
    #[test]
    fn token_capacity_controls_tolerance_and_budget() {
        for (tokens, tolerance) in [(16, 144), (64, 192), (512, 640), (1024, 1152)] {
            assert_eq!(
                Config::recommended_tolerance_for_tokens(14, tokens),
                Some(tolerance)
            );
            assert!(Config::required_error_budget_for_tokens(14, tolerance, tokens).is_some());
        }
        assert!(Config::recommended_tolerance_for_tokens(14, 1025).is_none());
    }
    #[test]
    fn output_precision_and_bucket_tolerance_are_checked() {
        for out in 10..=20 {
            for tokens in [16usize, 64, 512] {
                let eps = Config::recommended_tolerance_for_precision(14, out, tokens).unwrap();
                let budget = Config::required_error_budget_for_precision(14, out, eps, tokens);
                if out == 10 && tokens == 512 {
                    assert!(budget.is_none());
                    continue;
                }
                let cfg = Config {
                    heads: 1,
                    tokens,
                    score_fraction_bits: 51,
                    score_bound_bits: 60,
                    c_extra: 1i64 << 55,
                    range_chunk_bits: 0,
                    exp_fraction_bits: 14,
                    probability_fraction_bits: out,
                    rounding: zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,                    exp_clip_magnitude: 16,
                    normalization_tolerance: eps,
                    probability_error_budget: budget.unwrap(),
                    output_table_sha256: [0; 32],
                };
                assert!(CausalSoftmax::new(cfg).is_ok());
                assert!(CausalSoftmax::new(Config {
                    normalization_tolerance: eps - 1,
                    ..cfg
                })
                .is_err());
                assert!(CausalSoftmax::new(Config {
                    probability_error_budget: budget.unwrap() - 1,
                    ..cfg
                })
                .is_err());
            }
        }
        assert!(Config::recommended_tolerance_for_precision(14, 9, 64).is_none());
        assert!(Config::recommended_tolerance_for_precision(14, 21, 64).is_none());
    }

    #[test]
    fn padded_rows_and_future_positions_are_zero_in_integer_compute() {
        let bits = 10u8;
        let t = 16usize;
        let heads = 2usize;
        let table: Vec<i64> = (0..=((16usize) << bits))
            .map(|i| {
                let z = (i as f64 / (1usize << bits) as f64) - 16.0;
                (z.exp() * (1u64 << 20) as f64).round() as i64
            })
            .collect();
        let mut h = Sha256::new();
        for x in &table {
            h.update(x.to_le_bytes());
        }
        let tol = Config::recommended_tolerance_for_tokens(bits, t).unwrap();
        let cfg = Config {
            heads,
            tokens: t,
            score_fraction_bits: 51,
            score_bound_bits: 60,
            c_extra: 1i64 << 55,
            range_chunk_bits: 0,
            exp_fraction_bits: bits,
            probability_fraction_bits: 20,
            rounding: zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,            exp_clip_magnitude: 16,
            normalization_tolerance: tol,
            probability_error_budget: Config::required_error_budget_for_tokens(bits, tol, t)
                .unwrap(),
            output_table_sha256: h.finalize().into(),
        };
        let op = CausalSoftmax::new(cfg).unwrap();
        let mut input = vec![0i64; heads * t * t];
        let (first, w) = op
            .compute_with_length(&input, Tables { output: &table }, 3)
            .unwrap();
        for head in 0..heads {
            for i in 0..t {
                for j in 0..t {
                    let k = (head * t + i) * t + j;
                    if i >= 3 || j > i {
                        assert_eq!(first.0[k], 0);
                        input[k] = 1 << 51;
                    }
                }
            }
        }
        let (second, w2) = op
            .compute_with_length(&input, Tables { output: &table }, 3)
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(w.c, w2.c);
        for head in 0..heads {
            assert!(w.c[head * t + 3..head * t + t]
                .iter()
                .all(|&c| c == -(1i64 << cfg.score_bound_bits)));
        }
        assert!(op
            .compute_with_length(&input, Tables { output: &table }, 0)
            .is_err());
        assert!(op
            .compute_with_length(&input, Tables { output: &table }, 17)
            .is_err());
    }
    #[test]
    fn signed_half_toward_positive_infinity() {
        for (x, y) in [
            (-7, -3),
            (-5, -2),
            (-3, -1),
            (-1, 0),
            (1, 1),
            (3, 2),
            (5, 3),
            (7, 4),
        ] {
            assert_eq!(requantize(x, 1, zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity).unwrap(), y);
        }
    }
}

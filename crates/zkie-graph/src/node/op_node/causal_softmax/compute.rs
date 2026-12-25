use sha2::{Digest, Sha256};
// Supported protocol constants; unsupported instance configurations are rejected.
pub const SCORE_FRACTION_BITS: u8 = 51;
pub const PROBABILITY_FRACTION_BITS: u8 = 20;
pub const EXP_CLIP_MAGNITUDE: u8 = 16;
pub const SCORE_BOUND: i64 = 1_i64 << 60;
const MAX_SCORE: i128 = SCORE_BOUND as i128;

/// Numerical contract for one tensor node; unsupported scales are rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub heads: usize,
    pub tokens: usize,
    pub score_fraction_bits: u8,
    pub exp_fraction_bits: u8,
    pub probability_fraction_bits: u8,
    pub exp_clip_magnitude: u8,
    pub normalization_tolerance: u32,
    pub probability_error_budget_q20: u32,
    pub output_table_sha256: [u8; 32],
}
impl Config {
    /// Sufficient Q20 tolerance for the bounded 64-entry grid search.
    pub fn recommended_tolerance(bits: u8) -> Option<u32> {
        matches!(bits, 10 | 12 | 14).then(|| (1u32 << (PROBABILITY_FRACTION_BITS + 1 - bits)) + 64)
    }
    /// Rational worst-case per-probability bound, rounded upward in Q20 units.
    pub fn required_error_budget(bits: u8, tolerance: u32) -> Option<u32> {
        if !matches!(bits, 10 | 12 | 14) || tolerance >= (1 << 19) {
            return None;
        }
        let a = (1u64 << (bits + 1)) - 1;
        let numerator =
            2 * (1u64 << PROBABILITY_FRACTION_BITS) + (u64::from(tolerance) + 32) * (a + 1);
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
fn rne(value: i128, shift: u8) -> Result<i128, &'static str> {
    let d = 1_i128.checked_shl(shift.into()).ok_or("softmax shift")?;
    let q = value.div_euclid(d);
    let r = value.rem_euclid(d);
    let half = d / 2;
    Ok(q + i128::from(r > half || (r == half && q.rem_euclid(2) == 1)))
}
fn lookup(delta: i128, cfg: Config, table: &[i64]) -> Result<(i64, i64), &'static str> {
    let index = rne(delta, cfg.score_fraction_bits - cfg.exp_fraction_bits)?;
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
        let minimum = Config::recommended_tolerance(config.exp_fraction_bits)
            .ok_or("softmax exp precision")?;
        let error_min =
            Config::required_error_budget(config.exp_fraction_bits, config.normalization_tolerance)
                .ok_or("softmax error budget")?;
        if config.probability_error_budget_q20 < error_min
            || config.probability_error_budget_q20 > (1 << PROBABILITY_FRACTION_BITS)
        {
            return Err("softmax error budget");
        }
        if config.heads == 0
            || !(1..=64).contains(&config.tokens)
            || config.score_fraction_bits != SCORE_FRACTION_BITS
            || config.probability_fraction_bits != PROBABILITY_FRACTION_BITS
            || config.exp_clip_magnitude != EXP_CLIP_MAGNITUDE
            || config.normalization_tolerance < minimum
            || config.normalization_tolerance >= (1 << 19)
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
        let cfg = self.config;
        let length = cfg.heads * cfg.tokens * cfg.tokens;
        if scores.len() != length || scores.iter().any(|&v| i128::from(v).abs() > MAX_SCORE) {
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
        let tol = Config::recommended_tolerance(10).unwrap();
        let budget = Config::required_error_budget(10, tol).unwrap();
        let cfg = Config {
            heads: 1,
            tokens: 2,
            score_fraction_bits: 51,
            exp_fraction_bits: 10,
            probability_fraction_bits: 20,
            exp_clip_magnitude: 16,
            normalization_tolerance: tol,
            probability_error_budget_q20: budget,
            output_table_sha256: [0; 32],
        };
        assert!(CausalSoftmax::new(cfg).is_ok());
        assert!(CausalSoftmax::new(Config {
            probability_error_budget_q20: budget - 1,
            ..cfg
        })
        .is_err());
        assert!(CausalSoftmax::new(Config {
            score_fraction_bits: 50,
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
    fn signed_half_even() {
        for (x, y) in [
            (-7, -4),
            (-5, -2),
            (-3, -2),
            (-1, 0),
            (1, 0),
            (3, 2),
            (5, 2),
            (7, 4),
        ] {
            assert_eq!(rne(x, 1).unwrap(), y);
        }
    }
}

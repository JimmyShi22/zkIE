use sha2::{Digest, Sha256};

const SCORE_BITS: u8 = 51;
const SELECTION_BITS: u8 = 14;
const OUTPUT_BITS: u8 = 20;
const MAX_SCORE: i128 = 1_i128 << 60;
const OUTPUT_ONE: i64 = 1 << OUTPUT_BITS;

/// Instance configuration. The caller supplies approved hashes of the exact
/// little-endian i64 tables; hashes do not certify their mathematical origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub heads: usize,
    pub tokens: usize,
    pub exp_fraction_bits: u8,
    pub selection_table_sha256: [u8; 32],
    pub output_table_sha256: [u8; 32],
}

pub struct Tables<'a> {
    pub selection: &'a [i64],
    pub output: &'a [i64],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Witness {
    /// A Q51 integer for each [head, query] row.
    pub c: Vec<i64>,
    /// The nonnegative Q14-grid offset from the row maximum.
    pub offset: Vec<u32>,
    /// Valid-entry row maximum, reused by the selection relation.
    pub maximum: Vec<i64>,
    /// Selection-table sum at the chosen offset.
    pub selection_sum: Vec<i64>,
    /// Selection-table sum at offset minus one; absent when offset is zero.
    pub previous_sum: Vec<Option<i64>>,
    /// Rounded indices and table values for all tensor positions; masked
    /// positions and absent predecessor rows use zero placeholders.
    pub selection_index: Vec<i64>,
    pub selection_value: Vec<i64>,
    pub previous_index: Vec<i64>,
    pub previous_value: Vec<i64>,
    pub output_index: Vec<i64>,
}

pub struct CausalSoftmax {
    config: Config,
}

fn table_len(bits: u8) -> Result<usize, &'static str> {
    16usize
        .checked_shl(bits.into())
        .and_then(|v| v.checked_add(1))
        .ok_or("softmax table size")
}

fn check_table(table: &[i64], bits: u8, digest: [u8; 32]) -> Result<(), &'static str> {
    if table.len() != table_len(bits)?
        || table.first() != Some(&0)
        || table.last() != Some(&OUTPUT_ONE)
        || table.iter().any(|&x| !(0..=OUTPUT_ONE).contains(&x))
        || table.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err("softmax table shape or order");
    }
    let mut hash = Sha256::new();
    for &x in table {
        hash.update(x.to_le_bytes());
    }
    let actual: [u8; 32] = hash.finalize().into();
    if actual != digest {
        return Err("softmax table digest");
    }
    Ok(())
}

/// Nearest integer, ties to even, including negative dividends.
fn rne(value: i128, shift: u8) -> Result<i128, &'static str> {
    let divisor = 1_i128.checked_shl(shift.into()).ok_or("softmax shift")?;
    let q = value.div_euclid(divisor);
    let rem = value.rem_euclid(divisor);
    let half = divisor / 2;
    Ok(q + i128::from(rem > half || (rem == half && q.rem_euclid(2) == 1)))
}

fn lookup(delta: i128, bits: u8, table: &[i64]) -> Result<i64, &'static str> {
    let index = rne(delta, SCORE_BITS - bits)?;
    if index > 0 {
        return Err("softmax positive exp index");
    }
    let lower = -(16_i128 << bits);
    if index < lower {
        return Ok(0);
    }
    let position = usize::try_from(index - lower).map_err(|_| "softmax index")?;
    table.get(position).copied().ok_or("softmax index")
}

impl CausalSoftmax {
    pub fn new(config: Config) -> Result<Self, &'static str> {
        if config.heads == 0
            || !(1..=1024).contains(&config.tokens)
            || !matches!(config.exp_fraction_bits, 10 | 12 | 14)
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
    /// Check the frozen static lookup tables without executing inference.
    pub fn validate_tables(&self, tables: Tables<'_>) -> Result<(), &'static str> {
        check_table(
            tables.selection,
            SELECTION_BITS,
            self.config.selection_table_sha256,
        )?;
        check_table(
            tables.output,
            self.config.exp_fraction_bits,
            self.config.output_table_sha256,
        )?;
        if self.config.exp_fraction_bits == SELECTION_BITS && tables.selection != tables.output {
            return Err("softmax common table");
        }
        Ok(())
    }
    /// Computes [head,query,key] causal probabilities and per-row auxiliary C.
    pub fn compute(
        &self,
        scores: &[i64],
        tables: Tables<'_>,
    ) -> Result<(Output, Witness), &'static str> {
        let cfg = self.config;
        let length = cfg.heads * cfg.tokens * cfg.tokens;
        if scores.len() != length {
            return Err("softmax score shape");
        }
        if scores.iter().any(|&v| i128::from(v).abs() > MAX_SCORE) {
            return Err("softmax score bound");
        }
        self.validate_tables(Tables {
            selection: tables.selection,
            output: tables.output,
        })?;
        let mut out = vec![0; length];
        let mut cs = Vec::with_capacity(cfg.heads * cfg.tokens);
        let mut offsets = Vec::with_capacity(cfg.heads * cfg.tokens);
        let mut maxima = Vec::with_capacity(cfg.heads * cfg.tokens);
        let mut sums = Vec::with_capacity(cfg.heads * cfg.tokens);
        let mut previous = Vec::with_capacity(cfg.heads * cfg.tokens);
        let mut selection_index = vec![0; length];
        let mut selection_value = vec![0; length];
        let mut previous_index = vec![0; length];
        let mut previous_value = vec![0; length];
        let mut output_index = vec![0; length];
        let step = 1_i128 << (SCORE_BITS - SELECTION_BITS);
        let max_offset = 16_u32 << SELECTION_BITS;
        for head in 0..cfg.heads {
            for row in 0..cfg.tokens {
                let start = (head * cfg.tokens + row) * cfg.tokens;
                let input = &scores[start..start + row + 1];
                let max = i128::from(*input.iter().max().ok_or("softmax empty row")?);
                let sum_at = |offset: u32| -> Result<i64, &'static str> {
                    let c = max + i128::from(offset) * step;
                    input.iter().try_fold(0_i64, |sum, &x| {
                        sum.checked_add(lookup(
                            i128::from(x) - c,
                            SELECTION_BITS,
                            tables.selection,
                        )?)
                        .ok_or("softmax row sum")
                    })
                };
                if sum_at(max_offset)? > OUTPUT_ONE {
                    return Err("softmax selection upper bound");
                }
                let (mut lo, mut hi) = (0, max_offset);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if sum_at(mid)? <= OUTPUT_ONE {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                let sum = sum_at(lo)?;
                let prior = if lo > 0 { Some(sum_at(lo - 1)?) } else { None };
                if sum > OUTPUT_ONE || prior.is_some_and(|value| value <= OUTPUT_ONE) {
                    return Err("softmax offset selection");
                }
                let c = max + i128::from(lo) * step;
                cs.push(i64::try_from(c).map_err(|_| "softmax C overflow")?);
                offsets.push(lo);
                maxima.push(i64::try_from(max).map_err(|_| "softmax maximum overflow")?);
                sums.push(sum);
                previous.push(prior);
                for (j, &x) in input.iter().enumerate() {
                    let delta = i128::from(x) - c;
                    selection_index[start + j] =
                        i64::try_from(rne(delta, SCORE_BITS - SELECTION_BITS)?)
                            .map_err(|_| "selection index overflow")?;
                    selection_value[start + j] = lookup(delta, SELECTION_BITS, tables.selection)?;
                    output_index[start + j] =
                        i64::try_from(rne(delta, SCORE_BITS - cfg.exp_fraction_bits)?)
                            .map_err(|_| "output index overflow")?;
                    if lo > 0 {
                        let before = delta + step;
                        previous_index[start + j] =
                            i64::try_from(rne(before, SCORE_BITS - SELECTION_BITS)?)
                                .map_err(|_| "previous index overflow")?;
                        previous_value[start + j] =
                            lookup(before, SELECTION_BITS, tables.selection)?;
                    }
                    out[start + j] = lookup(delta, cfg.exp_fraction_bits, tables.output)?;
                }
            }
        }
        Ok((
            Output(out),
            Witness {
                c: cs,
                offset: offsets,
                maximum: maxima,
                selection_sum: sums,
                previous_sum: previous,
                selection_index,
                selection_value,
                previous_index,
                previous_value,
                output_index,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_half_even_and_invalid_configuration() {
        for (x, expected) in [
            (-7, -4),
            (-5, -2),
            (-3, -2),
            (-1, 0),
            (1, 0),
            (3, 2),
            (5, 2),
            (7, 4),
        ] {
            assert_eq!(rne(x, 1).unwrap(), expected);
        }
        assert!(CausalSoftmax::new(Config {
            heads: 1,
            tokens: 0,
            exp_fraction_bits: 10,
            selection_table_sha256: [0; 32],
            output_table_sha256: [0; 32]
        })
        .is_err());
    }
}

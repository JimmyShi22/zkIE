//! Deterministic integer forward calculation for research.
//! This module does not prove any relation, authenticate the table or certify
//! its rounded exponential contents and zero boundary.

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Configuration,
    EmptyRow,
    RowTooLong,
    InvalidTable,
    Overflow,
}

/// The caller must authenticate and independently certify the table, including
/// the zero cutoff. Entries are ordered from cutoff+1 through index 0.
pub struct Config<'a> {
    pub x_fraction_bits: u32,
    pub exp_index_fraction_bits: u32,
    pub exp_output_bits: u32,
    pub output_bits: u32,
    pub zero_cutoff: i64,
    pub table: &'a [u64],
}

#[derive(Debug, PartialEq, Eq)]
pub struct Row {
    pub max: i64,
    pub index: Vec<Option<i128>>,
    pub exp: Vec<Option<u64>>,
    pub sum: u64,
    pub output: Vec<u64>,
}

/// RNE for signed numerators and positive divisors, including negative ties.
fn rne(n: i128, d: i128) -> i128 {
    let q = n.div_euclid(d);
    let r = n.rem_euclid(d);
    if r > d - r || (r == d - r && q.rem_euclid(2) != 0) {
        q + 1
    } else {
        q
    }
}

/// None denotes a masked element. Returns zero at masked output positions.
/// Arithmetic is performed in i128/u128, not in Goldilocks; this is not a
/// proof of the field bounds needed by a verifying implementation.
pub fn compute_row(c: &Config<'_>, x: &[Option<i64>]) -> Result<Row, Error> {
    if c.x_fraction_bits < c.exp_index_fraction_bits
        || c.x_fraction_bits > 62
        || c.exp_output_bits > 40
        || c.output_bits > 40
        || c.zero_cutoff >= 0
    {
        return Err(Error::Configuration);
    }
    if x.len() > 1024 {
        return Err(Error::RowTooLong);
    }
    let len = usize::try_from(-(c.zero_cutoff as i128)).map_err(|_| Error::InvalidTable)?;
    let exp_one = 1u64 << c.exp_output_bits;
    if c.table.len() != len
        || c.table.last() != Some(&exp_one)
        || c.table.iter().any(|&v| v > exp_one)
    {
        return Err(Error::InvalidTable);
    }
    let max = x.iter().flatten().copied().max().ok_or(Error::EmptyRow)?;
    let divisor = 1i128 << (c.x_fraction_bits - c.exp_index_fraction_bits);
    let mut index = Vec::with_capacity(x.len());
    let mut exp = Vec::with_capacity(x.len());
    let mut sum = 0u64;
    for item in x {
        match item {
            None => {
                index.push(None);
                exp.push(None);
            }
            Some(value) => {
                let k = rne(i128::from(*value) - i128::from(max), divisor);
                let t = if k <= i128::from(c.zero_cutoff) {
                    0
                } else {
                    let pos = usize::try_from(k - i128::from(c.zero_cutoff) - 1)
                        .map_err(|_| Error::InvalidTable)?;
                    *c.table.get(pos).ok_or(Error::InvalidTable)?
                };
                sum = sum.checked_add(t).ok_or(Error::Overflow)?;
                index.push(Some(k));
                exp.push(Some(t));
            }
        }
    }
    if sum < exp_one {
        return Err(Error::InvalidTable);
    }
    let mut output = Vec::with_capacity(x.len());
    for &t in &exp {
        let y = match t {
            None => 0,
            Some(t) => u64::try_from(rne(
                i128::from(t) * (1i128 << c.output_bits),
                i128::from(sum),
            ))
            .map_err(|_| Error::Overflow)?,
        };
        output.push(y);
    }
    Ok(Row {
        max,
        index,
        exp,
        sum,
        output,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cfg<'a>(table: &'a [u64]) -> Config<'a> {
        Config {
            x_fraction_bits: 2,
            exp_index_fraction_bits: 0,
            exp_output_bits: 4,
            output_bits: 4,
            zero_cutoff: -3,
            table,
        }
    }
    #[test]
    fn equal_and_masked_rows_follow_per_item_rounding() {
        let table = [2, 6, 16];
        let c = cfg(&table);
        assert_eq!(compute_row(&c, &[Some(0)]).unwrap().output, vec![16]);
        let row = compute_row(&c, &[Some(5), Some(5), Some(5), None]).unwrap();
        assert_eq!(row.output, vec![5, 5, 5, 0]);
        assert_eq!(row.sum, 48);
        assert_eq!(compute_row(&c, &[None]), Err(Error::EmptyRow));
    }
    #[test]
    fn ties_and_cutoff_use_quantized_index() {
        let table = [2, 6, 16];
        let c = cfg(&table);
        let row = compute_row(
            &c,
            &[Some(0), Some(-2), Some(-6), Some(-10), Some(-11), None],
        )
        .unwrap();
        assert_eq!(
            row.index,
            vec![Some(0), Some(0), Some(-2), Some(-2), Some(-3), None]
        );
        assert_eq!(
            row.exp,
            vec![Some(16), Some(16), Some(2), Some(2), Some(0), None]
        );
        assert_eq!(
            compute_row(&cfg(&[2, 6, 15]), &[Some(0)]),
            Err(Error::InvalidTable)
        );
        let extreme = Config {
            x_fraction_bits: 0,
            exp_index_fraction_bits: 0,
            ..cfg(&table)
        };
        let row = compute_row(&extreme, &[Some(i64::MAX), Some(i64::MIN)]).unwrap();
        assert_eq!(row.output, vec![16, 0]);
    }
}

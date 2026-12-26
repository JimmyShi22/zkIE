//! Instance-sized reciprocal mean relation. All sources, digit ranges and
//! zero Claims are obligations of the enclosing tensor LayerNorm.
use super::reciprocal_mean;
use crate::{builder::Builder, plan::execution::Slot};
use zkie_core::pcs::whir::Scalar;
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub features: usize,
    pub limb_bits: u8,
    pub quotient_bits: u8,
    pub reciprocal_bits: u8,
    pub carry_bits: u8,
    pub shift: u8,
}
pub struct Inputs<'a> {
    pub quotient_sum: Slot,
    pub remainder_sums: &'a [Slot],
    pub reciprocal: Slot,
    pub mean_remainder: Slot,
    pub rhs: &'a [Slot],
    pub carries: &'a [Slot],
}
/// The three public-domain arithmetic bounds must be established externally:
/// B in [0,2^reciprocal_bits), RA in [0,features), and each rhs digit in
/// [0,2^limb_bits). This relation itself does not prove source ranges.
pub fn append(g: &mut Builder, c: Config, i: &Inputs<'_>) -> Result<Vec<Slot>, &'static str> {
    if c.features < 2
        || c.features > 4096
        || c.limb_bits == 0
        || c.limb_bits > 20
        || c.shift == 0
        || c.reciprocal_bits == 0
        || c.reciprocal_bits > 32
        || i.remainder_sums.len() != usize::from(c.shift).div_ceil(usize::from(c.limb_bits))
    {
        return Err("compact reciprocal mean configuration");
    }
    let feature_bits = (usize::BITS - (c.features - 1).leading_zeros()) as u8;
    let rhs_bits = usize::from(c.reciprocal_bits) + usize::from(feature_bits);
    let mut columns = rhs_bits.div_ceil(usize::from(c.limb_bits));
    columns = columns
        .max(i.remainder_sums.len())
        .max(usize::from(c.shift / c.limb_bits) + 1);
    if columns == 0 || columns > 3 || i.rhs.len() != columns || i.carries.len() + 1 != columns {
        return Err("compact reciprocal mean shape");
    }
    let center = ((1u128 << 64) - (1u128 << 32)) / 2;
    let base = 1u128 << c.limb_bits;
    if (1u128 << c.reciprocal_bits) * (c.features as u128) >= center
        || (1u128 << (columns * usize::from(c.limb_bits))) >= center
    {
        return Err("compact reciprocal mean capacity");
    }
    let zero = g.public_constant(Scalar::new(0));
    let product = g.mul(i.reciprocal, i.mean_remainder)?;
    let mut rhs = zero;
    for (col, &digit) in i.rhs.iter().enumerate() {
        let factor = g.public_constant(Scalar::new((base as u64).pow(col as u32)));
        let term = g.mul(digit, factor)?;
        rhs = g.add_op(rhs, term)?;
    }
    let mut roots = vec![g.sub(product, rhs)?];
    let qcol = usize::from(c.shift / c.limb_bits);
    let qshift = c.shift % c.limb_bits;
    for col in 0..columns {
        let ci = if col == 0 { zero } else { i.carries[col - 1] };
        let co = if col + 1 == columns {
            zero
        } else {
            i.carries[col]
        };
        let sum = i.remainder_sums.get(col).copied().unwrap_or(zero);
        let q = if col == qcol {
            Some(i.quotient_sum)
        } else {
            None
        };
        roots.push(reciprocal_mean::append(
            g,
            reciprocal_mean::Config {
                features: c.features,
                limb_bits: c.limb_bits,
                quotient_bits: c.quotient_bits,
                carry_bits: c.carry_bits,
                quotient_shift_in_column: q.map(|_| qshift),
            },
            sum,
            q,
            i.rhs[col],
            ci,
            co,
        )?);
    }
    Ok(roots)
}

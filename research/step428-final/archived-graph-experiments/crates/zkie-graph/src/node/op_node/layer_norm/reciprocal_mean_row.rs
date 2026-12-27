//! Row mean relation for reciprocal LayerNorm. Callers must authenticate all
//! inputs, prove their specified ranges, and close all returned zero claims.
use super::reciprocal_mean;
use crate::{builder::Builder, plan::execution::Slot};
use zkie_core::pcs::whir::Scalar;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub features: usize,
    pub limb_bits: u8,
    pub quotient_bits: u8,
    pub carry_bits: u8,
    pub shift: u8,
}
pub struct Inputs<'a> {
    pub quotient_sum: Slot,
    pub remainder_sums: &'a [Slot],
    /// Two little-endian B limbs, each in [0,2^limb_bits).
    pub reciprocal: &'a [Slot],
    pub mean_remainder: Slot,
    /// Three limbs of B*RA; each range-checked to limb_bits.
    pub rhs: &'a [Slot],
    /// Two signed range-checked carries between adjacent columns.
    pub carries: &'a [Slot],
}
/// Bind B*RA to its digits and prove B*RA=2^shift sum(Z)+sum(R).
/// This alone does not bind Z/R to X/A or mean remainder to input X.
pub fn append(g: &mut Builder, c: Config, i: &Inputs<'_>) -> Result<Vec<Slot>, &'static str> {
    if c.limb_bits == 0
        || c.limb_bits > 20
        || c.shift >= 3 * c.limb_bits
        || i.remainder_sums.len() != 3
        || i.reciprocal.len() != 2
        || i.rhs.len() != 3
        || i.carries.len() != 2
    {
        return Err("reciprocal mean row shape");
    }
    let base = 1u64 << c.limb_bits;
    let max_b = (1u128 << (2 * c.limb_bits)) - 1;
    let center = ((1u128 << 64) - (1u128 << 32)) / 2;
    if c.features == 0
        || max_b * (c.features as u128 - 1) >= center
        || (1u128 << (3 * c.limb_bits)) >= center
    {
        return Err("reciprocal mean row capacity");
    }
    let zero = g.public_constant(Scalar::new(0));
    let radix = g.public_constant(Scalar::new(base));
    let high = g.mul(i.reciprocal[1], radix)?;
    let b = g.add_op(i.reciprocal[0], high)?;
    let bra = g.mul(b, i.mean_remainder)?;
    let rhs1 = g.mul(i.rhs[1], radix)?;
    let mid = g.add_op(i.rhs[0], rhs1)?;
    let radix2 = g.public_constant(Scalar::new(base * base));
    let rhs2 = g.mul(i.rhs[2], radix2)?;
    let reconstructed = g.add_op(mid, rhs2)?;
    let mut roots = vec![g.sub(bra, reconstructed)?];
    let qcol = usize::from(c.shift / c.limb_bits);
    let qshift = c.shift % c.limb_bits;
    for col in 0..3 {
        let ci = if col == 0 { zero } else { i.carries[col - 1] };
        let co = if col == 2 { zero } else { i.carries[col] };
        let term = if col == qcol {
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
                quotient_shift_in_column: term.map(|_| qshift),
            },
            i.remainder_sums[col],
            term,
            i.rhs[col],
            ci,
            co,
        )?);
    }
    Ok(roots)
}

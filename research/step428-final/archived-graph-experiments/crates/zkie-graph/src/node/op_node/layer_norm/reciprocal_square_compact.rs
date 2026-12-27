//! Shape-derived row-square limb expansion for reciprocal LayerNorm.
//! All inputs require authenticated Claims and configured range proofs.
use super::reciprocal_stats_digits;
use crate::{
    builder::Builder,
    node::op_node::limb_carry::{self, Config as CarryConfig},
    plan::execution::Slot,
};
use zkie_core::pcs::whir::Scalar;
pub struct Inputs<'a> {
    pub statistics: &'a [Slot],
    pub digits: &'a [[Slot; 3]],
    pub output: &'a [Slot],
    pub carries: &'a [Slot],
}
/// Order: Z²; ZR for each remainder limb; then upper triangular R_l R_m.
pub fn append(
    g: &mut Builder,
    shift: u8,
    limb_bits: u8,
    i: &Inputs<'_>,
) -> Result<Vec<Slot>, &'static str> {
    if shift == 0 || limb_bits == 0 || limb_bits > 20 {
        return Err("reciprocal square compact precision");
    }
    let r = usize::from(shift).div_ceil(usize::from(limb_bits));
    if r == 0
        || r > 4
        || i.output.is_empty()
        || i.output.len() > 16
        || i.carries.len() + 1 != i.output.len()
    {
        return Err("reciprocal square compact shape");
    }
    let n = 1 + r + r * (r + 1) / 2;
    if i.statistics.len() != n || i.digits.len() != n {
        return Err("reciprocal square compact statistics");
    }
    let mut roots = reciprocal_stats_digits::append(g, limb_bits, i.statistics, i.digits)?;
    let mut terms: Vec<Vec<(Slot, u8)>> = vec![Vec::new(); i.output.len()];
    let width = usize::from(limb_bits);
    let mut push = |stat: usize, offset: usize| -> Result<(), &'static str> {
        for d in 0..3 {
            let bit = offset + width * d;
            let col = bit / width;
            if col >= terms.len() {
                return Err("reciprocal square compact width");
            }
            terms[col].push((i.digits[stat][d], (bit % width) as u8));
        }
        Ok(())
    };
    push(0, 2 * usize::from(shift))?;
    for k in 0..r {
        push(1 + k, usize::from(shift) + 1 + width * k)?;
    }
    let triangle = |a: usize, b: usize| {
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        1 + r + a * r - a * (a.saturating_sub(1)) / 2 + (b - a)
    };
    for a in 0..r {
        for b in 0..r {
            push(triangle(a, b), width * (a + b))?;
        }
    }
    let zero = g.public_constant(Scalar::new(0));
    for (col, entries) in terms.iter().enumerate() {
        let entries = if entries.is_empty() {
            vec![(zero, 0)]
        } else {
            entries.clone()
        };
        let shifts = entries.iter().map(|x| x.1).collect();
        let slots: Vec<_> = entries.iter().map(|x| x.0).collect();
        let ci = if col == 0 { zero } else { i.carries[col - 1] };
        let co = if col + 1 == i.output.len() {
            zero
        } else {
            i.carries[col]
        };
        roots.push(limb_carry::append(
            g,
            &CarryConfig {
                limb_bits,
                carry_bits: 30,
                term_shifts: shifts,
            },
            &slots,
            i.output[col],
            ci,
            co,
        )?);
    }
    Ok(roots)
}

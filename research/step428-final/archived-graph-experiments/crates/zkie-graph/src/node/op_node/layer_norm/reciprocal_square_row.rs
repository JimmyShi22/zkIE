//! Row-level limb expansion of B² sum((X-A)²), using the already computed
//! Z², ZR and symmetric R_l R_m statistics. Source and range Claims remain
//! the enclosing Tensor LayerNorm's responsibility.
use super::reciprocal_stats_digits;
use crate::{
    builder::Builder,
    node::op_node::limb_carry::{self, Config as CarryConfig},
    plan::execution::Slot,
};

pub struct Inputs<'a> {
    /// Order: Z², ZR0, ZR1, ZR2, R0², R0R1, R0R2, R1², R1R2, R2².
    pub statistics: &'a [Slot],
    pub digits: &'a [[Slot; 3]],
    pub output: &'a [Slot],
    pub carries: &'a [Slot],
}
/// Append signed digit reconstruction and 12 radix columns for the instance
/// shift, using limb width 20. This is experimental and does not prove its inputs' origin.
pub fn append(g: &mut Builder, shift: u8, i: &Inputs<'_>) -> Result<Vec<Slot>, &'static str> {
    if shift == 0
        || usize::from(shift) * 2 + 40 >= 240
        || i.statistics.len() != 10
        || i.digits.len() != 10
        || i.output.len() != 12
        || i.carries.len() != 11
    {
        return Err("reciprocal square row shape");
    }
    let mut roots = reciprocal_stats_digits::append(g, 20, i.statistics, i.digits)?;
    let mut terms: Vec<Vec<(Slot, u8)>> = vec![Vec::new(); 12];
    let mut push = |stat: usize, shift: usize| -> Result<(), &'static str> {
        for d in 0..3 {
            let bit = shift + 20 * d;
            let col = bit / 20;
            if col >= 12 {
                return Err("reciprocal square row width");
            }
            terms[col].push((i.digits[stat][d], (bit % 20) as u8));
        }
        Ok(())
    };
    push(0, 2 * usize::from(shift))?;
    for k in 0..3 {
        push(1 + k, usize::from(shift) + 1 + 20 * k)?;
    }
    let symmetric = [[4, 5, 6], [5, 7, 8], [6, 8, 9]];
    for a in 0..3 {
        for b in 0..3 {
            push(symmetric[a][b], 20 * (a + b))?;
        }
    }
    let zero = g.public_constant(zkie_core::pcs::whir::Scalar::new(0));
    for (col, entries) in terms.iter().enumerate() {
        let entries = if entries.is_empty() {
            vec![(zero, 0)]
        } else {
            entries.clone()
        };
        let shifts = entries.iter().map(|x| x.1).collect();
        let slots: Vec<_> = entries.iter().map(|x| x.0).collect();
        let ci = if col == 0 { zero } else { i.carries[col - 1] };
        let co = if col == 11 { zero } else { i.carries[col] };
        roots.push(limb_carry::append(
            g,
            &CarryConfig {
                limb_bits: 20,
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

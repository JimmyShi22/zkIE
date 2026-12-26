//! Bind a row-square expansion to B² and squared-deviation limbs. Callers
//! authenticate every input, prove required ranges and close all zero Claims.
use crate::{
    builder::Builder,
    node::op_node::limb_carry::{self, ProductConfig},
    plan::execution::Slot,
};
use zkie_core::pcs::whir::Scalar;

/// Output may be shorter than the product workspace: omitted high limbs are
/// constrained to zero. Extra output limbs are also constrained to zero.
pub fn append(
    g: &mut Builder,
    limb_bits: u8,
    carry_bits: u8,
    b_squared: &[Slot],
    squared_deviations: &[Slot],
    output: &[Slot],
    carries: &[Slot],
) -> Result<Vec<Slot>, &'static str> {
    let n = b_squared
        .len()
        .checked_add(squared_deviations.len())
        .ok_or("reciprocal square product shape")?;
    if b_squared.is_empty()
        || squared_deviations.is_empty()
        || output.is_empty()
        || carries.len() + 1 != n
    {
        return Err("reciprocal square product shape");
    }
    let zero = g.public_constant(Scalar::new(0));
    let mut roots = Vec::new();
    for col in 0..n {
        let mut left = Vec::new();
        let mut right = Vec::new();
        for (i, &b) in b_squared.iter().enumerate() {
            if col >= i && col - i < squared_deviations.len() {
                left.push(b);
                right.push(squared_deviations[col - i]);
            }
        }
        if left.is_empty() {
            left.push(zero);
            right.push(zero);
        }
        let ci = if col == 0 { zero } else { carries[col - 1] };
        let co = if col + 1 == n { zero } else { carries[col] };
        let digit = output.get(col).copied().unwrap_or(zero);
        roots.push(limb_carry::append_product(
            g,
            ProductConfig {
                limb_bits,
                carry_bits,
                terms: left.len(),
            },
            &left,
            &right,
            digit,
            ci,
            co,
        )?);
    }
    for &digit in output.iter().skip(n) {
        roots.push(g.sub(digit, zero)?);
    }
    Ok(roots)
}

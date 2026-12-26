//! Bind the row-square expansion to the same B² and squared-deviation limbs.
//! Callers must range-check every input and close all returned zero Claims.
use crate::{
    builder::Builder,
    node::op_node::limb_carry::{self, ProductConfig},
    plan::execution::Slot,
};
use zkie_core::pcs::whir::Scalar;
pub fn append(
    g: &mut Builder,
    b_squared: &[Slot],
    squared_deviations: &[Slot],
    output: &[Slot],
    carries: &[Slot],
) -> Result<Vec<Slot>, &'static str> {
    if b_squared.len() != 4
        || squared_deviations.len() != 7
        || output.len() != 12
        || carries.len() != 10
    {
        return Err("reciprocal square product shape");
    }
    let zero = g.public_constant(Scalar::new(0));
    let mut roots = Vec::new();
    for col in 0..11 {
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
        let co = if col == 10 { zero } else { carries[col] };
        roots.push(limb_carry::append_product(
            g,
            ProductConfig {
                limb_bits: 20,
                carry_bits: 23,
                terms: left.len(),
            },
            &left,
            &right,
            output[col],
            ci,
            co,
        )?);
    }
    roots.push(g.sub(output[11], zero)?);
    Ok(roots)
}

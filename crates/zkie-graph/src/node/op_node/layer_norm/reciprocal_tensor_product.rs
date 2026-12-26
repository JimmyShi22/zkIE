//! Connect split reciprocal Compute outputs to caller-owned quotient and
//! remainder-limb tensors. Input ranges and every zero Claim must be closed
//! by the enclosing tensor LayerNorm relation.
use crate::{builder::Builder, node::op_node::rescale::reciprocal_product, plan::execution::Slot};
use zkie_core::pcs::whir::Scalar;

pub struct Inputs {
    pub centered: Slot,
    pub multiplier: Slot,
    pub quotient: Slot,
    pub remainder: [Slot; 3],
    pub middle_low: Slot,
    pub middle_high: Slot,
}
/// For two-limb-crossing splits, represent R = r0 + 2^w*r1 + 2^(2w)*r2.
/// The caller checks r0/r1/r2 and the middle fragments' exact ranges and
/// authenticates centered input, multiplier, and quotient/remainder Claims.
pub fn append(
    g: &mut Builder,
    cfg: reciprocal_product::Config,
    limb_bits: u8,
    i: Inputs,
) -> Result<Vec<Slot>, &'static str> {
    cfg.validate()?;
    if limb_bits == 0
        || limb_bits > 20
        || cfg.split_bits <= limb_bits
        || cfg.split_bits >= 2 * limb_bits
    {
        return Err("reciprocal remainder split");
    }
    let k = cfg
        .input_fraction_bits
        .checked_add(cfg.multiplier_fraction_bits)
        .and_then(|v| v.checked_sub(cfg.output_fraction_bits))
        .ok_or("reciprocal remainder precision")?;
    if k <= 2 * limb_bits || k > 3 * limb_bits {
        return Err("reciprocal remainder width");
    }
    let part = reciprocal_product::append(g, i.centered, i.multiplier, cfg)?;
    let base = g.public_constant(Scalar::new(1u64 << limb_bits));
    let a = g.mul(i.middle_low, base)?;
    let low = g.add_op(i.remainder[0], a)?;
    let upper_shift = 2 * limb_bits - cfg.split_bits;
    let high_base = g.public_constant(Scalar::new(1u64 << upper_shift));
    let a = g.mul(i.remainder[2], high_base)?;
    let high = g.add_op(i.middle_high, a)?;
    let low_bits = cfg.split_bits - limb_bits;
    let middle_base = g.public_constant(Scalar::new(1u64 << low_bits));
    let a = g.mul(i.middle_high, middle_base)?;
    let middle = g.add_op(i.middle_low, a)?;
    Ok(vec![
        g.sub(part.quotient, i.quotient)?,
        g.sub(part.remainder_low, low)?,
        g.sub(part.remainder_high, high)?,
        g.sub(i.remainder[1], middle)?,
        part.multiplier_guard,
    ])
}

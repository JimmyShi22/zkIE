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
fn append_split_relation(
    g: &mut Builder,
    cfg: reciprocal_product::Config,
    limb_bits: u8,
    centered: Slot,
    multiplier: Slot,
    remainder: [Slot; 3],
    middle: [Slot; 2],
) -> Result<(Slot, Vec<Slot>), &'static str> {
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
    let part = reciprocal_product::append(g, centered, multiplier, cfg)?;
    let base = g.public_constant(Scalar::new(1u64 << limb_bits));
    let a = g.mul(middle[0], base)?;
    let low = g.add_op(remainder[0], a)?;
    let high_base = g.public_constant(Scalar::new(1u64 << (2 * limb_bits - cfg.split_bits)));
    let a = g.mul(remainder[2], high_base)?;
    let high = g.add_op(middle[1], a)?;
    let middle_base = g.public_constant(Scalar::new(1u64 << (cfg.split_bits - limb_bits)));
    let a = g.mul(middle[1], middle_base)?;
    let middle_value = g.add_op(middle[0], a)?;
    Ok((
        part.quotient,
        vec![
            g.sub(part.remainder_low, low)?,
            g.sub(part.remainder_high, high)?,
            g.sub(remainder[1], middle_value)?,
            part.multiplier_guard,
        ],
    ))
}
pub fn append(
    g: &mut Builder,
    cfg: reciprocal_product::Config,
    limb_bits: u8,
    i: Inputs,
) -> Result<Vec<Slot>, &'static str> {
    let (quotient, mut roots) = append_split_relation(
        g,
        cfg,
        limb_bits,
        i.centered,
        i.multiplier,
        i.remainder,
        [i.middle_low, i.middle_high],
    )?;
    roots.insert(0, g.sub(quotient, i.quotient)?);
    Ok(roots)
}

fn append_direct_relation(
    g: &mut Builder,
    cfg: zkie_core::protocols::division::constant_floor::Config,
    limb_bits: u8,
    centered: Slot,
    multiplier: Slot,
    remainder: [Slot; 3],
) -> Result<(Slot, Vec<Slot>), &'static str> {
    cfg.validate()?;
    if limb_bits == 0 || limb_bits > 20 || cfg.shift == 0 || cfg.shift > limb_bits {
        return Err("direct reciprocal remainder width");
    }
    let product = g.mul(centered, multiplier)?;
    let quotient = g.floor_div_const(product, cfg)?;
    let scale = g.public_constant(Scalar::new(1u64 << cfg.shift));
    let product_q = g.mul(quotient, scale)?;
    let r = g.sub(product, product_q)?;
    let zero = g.public_constant(Scalar::new(0));
    Ok((
        quotient,
        vec![
            g.sub(r, remainder[0])?,
            g.sub(remainder[1], zero)?,
            g.sub(remainder[2], zero)?,
        ],
    ))
}
pub fn append_direct(
    g: &mut Builder,
    cfg: zkie_core::protocols::division::constant_floor::Config,
    limb_bits: u8,
    centered: Slot,
    multiplier: Slot,
    quotient: Slot,
    remainder: [Slot; 3],
) -> Result<Vec<Slot>, &'static str> {
    let (produced, mut roots) =
        append_direct_relation(g, cfg, limb_bits, centered, multiplier, remainder)?;
    roots.insert(0, g.sub(produced, quotient)?);
    Ok(roots)
}

/// Return the actual quotient producer; callers must route all consumer claims to it.
pub fn append_virtual_configured(
    g: &mut Builder,
    strategy: super::reciprocal_strategy::Strategy,
    limb_bits: u8,
    centered: Slot,
    multiplier: Slot,
    remainder: [Slot; 3],
    middle: Option<[Slot; 2]>,
) -> Result<(Slot, Vec<Slot>), &'static str> {
    match strategy {
        super::reciprocal_strategy::Strategy::Direct(cfg) => {
            if middle.is_some() {
                return Err("direct reciprocal fragments");
            }
            append_direct_relation(g, cfg, limb_bits, centered, multiplier, remainder)
        }
        super::reciprocal_strategy::Strategy::Split(cfg) => append_split_relation(
            g,
            cfg,
            limb_bits,
            centered,
            multiplier,
            remainder,
            middle.ok_or("split reciprocal fragments")?,
        ),
    }
}
/// Build quotient and remainder producers. Their consumer and range Claims
/// must be routed back to these outputs by the enclosing graph.
pub fn append_outputs_configured(
    g: &mut Builder,
    strategy: super::reciprocal_strategy::Strategy,
    limb_bits: u8,
    centered: Slot,
    multiplier: Slot,
    middle: Option<[Slot; 2]>,
) -> Result<(Slot, Vec<Option<Slot>>, Vec<Slot>), &'static str> {
    match strategy {
        super::reciprocal_strategy::Strategy::Direct(cfg) => {
            cfg.validate()?;
            if middle.is_some() || limb_bits == 0 || cfg.shift > limb_bits {
                return Err("direct reciprocal output shape");
            }
            let product = g.mul(centered, multiplier)?;
            let q = g.floor_div_const(product, cfg)?;
            let scale = g.public_constant(Scalar::new(1u64 << cfg.shift));
            let scaled = g.mul(q, scale)?;
            let remainder = g.sub(product, scaled)?;
            Ok((q, vec![Some(remainder)], Vec::new()))
        }
        super::reciprocal_strategy::Strategy::Split(cfg) => {
            cfg.validate()?;
            if limb_bits == 0
                || limb_bits > 20
                || cfg.split_bits <= limb_bits
                || cfg.split_bits >= 2 * limb_bits
            {
                return Err("reciprocal remainder split");
            }
            let shift = cfg
                .input_fraction_bits
                .checked_add(cfg.multiplier_fraction_bits)
                .and_then(|v| v.checked_sub(cfg.output_fraction_bits))
                .ok_or("reciprocal remainder precision")?;
            if shift <= 2 * limb_bits || shift > 3 * limb_bits {
                return Err("reciprocal remainder width");
            }
            let [low, high] = middle.ok_or("split reciprocal fragments")?;
            let part = reciprocal_product::append(g, centered, multiplier, cfg)?;
            let zero = g.public_constant(Scalar::new(0));
            let scaled_low = g.weighted_add(zero, low, 1u64 << limb_bits)?;
            let r0 = g.sub(part.remainder_low, scaled_low)?;

            let r2 = g.scaled_difference(
                part.remainder_high,
                high,
                1u64 << (2 * limb_bits - cfg.split_bits),
            )?;
            Ok((
                part.quotient,
                vec![Some(r0), None, Some(r2)],
                vec![part.multiplier_guard],
            ))
        }
    }
}
/// Select the implementation from the already checked instance strategy.
/// Split-only middle fragments must not be supplied to the direct path.
pub fn append_configured(
    g: &mut Builder,
    strategy: super::reciprocal_strategy::Strategy,
    limb_bits: u8,
    centered: Slot,
    multiplier: Slot,
    quotient: Slot,
    remainder: [Slot; 3],
    middle: Option<[Slot; 2]>,
) -> Result<Vec<Slot>, &'static str> {
    match strategy {
        super::reciprocal_strategy::Strategy::Direct(cfg) => {
            if middle.is_some() {
                return Err("direct reciprocal fragments");
            }
            append_direct(g, cfg, limb_bits, centered, multiplier, quotient, remainder)
        }
        super::reciprocal_strategy::Strategy::Split(cfg) => {
            let [middle_low, middle_high] = middle.ok_or("split reciprocal fragments")?;
            append(
                g,
                cfg,
                limb_bits,
                Inputs {
                    centered,
                    multiplier,
                    quotient,
                    remainder,
                    middle_low,
                    middle_high,
                },
            )
        }
    }
}

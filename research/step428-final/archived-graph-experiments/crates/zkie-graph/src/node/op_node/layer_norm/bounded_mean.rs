//! Conditional row mean relation for an already bounded Euclidean division.
//!
//! The caller must authenticate, range-constrain and bind every input to the
//! same row-shared divisor and division witnesses. This plan alone does not
//! establish those prerequisites, and is not a complete LayerNorm proof.
use crate::{builder::Builder, plan::execution::Slot, plan::runtime::Plan};
use zkie_core::{pcs::whir::Scalar, protocols::division::constant_divisor};

pub struct BoundedMeanPlan {
    pub plan: Plan,
    pub quotients: Vec<Slot>,
    pub remainders: Vec<Slot>,
    pub divisor: Slot,
    pub root: Slot,
}
/// Construct the bounded row-sum check. Inputs use a shared row divisor,
/// |quotient| < 2^17 and 0 <= remainder < divisor < 3*2^44.
pub fn build(chunks: usize, feature_bits: u8) -> Result<BoundedMeanPlan, &'static str> {
    let mut g = Builder::new();
    let quotients: Vec<_> = (0..chunks).map(|_| g.terminal()).collect();
    let remainders: Vec<_> = (0..chunks).map(|_| g.terminal()).collect();
    let divisor = g.terminal();
    let root = append(&mut g, &quotients, &remainders, divisor, feature_bits)?;
    let plan = g.finish(root, true)?;
    Ok(BoundedMeanPlan {
        plan,
        quotients,
        remainders,
        divisor,
        root,
    })
}
/// Append the row check to a caller-owned tensor graph. The caller binds and
/// proves the documented per-item inputs and the shared divisor.
pub fn append(
    g: &mut Builder,
    quotients: &[Slot],
    remainders: &[Slot],
    divisor: Slot,
    feature_bits: u8,
) -> Result<Slot, &'static str> {
    let chunks = quotients.len();
    if remainders.len() != chunks {
        return Err("mean chunks");
    }
    if chunks == 0 || feature_bits == 0 || feature_bits > 16 {
        return Err("mean layout");
    }
    let features = chunks
        .checked_mul(1usize << feature_bits)
        .ok_or("mean shape")?;
    if features < 2 || features >= (1 << 20) {
        return Err("mean features");
    }
    // The relation assumes the documented input bounds. Without this
    // check the row product and remainder sum could wrap the field.
    let centered = ((1u128 << 64) - (1u128 << 32)) / 2;
    let n = features as u128;
    if 2 * n * (3u128 << 44) + n >= centered || n * (1u128 << 17) >= centered {
        return Err("mean field capacity");
    }
    // The interval [0, features] fits within this power-of-two range.
    let bits = (usize::BITS - features.leading_zeros()) as u8;
    let gate = |divisor: u32| constant_divisor::Config {
        divisor,
        numerator_min: 0,
        numerator_bits: bits,
        quotient_min: 0,
        quotient_bits: 1,
    };
    gate(features as u32).validate()?;
    gate((features + 1) as u32).validate()?;
    let mut sum_q = None;
    let mut sum_r = None;
    for (&q, &r) in quotients.iter().zip(remainders) {
        let mut qsum = q;
        let mut rsum = r;
        for bit in 0..feature_bits {
            qsum = g.sum(qsum, bit)?;
            rsum = g.sum(rsum, bit)?;
        }
        sum_q = Some(match sum_q {
            None => qsum,
            Some(prev) => g.add_op(prev, qsum)?,
        });
        sum_r = Some(match sum_r {
            None => rsum,
            Some(prev) => g.add_op(prev, rsum)?,
        });
    }
    let zero = g.public_constant(Scalar::new(0));
    let qsum = sum_q.ok_or("mean chunks")?;
    let minus_q = g.sub(zero, qsum)?;
    let q_check = g.floor_divisor(minus_q, gate((features + 1) as u32))?;
    let product = g.mul(divisor, qsum)?;
    let rem = g.add_op(product, sum_r.ok_or("mean chunks")?)?;
    let r_check = g.floor_divisor(rem, gate(features as u32))?;
    let root = g.add_op(q_check, r_check)?;
    Ok(root)
}

//! Signed row-statistic decomposition. Source Claims and per-digit signed
//! range proofs must be supplied by the enclosing tensor relation.
use crate::{builder::Builder, plan::execution::Slot};
use zkie_core::pcs::whir::Scalar;

/// Three signed little-endian limbs for each row statistic. Digits must each
/// lie in [-2^limb_bits, 2^limb_bits); their reconstruction is bounded below
/// the field midpoint and hence denotes a unique signed integer.
pub fn append(
    g: &mut Builder,
    limb_bits: u8,
    stats: &[Slot],
    digits: &[[Slot; 3]],
) -> Result<Vec<Slot>, &'static str> {
    if limb_bits == 0 || limb_bits > 20 || stats.is_empty() || stats.len() != digits.len() {
        return Err("reciprocal statistic digits configuration");
    }
    let base = 1u64 << limb_bits;
    let magnitude = (base as u128) * ((base as u128) * (base as u128) + (base as u128) + 1);
    let center = ((1u128 << 64) - (1u128 << 32)) / 2;
    if magnitude >= center {
        return Err("reciprocal statistic digits capacity");
    }
    let b = g.public_constant(Scalar::new(base));
    let b2 = g.public_constant(Scalar::new(base * base));
    let mut roots = Vec::with_capacity(stats.len());
    for (&stat, d) in stats.iter().zip(digits) {
        let mid = g.mul(d[1], b)?;
        let high = g.mul(d[2], b2)?;
        let sum = g.add_op(d[0], mid)?;
        let sum = g.add_op(sum, high)?;
        roots.push(g.sub(stat, sum)?);
    }
    Ok(roots)
}

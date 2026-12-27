//! Compose variance-numerator and reciprocal-bound relations around the same
//! native variance limbs. Input sources and root Claims remain caller duties.
use super::{reciprocal_adjacent, reciprocal_variance};
use crate::{builder::Builder, plan::execution::Slot};
use num_bigint::BigUint;

/// Derive J from a frozen reciprocal instance; no samples are involved.
pub fn target(
    config: reciprocal_variance::Config,
    reciprocal_fraction_bits: u8,
    limbs: usize,
) -> Result<Vec<u64>, &'static str> {
    if reciprocal_fraction_bits > 30
        || config.limb_bits == 0
        || config.limb_bits > 20
        || limbs == 0
        || limbs > 32
    {
        return Err("reciprocal target precision");
    }
    let mut value = BigUint::from(config.features)
        * BigUint::from(config.features)
        * BigUint::from(config.epsilon_denominator);
    value <<= 2 * (usize::from(config.input_fraction_bits) + usize::from(reciprocal_fraction_bits));
    let mask = (BigUint::from(1u8) << config.limb_bits) - BigUint::from(1u8);
    let mut out = Vec::with_capacity(limbs);
    for _ in 0..limbs {
        out.push(
            (&value & &mask)
                .to_u64_digits()
                .first()
                .copied()
                .unwrap_or(0),
        );
        value >>= config.limb_bits;
    }
    if value != BigUint::from(0u8) {
        return Err("reciprocal target width");
    }
    Ok(out)
}

pub fn append(
    graph: &mut Builder,
    variance_config: reciprocal_variance::Config,
    variance: &reciprocal_variance::Inputs<'_>,
    reciprocal_fraction_bits: u8,
    bound_config: &reciprocal_adjacent::Config,
    bound: &reciprocal_adjacent::Inputs<'_>,
) -> Result<Vec<Slot>, &'static str> {
    if variance.variance != bound.variance || variance_config.limb_bits != bound_config.limb_bits {
        return Err("reciprocal variance identity");
    }
    if target(
        variance_config,
        reciprocal_fraction_bits,
        bound_config.target.len(),
    )? != bound_config.target
    {
        return Err("reciprocal target mismatch");
    }
    let mut roots = reciprocal_adjacent::append(graph, bound_config, bound)?;
    roots.extend(reciprocal_variance::append(
        graph,
        variance_config,
        variance,
    )?);
    Ok(roots)
}

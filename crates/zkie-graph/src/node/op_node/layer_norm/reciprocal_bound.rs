//! Compose variance-numerator and reciprocal-bound relations around the same
//! native variance limbs. Input sources and root Claims remain caller duties.
use super::{reciprocal_adjacent, reciprocal_variance};
use crate::{builder::Builder, plan::execution::Slot};
use num_bigint::BigUint;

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
    if reciprocal_fraction_bits > 30 || bound_config.limb_bits == 0 || bound_config.limb_bits > 20 {
        return Err("reciprocal target precision");
    }
    let mut target = BigUint::from(variance_config.features)
        * BigUint::from(variance_config.features)
        * BigUint::from(variance_config.epsilon_denominator);
    target <<= 2
        * (usize::from(variance_config.input_fraction_bits)
            + usize::from(reciprocal_fraction_bits));
    let mask = (BigUint::from(1u8) << bound_config.limb_bits) - BigUint::from(1u8);
    for &digit in &bound_config.target {
        let expected = (&target & &mask)
            .to_u64_digits()
            .first()
            .copied()
            .unwrap_or(0);
        if digit != expected {
            return Err("reciprocal target mismatch");
        }
        target >>= bound_config.limb_bits;
    }
    if target != BigUint::from(0u8) {
        return Err("reciprocal target width");
    }
    let mut roots = reciprocal_adjacent::append(graph, bound_config, bound)?;
    roots.extend(reciprocal_variance::append(
        graph,
        variance_config,
        variance,
    )?);
    Ok(roots)
}

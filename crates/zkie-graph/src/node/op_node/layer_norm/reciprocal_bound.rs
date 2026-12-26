//! Compose variance-numerator and reciprocal-bound relations around the same
//! native variance limbs. Input sources and root Claims remain caller duties.
use super::{reciprocal_adjacent, reciprocal_variance};
use crate::{builder::Builder, plan::execution::Slot};

pub fn append(
    graph: &mut Builder,
    variance_config: reciprocal_variance::Config,
    variance: &reciprocal_variance::Inputs<'_>,
    bound_config: &reciprocal_adjacent::Config,
    bound: &reciprocal_adjacent::Inputs<'_>,
) -> Result<Vec<Slot>, &'static str> {
    if variance.variance != bound.variance || variance_config.limb_bits != bound_config.limb_bits {
        return Err("reciprocal variance identity");
    }
    let mut roots = reciprocal_adjacent::append(graph, bound_config, bound)?;
    roots.extend(reciprocal_variance::append(
        graph,
        variance_config,
        variance,
    )?);
    Ok(roots)
}

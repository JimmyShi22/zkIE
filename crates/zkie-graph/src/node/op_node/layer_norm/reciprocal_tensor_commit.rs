//! Experimental deduplicated source commitments. No range or relation proof is
//! established here; input claims must still be routed to their producer.
use super::{
    reciprocal_instance::Frozen,
    reciprocal_tensor_plan::TensorPlan,
    reciprocal_tensor_sources::{self, Layout, Source},
    reciprocal_tensor_witness::TensorWitness,
};
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData};
pub struct SourceCommitments {
    pub roots: HashMap<Source, Commitment>,
    pub data: HashMap<Source, ProverData>,
}
/// Static sources must be supplied by the model's already authenticated roots.
/// Dynamic sources are committed once in their own native PCS domain.
pub fn prepare(
    backend: &Backend,
    plan: &TensorPlan,
    instance: &Frozen,
    w: &TensorWitness,
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
    static_data: &HashMap<Source, (Commitment, ProverData)>,
) -> Result<SourceCommitments, &'static str> {
    let layout = Layout::new(plan)?;
    let sources = layout.all_sources();
    let mut roots = HashMap::new();
    let mut data = HashMap::new();
    for source in sources {
        if matches!(
            source,
            Source::Input(_) | Source::Normalized(_) | Source::Remainder(_, _)
        ) {
            continue;
        }
        let spec = reciprocal_tensor_sources::specification(plan, instance, source)?;
        let values = reciprocal_tensor_sources::commitment_values(
            plan, instance, w, x, gamma, beta, source,
        )?;
        let variables = spec.variables.max(Backend::minimum_num_variables());
        if values.len() != 1usize << variables {
            return Err("reciprocal source commitment shape");
        }
        let (root, opening) = if spec.is_static {
            static_data
                .get(&source)
                .ok_or("reciprocal static source")?
                .clone()
        } else {
            let b = backend
                .with_num_variables(variables)
                .map_err(|_| "reciprocal source backend")?;
            b.commit(&values, &mut b.context())
                .map_err(|_| "reciprocal source commit")?
        };
        roots.insert(source, root);
        data.insert(source, opening);
    }
    if static_data.keys().any(|s| {
        !roots.contains_key(s)
            || !reciprocal_tensor_sources::specification(plan, instance, *s)
                .map(|x| x.is_static)
                .unwrap_or(false)
    }) {
        return Err("unexpected reciprocal static source");
    }
    Ok(SourceCommitments { roots, data })
}
/// Portable root order is defined by the verifier-owned semantic source layout.
pub fn ordered_roots(
    plan: &TensorPlan,
    roots: &HashMap<Source, Commitment>,
) -> Result<Vec<Commitment>, &'static str> {
    let sources: Vec<_> = Layout::new(plan)?
        .all_sources()
        .into_iter()
        .filter(|s| {
            !matches!(
                s,
                Source::Input(_) | Source::Normalized(_) | Source::Remainder(_, _)
            )
        })
        .collect();
    if sources.len() != roots.len() {
        return Err("reciprocal root count");
    }
    sources
        .iter()
        .map(|s| roots.get(s).cloned().ok_or("reciprocal source root"))
        .collect()
}
pub fn map_roots(
    plan: &TensorPlan,
    roots: &[Commitment],
) -> Result<HashMap<Source, Commitment>, &'static str> {
    let sources: Vec<_> = Layout::new(plan)?
        .all_sources()
        .into_iter()
        .filter(|s| {
            !matches!(
                s,
                Source::Input(_) | Source::Normalized(_) | Source::Remainder(_, _)
            )
        })
        .collect();
    if sources.len() != roots.len() {
        return Err("reciprocal root count");
    }
    Ok(sources.into_iter().zip(roots.iter().cloned()).collect())
}

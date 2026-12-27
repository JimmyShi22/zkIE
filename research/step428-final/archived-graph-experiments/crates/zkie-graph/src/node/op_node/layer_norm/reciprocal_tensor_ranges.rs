//! Experimental native-source range proofs for reciprocal Tensor LayerNorm.
//! The caller must authenticate model sources, prove relation roots, and close
//! every claim. These proofs alone do not establish LayerNorm correctness.
use super::{
    reciprocal_instance::Frozen,
    reciprocal_tensor_commit::SourceCommitments,
    reciprocal_tensor_plan::TensorPlan,
    reciprocal_tensor_sources::{self, Layout, Source},
    reciprocal_tensor_witness::TensorWitness,
};
use crate::{
    node::data_node::{whir_open, whir_verify},
    DataKind,
};
use p3_field::PrimeField64;
use std::collections::HashMap;
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar},
    protocols::{
        opening::{OpeningBoundary, OpeningRole},
        range,
    },
};
struct Boundary;
impl OpeningBoundary for Boundary {
    fn open(
        &self,
        b: &Backend,
        role: OpeningRole,
        r: &Commitment,
        d: ProverData,
        p: &Vec<Scalar>,
        c: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        whir_open(
            b,
            match role {
                OpeningRole::Static => DataKind::Static,
                OpeningRole::Dynamic => DataKind::Dynamic,
            },
            r,
            d,
            p,
            c,
        )
    }
    fn verify(
        &self,
        b: &Backend,
        role: OpeningRole,
        r: &Commitment,
        p: &Vec<Scalar>,
        v: &Scalar,
        o: &Opening,
        c: &mut Context,
    ) -> Result<(), &'static str> {
        whir_verify(
            b,
            match role {
                OpeningRole::Static => DataKind::Static,
                OpeningRole::Dynamic => DataKind::Dynamic,
            },
            r,
            p,
            v,
            o,
            c,
        )
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
enum Item {
    Implied,
    Bound(range::Proof),
    Virtual(range::VirtualProof),
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    items: Vec<Item>,
}
pub(crate) fn scope(
    plan: &TensorPlan,
    instance: &Frozen,
    roots: &HashMap<Source, Commitment>,
    binding: &[u8],
) -> Result<(Vec<Source>, Vec<u8>), &'static str> {
    if binding.is_empty() {
        return Err("reciprocal range binding");
    }
    let sources = Layout::new(plan)?.all_sources();
    if roots.len()
        != sources
            .iter()
            .filter(|s| !reciprocal_tensor_sources::is_virtual(plan, **s))
            .count()
    {
        return Err("reciprocal range source count");
    }
    let mut b = Vec::new();
    b.extend_from_slice(b"reciprocal-tensor-ranges-v9");
    b.extend_from_slice(&(binding.len() as u64).to_le_bytes());
    b.extend_from_slice(binding);
    b.extend_from_slice(&plan.frozen_identity(instance)?);
    for &s in &sources {
        b.extend_from_slice(&s.bytes());
        if reciprocal_tensor_sources::is_virtual(plan, s) {
            b.extend_from_slice(&0u64.to_le_bytes());
        } else {
            let v = bincode::serialize(roots.get(&s).ok_or("reciprocal range root")?)
                .map_err(|_| "reciprocal range root encoding")?;
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(&v);
        }
    }
    Ok((sources, b))
}
fn signed(v: Scalar) -> Result<i64, &'static str> {
    const P: u64 = 18446744069414584321;
    let x = v.as_canonical_u64();
    let x = if x > P / 2 {
        i128::from(x) - i128::from(P)
    } else {
        i128::from(x)
    };
    i64::try_from(x).map_err(|_| "reciprocal range scalar")
}
/// Proves each configured range once for the shared semantic source. Static
/// roots must already have been authenticated by the enclosing model.
pub fn prove(
    backend: &Backend,
    plan: &TensorPlan,
    instance: &Frozen,
    w: &TensorWitness,
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
    committed: &SourceCommitments,
    binding: &[u8],
) -> Result<
    (
        Proof,
        HashMap<Source, zkie_core::protocols::multipoint::Evaluation>,
    ),
    &'static str,
> {
    let (sources, global) = scope(plan, instance, &committed.roots, binding)?;
    if committed.data.len() != committed.roots.len() {
        return Err("reciprocal range data count");
    }
    let mut items = Vec::with_capacity(sources.len());
    let mut pending = HashMap::new();
    for (i, &source) in sources.iter().enumerate() {
        let spec = reciprocal_tensor_sources::specification(plan, instance, source)?;
        let Some((min, bits)) = spec.range else {
            if !matches!(source, Source::Statistic(_))
                && !reciprocal_tensor_sources::direct_floor_implies_remainder(
                    plan, instance, source,
                )
            {
                return Err("reciprocal range implied source");
            }
            items.push(Item::Implied);
            continue;
        };
        let vars = spec.variables.max(Backend::minimum_num_variables());
        let b = backend
            .with_num_variables(vars)
            .map_err(|_| "reciprocal range backend")?;
        let values = reciprocal_tensor_sources::commitment_values(
            plan, instance, w, x, gamma, beta, source,
        )?
        .into_iter()
        .map(signed)
        .collect::<Result<Vec<_>, _>>()?;
        if values.len() != 1usize << vars {
            return Err("reciprocal range shape");
        }
        let mut local = global.clone();
        local.extend_from_slice(&(i as u64).to_le_bytes());
        if matches!(
            source,
            Source::Input(_)
                | Source::Normalized(_)
                | Source::Remainder(_, _)
                | Source::Middle(_, _)
        ) {
            let (proof, claim) =
                range::prove_virtual_bound(&Boundary, &b, &values, min, bits, &local)?;
            pending.insert(source, claim);
            items.push(Item::Virtual(proof));
        } else {
            items.push(Item::Bound(range::prove_bound(
                &Boundary,
                &b,
                committed
                    .roots
                    .get(&source)
                    .ok_or("reciprocal range root")?,
                committed
                    .data
                    .get(&source)
                    .ok_or("reciprocal range data")?
                    .clone(),
                &values,
                min,
                bits,
                &local,
            )?));
        }
    }
    Ok((Proof { items }, pending))
}
/// The caller must separately verify static roots and close all source claims.
pub fn verify(
    backend: &Backend,
    plan: &TensorPlan,
    instance: &Frozen,
    roots: &HashMap<Source, Commitment>,
    binding: &[u8],
    proof: &Proof,
) -> Result<HashMap<Source, zkie_core::protocols::multipoint::Evaluation>, &'static str> {
    let (sources, global) = scope(plan, instance, roots, binding)?;
    if proof.items.len() != sources.len() {
        return Err("reciprocal range proof count");
    }
    let mut pending = HashMap::new();
    for (i, (&source, item)) in sources.iter().zip(&proof.items).enumerate() {
        let spec = reciprocal_tensor_sources::specification(plan, instance, source)?;
        match (spec.range, item) {
            (None, Item::Implied)
                if matches!(source, Source::Statistic(_))
                    || reciprocal_tensor_sources::direct_floor_implies_remainder(
                        plan, instance, source,
                    ) => {}
            (Some((min, bits)), Item::Virtual(p))
                if matches!(
                    source,
                    Source::Input(_)
                        | Source::Normalized(_)
                        | Source::Remainder(_, _)
                        | Source::Middle(_, _)
                ) =>
            {
                let vars = spec.variables.max(Backend::minimum_num_variables());
                let b = backend
                    .with_num_variables(vars)
                    .map_err(|_| "reciprocal range backend")?;
                let mut local = global.clone();
                local.extend_from_slice(&(i as u64).to_le_bytes());
                let claim = range::verify_virtual_bound(&Boundary, &b, min, bits, p, &local)?;
                pending.insert(source, claim);
            }
            (Some((min, bits)), Item::Bound(p))
                if !matches!(
                    source,
                    Source::Input(_)
                        | Source::Normalized(_)
                        | Source::Remainder(_, _)
                        | Source::Middle(_, _)
                ) =>
            {
                let vars = spec.variables.max(Backend::minimum_num_variables());
                let b = backend
                    .with_num_variables(vars)
                    .map_err(|_| "reciprocal range backend")?;
                let mut local = global.clone();
                local.extend_from_slice(&(i as u64).to_le_bytes());
                range::verify_bound(
                    &Boundary,
                    &b,
                    roots.get(&source).ok_or("reciprocal range root")?,
                    min,
                    bits,
                    p,
                    &local,
                )?;
            }
            _ => return Err("reciprocal range proof shape"),
        }
    }
    Ok(pending)
}

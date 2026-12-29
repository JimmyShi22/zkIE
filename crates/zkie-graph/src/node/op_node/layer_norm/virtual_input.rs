//! LayerNorm relation with deferred input terminals.
//! The enclosing graph must authenticate every returned input claim and its
//! required numeric range. Successful local verification is not closure.
use super::{is_public_constant, CompiledSpec, Coverage, Kind, LayerNorm};
use crate::{
    plan::{
        execution::{Phase, Program, Slot},
        runtime::{Proof, State, Witness},
    },
    Claim,
};
use std::collections::{BTreeMap, HashMap};
use zkie_core::{
    pcs::whir::{Backend, Commitment, ProverData, Scalar},
    Transcript,
};

type C = Claim<Vec<Scalar>, Scalar>;
type Tables = crate::plan::runtime::ComputedTrace;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct DeferredProof {
    #[serde(with = "crate::claim::layout_archive")]
    graphs: Vec<Vec<u8>>,
}
impl DeferredProof {
    pub fn graph_count(&self) -> usize {
        self.graphs.len()
    }
    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    pub fn omit_graph(&mut self) -> Result<(), &'static str> {
        self.graphs.pop().ok_or("graph")?;
        Ok(())
    }
}

fn scope(
    binding: &[u8],
    specs: &[CompiledSpec],
    dynamic: &BTreeMap<String, Commitment>,
    statics: &BTreeMap<String, Commitment>,
    output: &[Vec<C>],
) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("layer norm virtual input binding");
    }
    let mut bytes = b"layer-norm-deferred-input-v1".to_vec();
    bytes.extend_from_slice(&(binding.len() as u64).to_le_bytes());
    bytes.extend_from_slice(binding);
    for spec in specs {
        bytes.extend_from_slice(&spec.id().map_err(|_| "layer norm spec id")?.0);
    }
    for roots in [dynamic, statics] {
        let data = bincode::serialize(roots).map_err(|_| "layer norm roots encoding")?;
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&data);
    }
    for group in output {
        bytes.extend_from_slice(&(group.len() as u64).to_le_bytes());
        for claim in group {
            let data = bincode::serialize(&(&claim.point, &claim.value))
                .map_err(|_| "layer norm claim encoding")?;
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&data);
        }
    }
    Ok(bytes)
}
fn claims_for(
    b: &Backend,
    global: &[u8],
    kind: Kind,
    slot: Slot,
    output: &[Vec<C>],
) -> Result<Vec<(Slot, C)>, &'static str> {
    match kind {
        Kind::Mean | Kind::Scale | Kind::MeanRows | Kind::ScaleRows => {
            let mut ctx = b.context();
            ctx.append(b"layer-norm-zero-relation-v1", global);
            ctx.append(
                b"kind",
                &[if matches!(kind, Kind::Mean | Kind::MeanRows) {
                    0
                } else {
                    1
                }],
            );
            let point = (0..b.num_variables())
                .map(|_| ctx.challenge(b"point"))
                .collect();
            Ok(vec![(
                slot,
                C {
                    point,
                    value: Scalar::new(0),
                },
            )])
        }
        Kind::Output(i) | Kind::Squares(i) => {
            let group = output
                .get(i)
                .filter(|v| !v.is_empty())
                .ok_or("layer norm output claims")?;
            Ok(group.iter().cloned().map(|claim| (slot, claim)).collect())
        }
    }
}
fn roots_for(
    slots: &BTreeMap<String, Slot>,
    dynamic: &BTreeMap<String, Commitment>,
    statics: &BTreeMap<String, Commitment>,
) -> Result<HashMap<Slot, Commitment>, &'static str> {
    slots
        .iter()
        .filter(|(name, _)| !name.starts_with('x') && !is_public_constant(name))
        .map(|(name, slot)| {
            Ok((
                *slot,
                dynamic
                    .get(name)
                    .or_else(|| statics.get(name))
                    .ok_or("layer norm terminal root")?
                    .clone(),
            ))
        })
        .collect()
}
fn collect_pending(
    slots: &BTreeMap<String, Slot>,
    pending: HashMap<Slot, Vec<C>>,
    result: &mut [Vec<C>],
) -> Result<(), &'static str> {
    let expected: Vec<_> = slots
        .iter()
        .filter(|(name, _)| name.starts_with('x'))
        .collect();
    if pending.len() != expected.len() {
        return Err("layer norm deferred coverage");
    }
    for (name, slot) in expected {
        let index: usize = name[1..].parse().map_err(|_| "layer norm input index")?;
        let group = pending
            .get(slot)
            .filter(|v| !v.is_empty())
            .ok_or("layer norm input claims")?;
        result
            .get_mut(index)
            .ok_or("layer norm input index")?
            .extend(group.iter().cloned());
    }
    Ok(())
}
impl LayerNorm {
    fn collect_native_pending(
        &self,
        kind: Kind,
        backend: &Backend,
        row_backend: &Backend,
        slots: &BTreeMap<String, Slot>,
        deferred: HashMap<Slot, Vec<C>>,
        pending: &mut [Vec<C>],
        squares: &mut [Vec<C>],
    ) -> Result<(), &'static str> {
        let mut groups = vec![Vec::new(); self.layout.chunks];
        collect_pending(slots, deferred, &mut groups)?;
        for (i, group) in groups.into_iter().enumerate() {
            for claim in group {
                if kind == Kind::MeanRows {
                    let c = zkie_core::protocols::tensor::row_sum::route_virtual_row_claim(
                        row_backend,
                        backend,
                        &zkie_core::protocols::multipoint::Evaluation {
                            point: claim.point,
                            value: claim.value,
                        },
                    )?;
                    pending[i].push(C {
                        point: c.point,
                        value: c.value,
                    });
                } else if kind == Kind::ScaleRows {
                    // Squares produces the exact feature sum broadcast across
                    // its eliminated axes. Select its zero feature coordinate.
                    let mut point = vec![Scalar::new(0); self.layout.feature_bits as usize];
                    point.extend(claim.point);
                    squares[i].push(C {
                        point,
                        value: claim.value,
                    });
                } else {
                    pending[i].push(claim);
                }
            }
        }
        Ok(())
    }
    /// Prove all relations; the returned input claims remain obligations.
    pub fn prove_virtual_inputs<F>(
        &self,
        backend: &Backend,
        specs: &[CompiledSpec],
        dynamic_roots: &BTreeMap<String, Commitment>,
        static_roots: &BTreeMap<String, Commitment>,
        dynamic_data: &BTreeMap<String, ProverData>,
        static_data: &BTreeMap<String, ProverData>,
        tables: &[Tables],
        output: &[Vec<C>],
        binding: &[u8],
        mut drive: F,
    ) -> Result<(DeferredProof, Vec<Vec<C>>, Coverage), &'static str>
    where
        F: for<'a> FnMut(
            Kind,
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    {
        let kinds = self.kinds();
        if !self.virtual_inputs
            || specs.len() != kinds.len()
            || tables.len() != kinds.len()
            || output.len() != self.layout.chunks
        {
            return Err("layer norm deferred shape");
        }
        let global = scope(binding, specs, dynamic_roots, static_roots, output)?;
        let mut graphs = Vec::new();
        let mut pending = vec![Vec::new(); self.layout.chunks];
        let mut squares = vec![Vec::new(); self.layout.chunks];
        let row_backend = backend
            .with_num_variables(
                (self.layout.tokens.trailing_zeros() as usize)
                    .max(Backend::minimum_num_variables()),
            )
            .map_err(|_| "row backend")?;
        let mut completed = Vec::new();
        for (i, kind) in kinds.into_iter().enumerate() {
            let built = self.plan(kind, Some(&specs[i]))?;
            let roots = roots_for(&built.slots, dynamic_roots, static_roots)?;
            let openings = built
                .slots
                .iter()
                .filter(|(name, _)| !name.starts_with('x') && !is_public_constant(name))
                .map(|(name, slot)| {
                    Ok((
                        *slot,
                        dynamic_data
                            .get(name)
                            .or_else(|| static_data.get(name))
                            .ok_or("layer norm opening")?
                            .clone(),
                    ))
                })
                .collect::<Result<HashMap<_, _>, &'static str>>()?;
            let witness = Witness {
                tables: tables[i]
                    .iter()
                    .map(|(slot, values)| (*slot, values.as_slice()))
                    .collect(),
                openings,
            };
            let selected = if kind.is_row_domain() {
                &row_backend
            } else {
                backend
            };
            let claims = claims_for(
                selected,
                &global,
                kind,
                built.root,
                if matches!(kind, Kind::Squares(_)) {
                    &squares
                } else {
                    output
                },
            )?;
            let (proof, deferred) = built.plan.prove_multi_claims_deferred(
                selected,
                &roots,
                witness,
                &claims,
                |p, s, phase| drive(kind, p, s, phase),
            )?;
            self.collect_native_pending(
                kind,
                backend,
                &row_backend,
                &built.slots,
                deferred,
                &mut pending,
                &mut squares,
            )?;
            graphs.push(proof.to_bytes()?);
            completed.push(kind);
        }
        Ok((
            DeferredProof { graphs },
            pending,
            self.coverage(specs, &completed)?,
        ))
    }

    /// Verify the same relation and return all obligations for the caller.
    pub fn verify_virtual_inputs<F>(
        &self,
        backend: &Backend,
        specs: &[CompiledSpec],
        dynamic_roots: &BTreeMap<String, Commitment>,
        static_roots: &BTreeMap<String, Commitment>,
        output: &[Vec<C>],
        binding: &[u8],
        proof: &DeferredProof,
        mut drive: F,
    ) -> Result<(Vec<Vec<C>>, Coverage), &'static str>
    where
        F: for<'a> FnMut(
            Kind,
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    {
        let kinds = self.kinds();
        if !self.virtual_inputs
            || specs.len() != kinds.len()
            || proof.graphs.len() != kinds.len()
            || output.len() != self.layout.chunks
        {
            return Err("layer norm deferred shape");
        }
        let global = scope(binding, specs, dynamic_roots, static_roots, output)?;
        let mut pending = vec![Vec::new(); self.layout.chunks];
        let mut squares = vec![Vec::new(); self.layout.chunks];
        let row_backend = backend
            .with_num_variables(
                (self.layout.tokens.trailing_zeros() as usize)
                    .max(Backend::minimum_num_variables()),
            )
            .map_err(|_| "row backend")?;
        let mut completed = Vec::new();
        for (i, kind) in kinds.into_iter().enumerate() {
            let built = self.plan(kind, Some(&specs[i]))?;
            let roots = roots_for(&built.slots, dynamic_roots, static_roots)?;
            let selected = if kind.is_row_domain() {
                &row_backend
            } else {
                backend
            };
            let claims = claims_for(
                selected,
                &global,
                kind,
                built.root,
                if matches!(kind, Kind::Squares(_)) {
                    &squares
                } else {
                    output
                },
            )?;
            let proof = Proof::from_bytes(&proof.graphs[i])?;
            let deferred = built.plan.verify_multi_claims_deferred(
                selected,
                &roots,
                &claims,
                &proof,
                |p, s, phase| drive(kind, p, s, phase),
            )?;
            self.collect_native_pending(
                kind,
                backend,
                &row_backend,
                &built.slots,
                deferred,
                &mut pending,
                &mut squares,
            )?;
            completed.push(kind);
        }
        Ok((pending, self.coverage(specs, &completed)?))
    }
}

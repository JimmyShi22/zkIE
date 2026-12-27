//! Experimental reciprocal Tensor relation composition. The verifier must
//! authenticate static roots, validate output claims, and route every returned
//! input claim to the upstream producer. This is not a Model implementation.
use super::{
    reciprocal_instance::Frozen,
    reciprocal_tensor_commit::SourceCommitments,
    reciprocal_tensor_execute::{Tables, TensorTables},
    reciprocal_tensor_plan::TensorPlan,
    reciprocal_tensor_ranges,
    reciprocal_tensor_sources::{Layout, Source},
    reciprocal_tensor_witness::TensorWitness,
};
use crate::{
    node::data_node::{whir_open, whir_verify},
    plan::{
        execution::{Phase, Program, Slot},
        runtime::{Plan, Proof as GraphProof, State, Witness},
    },
    Claim, DataKind,
};
use std::collections::HashMap;
use zkie_core::{
    pcs::whir::{Backend, Commitment, Opening, Scalar},
    Transcript,
};
type Evaluation = Claim<Vec<Scalar>, Scalar>;
#[derive(serde::Serialize, serde::Deserialize)]
struct MiddleProof {
    merge: crate::claim::merge::Proof,
    opening: Opening,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: reciprocal_tensor_ranges::Proof,
    graphs: Vec<Vec<u8>>,
    input_merges: Vec<crate::claim::merge::Proof>,
    normalized_merges: Vec<crate::claim::merge::Proof>,
    remainder_merges: Vec<crate::claim::merge::Proof>,
    middle_merges: Vec<MiddleProof>,
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_omit_relation(&mut self) {
        self.graphs.pop();
    }
    pub fn research_omit_middle_merge(&mut self) {
        self.middle_merges.pop();
    }
    pub fn research_omit_remainder_merge(&mut self) {
        self.remainder_merges.pop();
    }
    pub fn research_omit_normalized_merge(&mut self) {
        self.normalized_merges.pop();
    }
    pub fn research_omit_input_merge(&mut self) {
        self.input_merges.pop();
    }
    pub fn research_omit_input_relation(&mut self) {
        if let Some(product) = self.graphs.get_mut(3) {
            product.clear();
        }
    }
}
fn combined(
    binding: &[u8],
    claims: &[Evaluation],
    chunks: usize,
    vars: usize,
) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() || claims.len() != chunks || claims.iter().any(|c| c.point.len() != vars)
    {
        return Err("reciprocal output claim shape");
    }
    let mut b = b"reciprocal-tensor-relations-v1".to_vec();
    b.extend_from_slice(&(binding.len() as u64).to_le_bytes());
    b.extend_from_slice(binding);
    for c in claims {
        let x =
            bincode::serialize(&(&c.point, &c.value)).map_err(|_| "reciprocal claim encoding")?;
        b.extend_from_slice(&(x.len() as u64).to_le_bytes());
        b.extend_from_slice(&x);
    }
    Ok(b)
}
fn combined_groups(
    binding: &[u8],
    groups: &[Vec<Evaluation>],
    chunks: usize,
    vars: usize,
) -> Result<Vec<u8>, &'static str> {
    if groups.len() != chunks
        || groups
            .iter()
            .any(|g| g.is_empty() || g.iter().any(|c| c.point.len() != vars))
    {
        return Err("reciprocal output claim groups");
    }
    if groups.iter().all(|g| g.len() == 1) {
        return combined(
            binding,
            &groups.iter().map(|g| g[0].clone()).collect::<Vec<_>>(),
            chunks,
            vars,
        );
    }
    if binding.is_empty() {
        return Err("reciprocal output claim binding");
    }
    let mut b = b"reciprocal-tensor-grouped-relations-v1".to_vec();
    b.extend_from_slice(&(binding.len() as u64).to_le_bytes());
    b.extend_from_slice(binding);
    for group in groups {
        b.extend_from_slice(&(group.len() as u64).to_le_bytes());
        for c in group {
            let x = bincode::serialize(&(&c.point, &c.value))
                .map_err(|_| "reciprocal claim encoding")?;
            b.extend_from_slice(&(x.len() as u64).to_le_bytes());
            b.extend_from_slice(&x);
        }
    }
    Ok(b)
}
fn validate(plan: &TensorPlan, backend: &Backend) -> Result<(), &'static str> {
    if backend.num_variables() != usize::from(plan.token_bits + plan.feature_bits) {
        return Err("reciprocal tensor backend shape");
    }
    Ok(())
}
fn expected_static(
    layout: &Layout,
    roots: &HashMap<Source, Commitment>,
    expected: &HashMap<Source, Commitment>,
) -> Result<(), &'static str> {
    let statics: Vec<_> = layout
        .all_sources()
        .into_iter()
        .filter(|s| matches!(s, Source::Gamma(_) | Source::Beta(_)))
        .collect();
    if expected.len() != statics.len() {
        return Err("reciprocal static count");
    }
    for s in statics {
        let a = bincode::serialize(roots.get(&s).ok_or("reciprocal static root")?)
            .map_err(|_| "reciprocal static encoding")?;
        let b = bincode::serialize(expected.get(&s).ok_or("reciprocal expected static")?)
            .map_err(|_| "reciprocal static encoding")?;
        if a != b {
            return Err("reciprocal static mismatch");
        }
    }
    Ok(())
}
fn roots_for(
    mapping: &HashMap<Slot, Source>,
    roots: &HashMap<Source, Commitment>,
) -> Result<HashMap<Slot, Commitment>, &'static str> {
    mapping
        .iter()
        .filter(|(_, source)| roots.contains_key(source) && !matches!(source, Source::Middle(_, _)))
        .map(|(&slot, source)| {
            Ok((
                slot,
                roots.get(source).ok_or("reciprocal relation root")?.clone(),
            ))
        })
        .collect()
}
fn zero_claims(
    b: &Backend,
    global: &[u8],
    stage: u8,
    roots: &[Slot],
    vars: usize,
) -> Vec<(Slot, Evaluation)> {
    let mut c = b.context();
    c.append(b"reciprocal-relation-scope", global);
    c.append(b"stage", &[stage]);
    roots
        .iter()
        .map(|&s| {
            (
                s,
                Claim {
                    point: (0..vars).map(|_| c.challenge(b"relation-point")).collect(),
                    value: Scalar::new(0),
                },
            )
        })
        .collect()
}
fn stage_prove<D>(
    plan: &Plan,
    b: &Backend,
    mapping: &HashMap<Slot, Source>,
    committed: &SourceCommitments,
    tables: &Tables,
    claims: &[(Slot, Evaluation)],
    drive: &D,
) -> Result<Vec<u8>, &'static str>
where
    D: for<'a> Fn(
        &Program<State<'a>, &'static str>,
        &mut State<'a>,
        Phase,
    ) -> Result<(), &'static str>,
{
    let roots = roots_for(mapping, &committed.roots)?;
    let openings = mapping
        .iter()
        .filter(|(_, source)| {
            committed.roots.contains_key(source) && !matches!(source, Source::Middle(_, _))
        })
        .map(|(&slot, source)| {
            Ok((
                slot,
                committed
                    .data
                    .get(source)
                    .ok_or("reciprocal opening")?
                    .clone(),
            ))
        })
        .collect::<Result<_, &'static str>>()?;
    let witness = Witness {
        tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings,
    };
    plan.clone()
        .prove_multi_claims(b, &roots, witness, claims, |p, s, phase| drive(p, s, phase))?
        .to_bytes()
}
fn stage_verify<D>(
    plan: &Plan,
    b: &Backend,
    mapping: &HashMap<Slot, Source>,
    sources: &HashMap<Source, Commitment>,
    claims: &[(Slot, Evaluation)],
    proof: &[u8],
    drive: &D,
) -> Result<(), &'static str>
where
    D: for<'a> Fn(
        &Program<State<'a>, &'static str>,
        &mut State<'a>,
        Phase,
    ) -> Result<(), &'static str>,
{
    let roots = roots_for(mapping, sources)?;
    let proof = GraphProof::from_bytes(proof)?;
    plan.clone()
        .verify_multi_claims(b, &roots, claims, &proof, |p, s, phase| drive(p, s, phase))
}
// Reuse evaluations already authenticated at the product plan's terminals.
fn product_prove<D>(
    plan: &Plan,
    b: &Backend,
    mapping: &HashMap<Slot, Source>,
    committed: &SourceCommitments,
    tables: &Tables,
    claims: &[(Slot, Evaluation)],
    drive: &D,
) -> Result<(Vec<u8>, HashMap<Slot, Vec<Evaluation>>), &'static str>
where
    D: for<'a> Fn(
        &Program<State<'a>, &'static str>,
        &mut State<'a>,
        Phase,
    ) -> Result<(), &'static str>,
{
    let roots = roots_for(mapping, &committed.roots)?;
    let openings = mapping
        .iter()
        .filter(|(_, source)| {
            committed.roots.contains_key(source) && !matches!(source, Source::Middle(_, _))
        })
        .map(|(&slot, source)| {
            Ok((
                slot,
                committed
                    .data
                    .get(source)
                    .ok_or("reciprocal opening")?
                    .clone(),
            ))
        })
        .collect::<Result<_, &'static str>>()?;
    let witness = Witness {
        tables: tables
            .iter()
            .map(|(&slot, v)| (slot, v.as_slice()))
            .collect(),
        openings,
    };
    let (proof, closed) =
        plan.clone()
            .prove_multi_claims_deferred(b, &roots, witness, claims, |p, s, phase| {
                drive(p, s, phase)
            })?;
    Ok((proof.to_bytes()?, closed))
}
fn product_verify<D>(
    plan: &Plan,
    b: &Backend,
    mapping: &HashMap<Slot, Source>,
    sources: &HashMap<Source, Commitment>,
    claims: &[(Slot, Evaluation)],
    proof: &[u8],
    drive: &D,
) -> Result<HashMap<Slot, Vec<Evaluation>>, &'static str>
where
    D: for<'a> Fn(
        &Program<State<'a>, &'static str>,
        &mut State<'a>,
        Phase,
    ) -> Result<(), &'static str>,
{
    let roots = roots_for(mapping, sources)?;
    let proof = GraphProof::from_bytes(proof)?;
    plan.clone()
        .verify_multi_claims_deferred(b, &roots, claims, &proof, |p, s, phase| drive(p, s, phase))
}
fn input_merge_context(
    backend: &Backend,
    global: &[u8],
    chunk: usize,
) -> zkie_core::pcs::whir::Context {
    let mut ctx = backend.context();
    ctx.append(b"reciprocal-input-virtual-merge-v1", global);
    ctx.append(b"chunk", &(chunk as u64).to_le_bytes());
    ctx
}
fn input_pending(
    plan: &TensorPlan,
    product: &HashMap<Slot, Vec<Evaluation>>,
    ranges: &HashMap<Source, zkie_core::protocols::multipoint::Evaluation>,
    chunk: usize,
) -> Result<Vec<Evaluation>, &'static str> {
    let slot = *plan
        .product
        .input
        .get(chunk)
        .ok_or("reciprocal input slot")?;
    let mut claims = product
        .get(&slot)
        .cloned()
        .ok_or("reciprocal input evaluation")?;
    if claims.is_empty() {
        return Err("reciprocal input evaluation");
    }
    let range = ranges
        .get(&Source::Input(chunk))
        .ok_or("reciprocal input range claim")?;
    claims.push(Claim {
        point: range.point.clone(),
        value: range.value,
    });
    Ok(claims)
}
fn normalized_pending(
    plan: &TensorPlan,
    statistics: &HashMap<Slot, Vec<Evaluation>>,
    mean: &HashMap<Slot, Vec<Evaluation>>,
    affine: &HashMap<Slot, Vec<Evaluation>>,
    ranges: &HashMap<Source, zkie_core::protocols::multipoint::Evaluation>,
    chunk: usize,
) -> Result<Vec<Evaluation>, &'static str> {
    let mut claims = Vec::new();
    for (map, slots) in [
        (statistics, &plan.statistics.feature.normalized),
        (mean, &plan.mean.feature.normalized),
        (affine, &plan.affine.normalized),
    ] {
        let slot = slots.get(chunk).ok_or("reciprocal normalized slot")?;
        let group = map
            .get(slot)
            .filter(|v| !v.is_empty())
            .ok_or("reciprocal normalized claim")?;
        claims.extend(group.iter().cloned());
    }
    let range = ranges
        .get(&Source::Normalized(chunk))
        .ok_or("reciprocal normalized range")?;
    claims.push(Claim {
        point: range.point.clone(),
        value: range.value,
    });
    Ok(claims)
}
fn normalized_merge_context(
    backend: &Backend,
    global: &[u8],
    chunk: usize,
) -> zkie_core::pcs::whir::Context {
    let mut ctx = backend.context();
    ctx.append(b"reciprocal-normalized-virtual-merge-v1", global);
    ctx.append(b"chunk", &(chunk as u64).to_le_bytes());
    ctx
}
fn remainder_entries(plan: &TensorPlan) -> Vec<(usize, usize)> {
    let mut entries = Vec::new();
    for (limb, slots) in plan.statistics.feature.remainders.iter().enumerate() {
        if limb == 1 && plan.statistics.feature.middle.is_some() {
            continue;
        }
        for k in 0..slots.len() {
            entries.push((limb, k));
        }
    }
    entries
}
fn remainder_pending(
    plan: &TensorPlan,
    statistics: &HashMap<Slot, Vec<Evaluation>>,
    mean: &HashMap<Slot, Vec<Evaluation>>,
    ranges: &HashMap<Source, zkie_core::protocols::multipoint::Evaluation>,
    limb: usize,
    chunk: usize,
) -> Result<Vec<Evaluation>, &'static str> {
    let mut claims = Vec::new();
    for (map, groups) in [
        (statistics, &plan.statistics.feature.remainders),
        (mean, &plan.mean.feature.remainders),
    ] {
        let slot = groups
            .get(limb)
            .and_then(|v| v.get(chunk))
            .ok_or("reciprocal remainder slot")?;
        let group = map
            .get(slot)
            .filter(|v| !v.is_empty())
            .ok_or("reciprocal remainder claim")?;
        claims.extend(group.iter().cloned());
    }
    if let Some(range) = ranges.get(&Source::Remainder(limb, chunk)) {
        claims.push(Claim {
            point: range.point.clone(),
            value: range.value,
        });
    }
    Ok(claims)
}
fn remainder_merge_context(
    backend: &Backend,
    global: &[u8],
    limb: usize,
    chunk: usize,
) -> zkie_core::pcs::whir::Context {
    let mut ctx = backend.context();
    ctx.append(b"reciprocal-remainder-virtual-merge-v1", global);
    ctx.append(b"limb", &(limb as u64).to_le_bytes());
    ctx.append(b"chunk", &(chunk as u64).to_le_bytes());
    ctx
}
fn statistics_claims(
    plan: &TensorPlan,
    row_pending: &HashMap<Slot, Vec<Evaluation>>,
    backend: &Backend,
    global: &[u8],
) -> Result<Vec<(Slot, Evaluation)>, &'static str> {
    if !plan.statistics.virtualized {
        return Ok(zero_claims(
            backend,
            global,
            1,
            &plan.statistics.roots,
            backend.num_variables(),
        ));
    }
    if plan.row.statistics.len() != plan.statistics.statistics.len() {
        return Err("reciprocal statistic claims");
    }
    let mut result = Vec::new();
    for (&row_slot, &producer) in plan.row.statistics.iter().zip(&plan.statistics.statistics) {
        let claims = row_pending
            .get(&row_slot)
            .filter(|v| !v.is_empty())
            .ok_or("reciprocal statistic claim")?;
        for claim in claims {
            if claim.point.len() != usize::from(plan.token_bits) {
                return Err("reciprocal statistic point");
            }
            let mut point = vec![Scalar::new(0); usize::from(plan.feature_bits)];
            point.extend_from_slice(&claim.point);
            result.push((
                producer,
                Claim {
                    point,
                    value: claim.value,
                },
            ));
        }
    }
    Ok(result)
}
fn middle_entries(plan: &TensorPlan) -> Vec<(usize, usize)> {
    let mut entries = Vec::new();
    if let Some(groups) = &plan.product.feature.middle {
        for (part, slots) in groups.iter().enumerate() {
            for k in 0..slots.len() {
                entries.push((part, k));
            }
        }
    }
    entries
}
fn middle_pending(
    plan: &TensorPlan,
    statistics: &HashMap<Slot, Vec<Evaluation>>,
    mean: &HashMap<Slot, Vec<Evaluation>>,
    product: &HashMap<Slot, Vec<Evaluation>>,
    ranges: &HashMap<Source, zkie_core::protocols::multipoint::Evaluation>,
    part: usize,
    chunk: usize,
) -> Result<Vec<Evaluation>, &'static str> {
    let mut claims = Vec::new();
    for (map, middle) in [
        (statistics, &plan.statistics.feature.middle),
        (mean, &plan.mean.feature.middle),
        (product, &plan.product.feature.middle),
    ] {
        let slot = middle
            .as_ref()
            .and_then(|v| v.get(part))
            .and_then(|v| v.get(chunk))
            .ok_or("reciprocal middle slot")?;
        let group = map
            .get(slot)
            .filter(|v| !v.is_empty())
            .ok_or("reciprocal middle claim")?;
        claims.extend(group.iter().cloned());
    }
    let range = ranges
        .get(&Source::Middle(part, chunk))
        .ok_or("reciprocal middle range claim")?;
    claims.push(Claim {
        point: range.point.clone(),
        value: range.value,
    });
    Ok(claims)
}
fn middle_merge_context(
    backend: &Backend,
    global: &[u8],
    part: usize,
    chunk: usize,
    root: &Commitment,
) -> Result<zkie_core::pcs::whir::Context, &'static str> {
    let mut ctx = backend.context();
    ctx.append(b"reciprocal-middle-merge-v1", global);
    ctx.append(b"part", &(part as u64).to_le_bytes());
    ctx.append(b"chunk", &(chunk as u64).to_le_bytes());
    backend
        .bind_commitment(root, &mut ctx)
        .map_err(|_| "reciprocal middle root")?;
    Ok(ctx)
}
fn feature_pending_slots(feature: &super::reciprocal_tensor_plan::FeatureInputs) -> Vec<Slot> {
    let mut slots = feature.normalized.clone();
    for (i, group) in feature.remainders.iter().enumerate() {
        if i == 1 && feature.middle.is_some() {
            continue;
        }
        slots.extend(group.iter().copied());
    }
    if let Some(groups) = &feature.middle {
        for group in groups {
            slots.extend(group.iter().copied());
        }
    }
    slots
}
fn require_pending(
    actual: &HashMap<Slot, Vec<Evaluation>>,
    expected: &[Slot],
) -> Result<(), &'static str> {
    let set: std::collections::HashSet<_> = expected.iter().copied().collect();
    if set.len() != expected.len()
        || actual.len() != set.len()
        || actual
            .iter()
            .any(|(slot, claims)| !set.contains(slot) || claims.is_empty())
    {
        return Err("reciprocal pending claim coverage");
    }
    Ok(())
}
fn validate_pending(
    plan: &TensorPlan,
    row: &HashMap<Slot, Vec<Evaluation>>,
    statistics: &HashMap<Slot, Vec<Evaluation>>,
    mean: &HashMap<Slot, Vec<Evaluation>>,
    affine: &HashMap<Slot, Vec<Evaluation>>,
    product: &HashMap<Slot, Vec<Evaluation>>,
) -> Result<(), &'static str> {
    require_pending(
        row,
        if plan.statistics.virtualized {
            &plan.row.statistics
        } else {
            &[]
        },
    )?;
    require_pending(statistics, &feature_pending_slots(&plan.statistics.feature))?;
    require_pending(mean, &feature_pending_slots(&plan.mean.feature))?;
    require_pending(affine, &plan.affine.normalized)?;
    let mut product_slots = plan.product.input.clone();
    if let Some(groups) = &plan.product.feature.middle {
        for group in groups {
            product_slots.extend(group.iter().copied());
        }
    }
    require_pending(product, &product_slots)
}
/// Prove all native source ranges and all five relation plans. Output claims
/// are caller-owned. Returned input claims remain pending and must be closed.
pub fn prove_grouped<D>(
    backend: &Backend,
    plan: &TensorPlan,
    instance: &Frozen,
    w: &TensorWitness,
    tables: &TensorTables,
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
    committed: &SourceCommitments,
    binding: &[u8],
    output: &[Vec<Evaluation>],
    drive: D,
) -> Result<(Proof, Vec<Evaluation>), &'static str>
where
    D: for<'a> Fn(
        &Program<State<'a>, &'static str>,
        &mut State<'a>,
        Phase,
    ) -> Result<(), &'static str>,
{
    validate(plan, backend)?;
    let layout = Layout::new(plan)?;
    let chunks = plan.affine.output.len();
    let bound = combined_groups(binding, output, chunks, backend.num_variables())?;
    let (_, global) = reciprocal_tensor_ranges::scope(plan, instance, &committed.roots, &bound)?;
    let (ranges, range_pending) = {
        let _scope = zkie_core::metrics::Scope::new("source-ranges");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationProve);
        reciprocal_tensor_ranges::prove(
            backend, plan, instance, w, x, gamma, beta, committed, &bound,
        )?
    };
    let row_backend = backend
        .with_num_variables(usize::from(plan.token_bits).max(Backend::minimum_num_variables()))
        .map_err(|_| "reciprocal row backend")?;
    let row_claim = zero_claims(
        &row_backend,
        &global,
        0,
        &plan.row.roots,
        usize::from(plan.token_bits).max(Backend::minimum_num_variables()),
    );
    let mean_claim = zero_claims(
        backend,
        &global,
        2,
        &plan.mean.roots,
        backend.num_variables(),
    );
    let mut product_claim = zero_claims(
        backend,
        &global,
        3,
        &plan.product.roots,
        backend.num_variables(),
    );
    let affine_claim: Vec<_> = plan
        .affine
        .output
        .iter()
        .copied()
        .zip(output.iter())
        .flat_map(|(slot, group)| group.iter().cloned().map(move |claim| (slot, claim)))
        .collect();
    let mut graphs = Vec::new();
    let (row_graph, row_pending) = {
        let _scope = zkie_core::metrics::Scope::new("row");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationProve);
        if plan.statistics.virtualized {
            product_prove(
                &plan.row.plan,
                &row_backend,
                &layout.row,
                committed,
                &tables.row,
                &row_claim,
                &drive,
            )?
        } else {
            (
                stage_prove(
                    &plan.row.plan,
                    &row_backend,
                    &layout.row,
                    committed,
                    &tables.row,
                    &row_claim,
                    &drive,
                )?,
                HashMap::new(),
            )
        }
    };
    graphs.push(row_graph);
    let stat_claim = statistics_claims(plan, &row_pending, backend, &global)?;
    let (statistics_graph, statistics_pending) = {
        let _scope = zkie_core::metrics::Scope::new("statistics");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationProve);
        product_prove(
            &plan.statistics.plan,
            backend,
            &layout.statistics,
            committed,
            &tables.statistics,
            &stat_claim,
            &drive,
        )?
    };
    graphs.push(statistics_graph);
    let (mean_graph, mean_pending) = {
        let _scope = zkie_core::metrics::Scope::new("mean");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationProve);
        product_prove(
            &plan.mean.plan,
            backend,
            &layout.mean,
            committed,
            &tables.mean,
            &mean_claim,
            &drive,
        )?
    };
    graphs.push(mean_graph);
    let (affine_graph, affine_pending) = {
        let _scope = zkie_core::metrics::Scope::new("affine");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationProve);
        product_prove(
            &plan.affine.plan,
            backend,
            &layout.affine,
            committed,
            &tables.affine,
            &affine_claim,
            &drive,
        )?
    };
    let mut normalized_merges = Vec::with_capacity(chunks);
    for k in 0..chunks {
        let claims = normalized_pending(
            plan,
            &statistics_pending,
            &mean_pending,
            &affine_pending,
            &range_pending,
            k,
        )?;
        let slot = plan.product.feature.normalized[k];
        let table = tables
            .product
            .get(&slot)
            .ok_or("reciprocal normalized table")?;
        let mut ctx = normalized_merge_context(backend, &global, k);
        let (claim, proof) = crate::claim::merge::prove(&mut ctx, Slot(k), &claims, table)?;
        product_claim.push((slot, claim));
        normalized_merges.push(proof);
    }
    let mut remainder_merges = Vec::new();
    for (limb, k) in remainder_entries(plan) {
        let claims = remainder_pending(
            plan,
            &statistics_pending,
            &mean_pending,
            &range_pending,
            limb,
            k,
        )?;
        let slot = plan.product.feature.remainders[limb][k];
        let table = tables
            .product
            .get(&slot)
            .ok_or("reciprocal remainder table")?;
        let mut ctx = remainder_merge_context(backend, &global, limb, k);
        let (claim, proof) = crate::claim::merge::prove(&mut ctx, Slot(k), &claims, table)?;
        product_claim.push((slot, claim));
        remainder_merges.push(proof);
    }
    let (product_graph, product_closed) = {
        let _scope = zkie_core::metrics::Scope::new("product");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationProve);
        product_prove(
            &plan.product.plan,
            backend,
            &layout.product,
            committed,
            &tables.product,
            &product_claim,
            &drive,
        )?
    };
    graphs.push(product_graph);
    graphs.push(affine_graph);
    validate_pending(
        plan,
        &row_pending,
        &statistics_pending,
        &mean_pending,
        &affine_pending,
        &product_closed,
    )?;
    let mut middle_merges = Vec::new();
    for (part, k) in middle_entries(plan) {
        let source = Source::Middle(part, k);
        let root = committed
            .roots
            .get(&source)
            .ok_or("reciprocal middle root")?;
        let data = committed
            .data
            .get(&source)
            .ok_or("reciprocal middle data")?
            .clone();
        let claims = middle_pending(
            plan,
            &statistics_pending,
            &mean_pending,
            &product_closed,
            &range_pending,
            part,
            k,
        )?;
        let slot = plan
            .statistics
            .feature
            .middle
            .as_ref()
            .ok_or("reciprocal middle")?[part][k];
        let table = tables
            .statistics
            .get(&slot)
            .ok_or("reciprocal middle table")?;
        let mut ctx = middle_merge_context(backend, &global, part, k, root)?;
        let (claim, merge) = crate::claim::merge::prove(&mut ctx, Slot(k), &claims, table)?;
        let (opening, value) = whir_open(
            backend,
            DataKind::Dynamic,
            root,
            data,
            &claim.point,
            &mut ctx,
        )?;
        if value != claim.value {
            return Err("reciprocal middle value");
        }
        middle_merges.push(MiddleProof { merge, opening });
    }
    let mut input = Vec::with_capacity(chunks);
    let mut input_merges = Vec::with_capacity(chunks);
    for k in 0..chunks {
        let claims = input_pending(plan, &product_closed, &range_pending, k)?;
        let table = tables
            .product
            .get(&plan.product.input[k])
            .ok_or("reciprocal input table")?;
        let mut ctx = input_merge_context(backend, &global, k);
        let (claim, proof) = crate::claim::merge::prove(&mut ctx, Slot(k), &claims, table)?;
        input.push(claim);
        input_merges.push(proof);
    }
    Ok((
        Proof {
            ranges,
            graphs,
            input_merges,
            normalized_merges,
            remainder_merges,
            middle_merges,
        },
        input,
    ))
}
/// Authenticates the relations and static roots, returning pending input claims.
/// The caller must independently authenticate output claims and close inputs.
pub fn verify_grouped<D>(
    backend: &Backend,
    plan: &TensorPlan,
    instance: &Frozen,
    roots: &HashMap<Source, Commitment>,
    static_roots: &HashMap<Source, Commitment>,
    binding: &[u8],
    output: &[Vec<Evaluation>],
    proof: &Proof,
    drive: D,
) -> Result<Vec<Evaluation>, &'static str>
where
    D: for<'a> Fn(
        &Program<State<'a>, &'static str>,
        &mut State<'a>,
        Phase,
    ) -> Result<(), &'static str>,
{
    validate(plan, backend)?;
    let layout = Layout::new(plan)?;
    expected_static(&layout, roots, static_roots)?;
    let chunks = plan.affine.output.len();
    if proof.graphs.len() != 5
        || proof.input_merges.len() != chunks
        || proof.normalized_merges.len() != chunks
        || proof.remainder_merges.len() != remainder_entries(plan).len()
        || proof.middle_merges.len() != middle_entries(plan).len()
    {
        return Err("reciprocal tensor proof shape");
    }
    let bound = combined_groups(binding, output, chunks, backend.num_variables())?;
    let (_, global) = reciprocal_tensor_ranges::scope(plan, instance, roots, &bound)?;
    let range_pending = {
        let _scope = zkie_core::metrics::Scope::new("source-ranges");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationVerify);
        reciprocal_tensor_ranges::verify(backend, plan, instance, roots, &bound, &proof.ranges)?
    };
    let row_backend = backend
        .with_num_variables(usize::from(plan.token_bits).max(Backend::minimum_num_variables()))
        .map_err(|_| "reciprocal row backend")?;
    let row_claim = zero_claims(
        &row_backend,
        &global,
        0,
        &plan.row.roots,
        usize::from(plan.token_bits).max(Backend::minimum_num_variables()),
    );
    let mean_claim = zero_claims(
        backend,
        &global,
        2,
        &plan.mean.roots,
        backend.num_variables(),
    );
    let mut product_claim = zero_claims(
        backend,
        &global,
        3,
        &plan.product.roots,
        backend.num_variables(),
    );
    let affine_claim: Vec<_> = plan
        .affine
        .output
        .iter()
        .copied()
        .zip(output.iter())
        .flat_map(|(slot, group)| group.iter().cloned().map(move |claim| (slot, claim)))
        .collect();
    let row_pending = {
        let _scope = zkie_core::metrics::Scope::new("row");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationVerify);
        if plan.statistics.virtualized {
            product_verify(
                &plan.row.plan,
                &row_backend,
                &layout.row,
                roots,
                &row_claim,
                &proof.graphs[0],
                &drive,
            )?
        } else {
            stage_verify(
                &plan.row.plan,
                &row_backend,
                &layout.row,
                roots,
                &row_claim,
                &proof.graphs[0],
                &drive,
            )?;
            HashMap::new()
        }
    };
    let stat_claim = statistics_claims(plan, &row_pending, backend, &global)?;
    let statistics_pending = {
        let _scope = zkie_core::metrics::Scope::new("statistics");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationVerify);
        product_verify(
            &plan.statistics.plan,
            backend,
            &layout.statistics,
            roots,
            &stat_claim,
            &proof.graphs[1],
            &drive,
        )?
    };
    let mean_pending = {
        let _scope = zkie_core::metrics::Scope::new("mean");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationVerify);
        product_verify(
            &plan.mean.plan,
            backend,
            &layout.mean,
            roots,
            &mean_claim,
            &proof.graphs[2],
            &drive,
        )?
    };
    let affine_pending = {
        let _scope = zkie_core::metrics::Scope::new("affine");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationVerify);
        product_verify(
            &plan.affine.plan,
            backend,
            &layout.affine,
            roots,
            &affine_claim,
            &proof.graphs[4],
            &drive,
        )?
    };
    for k in 0..chunks {
        let claims = normalized_pending(
            plan,
            &statistics_pending,
            &mean_pending,
            &affine_pending,
            &range_pending,
            k,
        )?;
        let mut ctx = normalized_merge_context(backend, &global, k);
        let claim =
            crate::claim::merge::verify(&mut ctx, Slot(k), &claims, &proof.normalized_merges[k])?;
        product_claim.push((plan.product.feature.normalized[k], claim));
    }
    for (i, (limb, k)) in remainder_entries(plan).into_iter().enumerate() {
        let claims = remainder_pending(
            plan,
            &statistics_pending,
            &mean_pending,
            &range_pending,
            limb,
            k,
        )?;
        let mut ctx = remainder_merge_context(backend, &global, limb, k);
        let claim =
            crate::claim::merge::verify(&mut ctx, Slot(k), &claims, &proof.remainder_merges[i])?;
        product_claim.push((plan.product.feature.remainders[limb][k], claim));
    }
    let product_closed = {
        let _scope = zkie_core::metrics::Scope::new("product");
        let _guard = zkie_core::metrics::Guard::new(zkie_core::metrics::Event::RelationVerify);
        product_verify(
            &plan.product.plan,
            backend,
            &layout.product,
            roots,
            &product_claim,
            &proof.graphs[3],
            &drive,
        )?
    };
    validate_pending(
        plan,
        &row_pending,
        &statistics_pending,
        &mean_pending,
        &affine_pending,
        &product_closed,
    )?;
    for (i, (part, k)) in middle_entries(plan).into_iter().enumerate() {
        let source = Source::Middle(part, k);
        let root = roots.get(&source).ok_or("reciprocal middle root")?;
        let claims = middle_pending(
            plan,
            &statistics_pending,
            &mean_pending,
            &product_closed,
            &range_pending,
            part,
            k,
        )?;
        let mut ctx = middle_merge_context(backend, &global, part, k, root)?;
        let claim =
            crate::claim::merge::verify(&mut ctx, Slot(k), &claims, &proof.middle_merges[i].merge)?;
        whir_verify(
            backend,
            DataKind::Dynamic,
            root,
            &claim.point,
            &claim.value,
            &proof.middle_merges[i].opening,
            &mut ctx,
        )?;
    }
    let mut input = Vec::with_capacity(chunks);
    for k in 0..chunks {
        let claims = input_pending(plan, &product_closed, &range_pending, k)?;
        let mut ctx = input_merge_context(backend, &global, k);
        input.push(crate::claim::merge::verify(
            &mut ctx,
            Slot(k),
            &claims,
            &proof.input_merges[k],
        )?);
    }
    Ok(input)
}
/// Single-output-claim convenience wrapper; transcript remains compatible with v1.
pub fn prove<D>(
    backend: &Backend,
    plan: &TensorPlan,
    instance: &Frozen,
    w: &TensorWitness,
    tables: &TensorTables,
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
    committed: &SourceCommitments,
    binding: &[u8],
    output: &[Evaluation],
    drive: D,
) -> Result<(Proof, Vec<Evaluation>), &'static str>
where
    D: for<'a> Fn(
        &Program<State<'a>, &'static str>,
        &mut State<'a>,
        Phase,
    ) -> Result<(), &'static str>,
{
    prove_grouped(
        backend,
        plan,
        instance,
        w,
        tables,
        x,
        gamma,
        beta,
        committed,
        binding,
        &output.iter().cloned().map(|c| vec![c]).collect::<Vec<_>>(),
        drive,
    )
}
/// Single-output-claim verifier wrapper.
pub fn verify<D>(
    backend: &Backend,
    plan: &TensorPlan,
    instance: &Frozen,
    roots: &HashMap<Source, Commitment>,
    static_roots: &HashMap<Source, Commitment>,
    binding: &[u8],
    output: &[Evaluation],
    proof: &Proof,
    drive: D,
) -> Result<Vec<Evaluation>, &'static str>
where
    D: for<'a> Fn(
        &Program<State<'a>, &'static str>,
        &mut State<'a>,
        Phase,
    ) -> Result<(), &'static str>,
{
    verify_grouped(
        backend,
        plan,
        instance,
        roots,
        static_roots,
        binding,
        &output.iter().cloned().map(|c| vec![c]).collect::<Vec<_>>(),
        proof,
        drive,
    )
}
/// Verifier-owned affine output claims for a public valid-prefix tensor. The
/// caller must bind `output`, `valid`, beta and the model identity to the request.
/// Padding has zero public output while the internal affine value is beta.
pub fn public_output_claims(
    backend: &Backend,
    plan: &TensorPlan,
    instance: &Frozen,
    roots: &HashMap<Source, Commitment>,
    binding: &[u8],
    output: &[i64],
    beta: &[i64],
    valid: usize,
) -> Result<Vec<Evaluation>, &'static str> {
    validate(plan, backend)?;
    let tokens = 1usize << plan.token_bits;
    let width = 1usize << plan.feature_bits;
    let chunks = plan.affine.output.len();
    let features = chunks.checked_mul(width).ok_or("reciprocal public shape")?;
    if valid == 0
        || valid > tokens
        || beta.len() != features
        || output.len() != tokens * features
        || output[valid * features..].iter().any(|&x| x != 0)
        || output[..valid * features]
            .iter()
            .any(|&x| x < instance.config().ports.y.min || x > instance.config().ports.y.max)
    {
        return Err("reciprocal public shape");
    }
    let (_, global) = reciprocal_tensor_ranges::scope(plan, instance, roots, binding)?;
    let mut ctx = backend.context();
    ctx.append(b"reciprocal-public-output-v1", &global);
    ctx.append(b"valid", &(valid as u64).to_le_bytes());
    let mut claims = Vec::new();
    for k in 0..chunks {
        ctx.append(b"chunk", &(k as u64).to_le_bytes());
        let point: Vec<_> = (0..backend.num_variables())
            .map(|_| ctx.challenge(b"output-point"))
            .collect();
        let value = zkie_core::protocols::tensor::public::evaluate(&point, |i| {
            let row = i / width;
            let col = k * width + i % width;
            zkie_core::protocols::range::signed(if row < valid {
                output[row * features + col]
            } else {
                beta[col]
            })
        })?;
        claims.push(Claim { point, value });
    }
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn row_statistic_embedding_uses_native_token_axes() {
        let rows: Vec<_> = (0..64).map(|i| Scalar::new(i * i + 3)).collect();
        let row_point: Vec<_> = (0..6).map(|i| Scalar::new(i + 2)).collect();
        let row_value =
            zkie_core::protocols::tensor::public::evaluate(&row_point, |i| rows[i]).unwrap();
        for feature in [vec![Scalar::new(0); 8], vec![Scalar::new(9); 8]] {
            let mut full = feature;
            full.extend_from_slice(&row_point);
            let broadcast_value =
                zkie_core::protocols::tensor::public::evaluate(&full, |i| rows[i / 256]).unwrap();
            assert_eq!(row_value, broadcast_value);
        }
    }
}

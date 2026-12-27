//! Prepare experimental reciprocal Tensor LayerNorm relation tables. The caller
//! must bind these tables to authenticated model data and prove every relation.
use super::{
    reciprocal_tensor_plan::{FeatureInputs, TensorPlan},
    reciprocal_tensor_witness::TensorWitness,
};
use crate::plan::{
    execution::{Phase, Program, Slot},
    runtime::{ComputeState, Plan},
};
use std::collections::HashMap;
use zkie_core::{pcs::whir::Scalar, protocols::range};
pub type Tables = HashMap<Slot, Vec<Scalar>>;
pub struct TensorTables {
    pub row: Tables,
    pub statistics: Tables,
    pub mean: Tables,
    pub product: Tables,
    pub affine: Tables,
}
fn field(values: &[i64]) -> Vec<Scalar> {
    values.iter().copied().map(range::signed).collect()
}
fn pack(
    values: &[i64],
    tokens: usize,
    features: usize,
    chunk: usize,
    width: usize,
) -> Result<Vec<Scalar>, &'static str> {
    if values.len()
        != tokens
            .checked_mul(features)
            .ok_or("tensor relation shape")?
        || chunk.checked_mul(width).ok_or("tensor relation shape")? + width > features
    {
        return Err("tensor relation shape");
    }
    Ok((0..tokens)
        .flat_map(|r| {
            values[r * features + chunk * width..r * features + (chunk + 1) * width]
                .iter()
                .copied()
                .map(range::signed)
        })
        .collect())
}
fn put_feature(
    m: &mut Tables,
    f: &FeatureInputs,
    w: &TensorWitness,
    tokens: usize,
    features: usize,
    width: usize,
    produces_normalized: bool,
) -> Result<(), &'static str> {
    if f.remainders.len() != w.remainder_limbs.len() {
        return Err("tensor relation limbs");
    }
    for (k, &s) in f.normalized.iter().enumerate() {
        if !produces_normalized {
            m.insert(s, pack(&w.normalized, tokens, features, k, width)?);
        }
        for (r, (slots, limb)) in f.remainders.iter().zip(&w.remainder_limbs).enumerate() {
            if produces_normalized || (r == 1 && f.middle.is_some()) {
                continue;
            }
            let &s = slots.get(k).ok_or("tensor relation chunks")?;
            m.insert(s, pack(limb, tokens, features, k, width)?);
        }
    }
    match (&f.middle, &w.split_fragments) {
        (None, None) => {}
        (Some(slots), Some(parts)) => {
            for k in 0..f.normalized.len() {
                for j in 0..2 {
                    m.insert(slots[j][k], pack(&parts[j], tokens, features, k, width)?);
                }
            }
        }
        _ => return Err("tensor split shape"),
    }
    Ok(())
}
fn run<D>(plan: &Plan, input: &Tables, drive: &D) -> Result<Tables, &'static str>
where
    D: Fn(
        &Program<ComputeState, &'static str>,
        &mut ComputeState,
        Phase,
    ) -> Result<(), &'static str>,
{
    let args: Vec<_> = input.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    plan.compute_from_terminals(&args, |p, s, phase| drive(p, s, phase))
}
fn zero(t: &Tables, roots: &[Slot]) -> Result<(), &'static str> {
    for slot in roots {
        if t.get(slot)
            .ok_or("tensor relation root")?
            .iter()
            .any(|&v| v != Scalar::new(0))
        {
            return Err("tensor relation nonzero");
        }
    }
    Ok(())
}
/// Build all deterministic relation tables. This uses one host witness and does
/// not establish proof, ranges, terminal authentication, or public masking.
pub fn compute<D>(
    plan: &TensorPlan,
    w: &TensorWitness,
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
    drive: D,
) -> Result<TensorTables, &'static str>
where
    D: Fn(
        &Program<ComputeState, &'static str>,
        &mut ComputeState,
        Phase,
    ) -> Result<(), &'static str>,
{
    let tokens = 1usize << plan.token_bits;
    let width = 1usize << plan.feature_bits;
    let chunks = plan.affine.normalized.len();
    let features = chunks.checked_mul(width).ok_or("tensor relation shape")?;
    if gamma.len() != features
        || beta.len() != features
        || w.row_terminals.len() != plan.row.terminals.len()
        || w.mean.len() != tokens
        || w.reciprocal.len() != tokens
        || w.mean_remainder.len() != tokens
    {
        return Err("tensor relation shape");
    }
    let mut m = Tables::new();
    for (t, v) in plan.row.terminals.iter().zip(&w.row_terminals) {
        if v.len() != tokens {
            return Err("tensor row shape");
        }
        let mut encoded = field(v);
        if let Some(padding) = &w.pcs_padding_row {
            let i = plan
                .row
                .terminals
                .iter()
                .position(|x| x.slot == t.slot)
                .ok_or("tensor row padding")?;
            let value = *padding.get(i).ok_or("tensor row padding")?;
            encoded.resize(
                1usize << zkie_core::pcs::whir::Backend::minimum_num_variables(),
                range::signed(value),
            );
        }
        m.insert(t.slot, encoded);
    }
    let row = run(&plan.row.plan, &m, &drive)?;
    zero(&row, &plan.row.roots)?;
    let mut m = Tables::new();
    put_feature(
        &mut m,
        &plan.statistics.feature,
        w,
        tokens,
        features,
        width,
        false,
    )?;
    for (&dst, &src) in plan
        .statistics
        .statistics
        .iter()
        .zip(&plan.row.statistics)
        .filter(|_| !plan.statistics.virtualized)
    {
        let i = plan
            .row
            .terminals
            .iter()
            .position(|t| t.slot == src)
            .ok_or("statistics source")?;
        m.insert(dst, field(&w.row_terminals[i]));
    }
    let statistics = run(&plan.statistics.plan, &m, &drive)?;
    if plan.statistics.virtualized {
        for (&dst, &src) in plan.statistics.statistics.iter().zip(&plan.row.statistics) {
            let i = plan
                .row
                .terminals
                .iter()
                .position(|t| t.slot == src)
                .ok_or("statistics source")?;
            let expected = &w.row_terminals[i];
            let values = statistics.get(&dst).ok_or("statistics output")?;
            if values.len() != tokens * width
                || (0..tokens).any(|r| {
                    (0..width).any(|j| values[r * width + j] != range::signed(expected[r]))
                })
            {
                return Err("statistics output mismatch");
            }
        }
    } else {
        zero(&statistics, &plan.statistics.roots)?;
    }
    let mut m = Tables::new();
    put_feature(
        &mut m,
        &plan.mean.feature,
        w,
        tokens,
        features,
        width,
        false,
    )?;
    m.insert(plan.mean.reciprocal, field(&w.reciprocal));
    m.insert(plan.mean.mean_remainder, field(&w.mean_remainder));
    if plan.mean.rhs.len() != w.mean_rhs.len() || plan.mean.carries.len() != w.mean_carries.len() {
        return Err("tensor mean shape");
    }
    for (&s, v) in plan.mean.rhs.iter().zip(&w.mean_rhs) {
        m.insert(s, field(v));
    }
    for (&s, v) in plan.mean.carries.iter().zip(&w.mean_carries) {
        m.insert(s, field(v));
    }
    let mean = run(&plan.mean.plan, &m, &drive)?;
    zero(&mean, &plan.mean.roots)?;
    let mut m = Tables::new();
    put_feature(
        &mut m,
        &plan.product.feature,
        w,
        tokens,
        features,
        width,
        true,
    )?;
    for (k, &s) in plan.product.input.iter().enumerate() {
        m.insert(s, pack(x, tokens, features, k, width)?);
    }
    m.insert(plan.product.mean, field(&w.mean));
    m.insert(plan.product.reciprocal, field(&w.reciprocal));
    let product = run(&plan.product.plan, &m, &drive)?;
    zero(&product, &plan.product.roots)?;
    let mut m = Tables::new();
    for k in 0..chunks {
        m.insert(
            plan.affine.normalized[k],
            pack(&w.normalized, tokens, features, k, width)?,
        );
        m.insert(
            plan.affine.gamma[k],
            field(&gamma[k * width..(k + 1) * width]),
        );
        m.insert(
            plan.affine.beta[k],
            field(&beta[k * width..(k + 1) * width]),
        );
    }
    let affine = run(&plan.affine.plan, &m, &drive)?;
    for k in 0..chunks {
        if affine
            .get(&plan.affine.output[k])
            .ok_or("tensor affine output")?
            != &pack(&w.unmasked_output, tokens, features, k, width)?
        {
            return Err("tensor affine mismatch");
        }
    }
    Ok(TensorTables {
        row,
        statistics,
        mean,
        product,
        affine,
    })
}

//! Native-to-tensor bounded high-limb comparison prototype.
//! The caller must first authenticate the two row high bits and their
//! disjointness, and must route all unrelated claims to their sources.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{
    arithmetic::affine_broadcast as affine,
    opening::{OpeningBoundary, OpeningRole},
    range,
    tensor::axis_map::AxisMap,
};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub value: Commitment,
    pub gap: Commitment,
}
pub struct Data {
    pub value: ProverData,
    pub gap: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    value_range: range::Proof,
    gap_range: range::Proof,
    equation: affine::Proof,
}

/// `row_index` maps every tensor element to its authenticated source row.
/// This host calculation is not the proof of that mapping.
pub fn compute(
    row_j: &[u8],
    row_index: impl Fn(usize) -> usize,
    values: &[u8],
) -> Result<(Vec<i64>, Vec<i64>), &'static str> {
    let mut k = Vec::with_capacity(values.len());
    let mut gap = Vec::with_capacity(values.len());
    for (i, &v) in values.iter().enumerate() {
        let j = *row_j.get(row_index(i)).ok_or("bounded broadcast row")?;
        if j > 2 || v > j {
            return Err("bounded broadcast value");
        }
        k.push(v as i64);
        gap.push((j - v) as i64);
    }
    Ok((k, gap))
}
pub fn commit(b: &Backend, value: &[i64], gap: &[i64]) -> Result<(Roots, Data), &'static str> {
    let n = 1usize
        .checked_shl(b.num_variables() as u32)
        .ok_or("bounded broadcast shape")?;
    let commit = |v: &[i64]| {
        if v.len() != n {
            return Err("bounded broadcast shape");
        }
        b.commit(
            &v.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .map_err(|_| "bounded broadcast commit")
    };
    let (value, vd) = commit(value)?;
    let (gap, gd) = commit(gap)?;
    Ok((Roots { value, gap }, Data { value: vd, gap: gd }))
}
fn scoped(binding: &[u8]) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("bounded broadcast binding");
    }
    let mut b = binding.to_vec();
    b.extend_from_slice(b"zkie-bounded-broadcast-v1");
    Ok(b)
}
fn statement<'a>(
    rows: &'a Backend,
    tensor: &'a Backend,
    map: &AxisMap,
    hi0: &'a Commitment,
    hi1: &'a Commitment,
    roots: &'a Roots,
) -> Result<affine::Statement<'a>, &'static str> {
    let full = AxisMap::new(
        tensor.num_variables(),
        (0..tensor.num_variables()).collect(),
    )?;
    let col = |backend, root, coefficient, map| affine::Column {
        backend,
        root,
        coefficient,
        role: OpeningRole::Dynamic,
        map,
        zero_axes: Vec::new(),
    };
    Ok(affine::Statement {
        columns: vec![
            col(rows, hi0, Scalar::new(1), map.clone()),
            col(rows, hi1, Scalar::new(2), map.clone()),
            col(tensor, &roots.value, -Scalar::new(1), full.clone()),
            col(tensor, &roots.gap, -Scalar::new(1), full),
        ],
        constant: Scalar::new(0),
    })
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    map: &AxisMap,
    hi0: &Commitment,
    hi1: &Commitment,
    hi0_data: &ProverData,
    hi1_data: &ProverData,
    roots: &Roots,
    data: &Data,
    values: &[i64],
    gaps: &[i64],
    binding: &[u8],
) -> Result<Proof, &'static str> {
    let scope = scoped(binding)?;
    let vr = {
        let _scope = crate::metrics::Scope::new("tail-high");
        range::prove_bound(
            boundary,
            tensor,
            &roots.value,
            data.value.clone(),
            values,
            0,
            2,
            &scope,
        )?
    };
    let gr = {
        let _scope = crate::metrics::Scope::new("tail-gap");
        range::prove_bound(
            boundary,
            tensor,
            &roots.gap,
            data.gap.clone(),
            gaps,
            0,
            2,
            &scope,
        )?
    };
    let equation = affine::prove(
        boundary,
        tensor,
        &statement(rows, tensor, map, hi0, hi1, roots)?,
        &[
            hi0_data.clone(),
            hi1_data.clone(),
            data.value.clone(),
            data.gap.clone(),
        ],
        &scope,
    )?;
    Ok(Proof {
        value_range: vr,
        gap_range: gr,
        equation,
    })
}
#[allow(clippy::too_many_arguments)]
pub fn verify(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    map: &AxisMap,
    hi0: &Commitment,
    hi1: &Commitment,
    roots: &Roots,
    p: &Proof,
    binding: &[u8],
) -> Result<(), &'static str> {
    let scope = scoped(binding)?;
    {
        let _scope = crate::metrics::Scope::new("tail-high");
        range::verify_bound(boundary, tensor, &roots.value, 0, 2, &p.value_range, &scope)?;
    }
    {
        let _scope = crate::metrics::Scope::new("tail-gap");
        range::verify_bound(boundary, tensor, &roots.gap, 0, 2, &p.gap_range, &scope)?;
    }
    affine::verify(
        boundary,
        tensor,
        &statement(rows, tensor, map, hi0, hi1, roots)?,
        &p.equation,
        &scope,
    )
}

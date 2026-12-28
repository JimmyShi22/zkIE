//! Exact inclusive interval on a virtual tensor; all returned claims remain pending.
//! Reuses Core range proofs and merge, without committing the input tensor.
use super::GraphBoundary;
use zkie_core::{
    pcs::whir::{Backend, Scalar},
    protocols::{multipoint, range},
    Transcript,
};
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: Vec<range::VirtualProof>,
    merge: multipoint::Proof,
}
fn intervals(min: i64, max: i64) -> Result<Vec<(i64, u8)>, &'static str> {
    if min > max || min > 0 || max < 0 {
        return Err("virtual bound interval/padding");
    }
    let span = (i128::from(max) - i128::from(min) + 1) as u128;
    let bits = (128 - (span - 1).leading_zeros()).max(1) as u8;
    let top =
        i64::try_from(i128::from(max) - (1i128 << bits) + 1).map_err(|_| "virtual bound width")?;
    range::checked_bounds(min, bits)?;
    range::checked_bounds(top, bits)?;
    Ok(if top == min {
        vec![(min, bits)]
    } else {
        vec![(min, bits), (top, bits)]
    })
}
fn binding(base: &[u8], min: i64, max: i64) -> Result<Vec<u8>, &'static str> {
    if base.is_empty() {
        return Err("virtual bound binding");
    }
    let mut b = b"virtual-inclusive-bound-v1".to_vec();
    b.extend((base.len() as u64).to_le_bytes());
    b.extend(base);
    b.extend(min.to_le_bytes());
    b.extend(max.to_le_bytes());
    Ok(b)
}
pub fn prove(
    b: &Backend,
    values: &[i64],
    min: i64,
    max: i64,
    base: &[u8],
    consumer: &multipoint::Evaluation,
) -> Result<(Proof, multipoint::Evaluation), &'static str> {
    let bounds = intervals(min, max)?;
    let bind = binding(base, min, max)?;
    if values.len() != 1usize << b.num_variables() || values.iter().any(|&v| v < min || v > max) {
        return Err("virtual bound values");
    }
    let mut claims = vec![consumer.clone()];
    let mut ranges = Vec::new();
    for (i, (lo, bits)) in bounds.into_iter().enumerate() {
        let _scope =
            zkie_core::metrics::Scope::new(if i == 0 { "bound-lower" } else { "bound-upper" });
        let mut tag = bind.clone();
        tag.extend((i as u64).to_le_bytes());
        let (p, c) = range::prove_virtual_bound(&GraphBoundary, b, values, lo, bits, &tag)?;
        ranges.push(p);
        claims.push(c);
    }
    let table: Vec<Scalar> = values.iter().copied().map(range::signed).collect();
    let mut ctx = b.context();
    ctx.append(b"virtual-bound-merge", &bind);
    let (claim, merge) = multipoint::prove(&mut ctx, 0, &claims, &table)?;
    Ok((Proof { ranges, merge }, claim))
}
pub fn verify(
    b: &Backend,
    min: i64,
    max: i64,
    base: &[u8],
    consumer: &multipoint::Evaluation,
    p: &Proof,
) -> Result<multipoint::Evaluation, &'static str> {
    let bounds = intervals(min, max)?;
    let bind = binding(base, min, max)?;
    if p.ranges.len() != bounds.len() {
        return Err("virtual bound proof count");
    }
    let mut claims = vec![consumer.clone()];
    for (i, ((lo, bits), p)) in bounds.into_iter().zip(&p.ranges).enumerate() {
        let _scope =
            zkie_core::metrics::Scope::new(if i == 0 { "bound-lower" } else { "bound-upper" });
        let mut tag = bind.clone();
        tag.extend((i as u64).to_le_bytes());
        claims.push(range::verify_virtual_bound(
            &GraphBoundary,
            b,
            lo,
            bits,
            p,
            &tag,
        )?);
    }
    let mut ctx = b.context();
    ctx.append(b"virtual-bound-merge", &bind);
    multipoint::verify(&mut ctx, 0, &claims, &p.merge)
}

//! Virtual input/output conversion. Only the bounded remainder is committed.
//! The caller merges the quotient range claim with all consumers and closes
//! the returned source evaluation against the same producer polynomial.
use super::{Config, Witness};
use crate::pcs::whir::{Backend, Commitment, Opening, ProverData, Scalar};
use crate::protocols::{
    multipoint::Evaluation,
    opening::{OpeningBoundary, OpeningRole},
    range,
    tensor::{axis_map::AxisMap, broadcast},
};
#[derive(serde::Serialize, serde::Deserialize)]
pub struct PreparedProof {
    pub remainder: Commitment,
    quotient_range: range::strategy::VirtualProof,
    remainder_range: range::strategy::Proof,
}
pub struct Prepared {
    pub proof: PreparedProof,
    data: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    pub prepared: PreparedProof,
    pub value: Scalar,
    opening: Opening,
}
fn scope(base: &[u8], c: Config, root: &Commitment) -> Result<Vec<u8>, &'static str> {
    c.validate()?;
    if base.is_empty() || !c.numerator_range_implied()? {
        return Err("rescale binding/range");
    }
    let mut s = base.to_vec();
    s.extend_from_slice(b"zkie-rescale-virtual-v2");
    s.extend(bincode::serialize(&(c, root)).map_err(|_| "rescale encoding")?);
    Ok(s)
}
pub fn binding(base: &[u8], c: Config, p: &PreparedProof) -> Result<Vec<u8>, &'static str> {
    let mut s = scope(base, c, &p.remainder)?;
    s.extend(bincode::serialize(p).map_err(|_| "rescale preparation")?);
    Ok(s)
}
pub fn prepare(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    w: &Witness,
    c: Config,
    base: &[u8],
) -> Result<(Prepared, Evaluation), &'static str> {
    let _scope = crate::metrics::Scope::new("rescale");
    c.validate()?;
    let n = 1usize << b.num_variables();
    if w.quotient.len() != n || w.remainder.len() != n || w.numerator.len() != n {
        return Err("rescale shape");
    }
    let values: Vec<_> = w.remainder.iter().copied().map(range::signed).collect();
    let source = witness_source(c, base, b"remainder")?;
    let (root, data) = b
        .commit_ready_named(&source, &[values])
        .map_err(|_| "rescale remainder commitment")?
        .pop()
        .ok_or("rescale remainder")?;
    scope(base, c, &root)?;
    let qb = witness_source(c, base, b"quotient-range-v3")?;
    let rb = witness_source(c, base, b"remainder-range-v3")?;
    let (quotient_range, claim) = c.range_strategy.prove_virtual(
        boundary,
        b,
        &w.quotient,
        c.quotient_min,
        c.quotient_bits,
        &qb,
    )?;
    let remainder_range =
        c.range_strategy
            .prove(boundary, b, &root, &data, &w.remainder, 0, c.shift, &rb)?;
    Ok((
        Prepared {
            proof: PreparedProof {
                remainder: root,
                quotient_range,
                remainder_range,
            },
            data,
        },
        claim,
    ))
}
pub fn verify_prepared(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    p: &PreparedProof,
    base: &[u8],
) -> Result<Evaluation, &'static str> {
    let _scope = crate::metrics::Scope::new("rescale");
    scope(base, c, &p.remainder)?;
    let q = c.range_strategy.verify_virtual(
        boundary,
        b,
        c.quotient_min,
        c.quotient_bits,
        &p.quotient_range,
        &witness_source(c, base, b"quotient-range-v3")?,
    )?;
    c.range_strategy.verify(
        boundary,
        b,
        &p.remainder,
        0,
        c.shift,
        &p.remainder_range,
        &witness_source(c, base, b"remainder-range-v3")?,
    )?;
    Ok(q)
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    p: Prepared,
    q: &Evaluation,
    base: &[u8],
) -> Result<(Proof, Evaluation), &'static str> {
    let _scope = crate::metrics::Scope::new("rescale");
    let s = binding(base, c, &p.proof)?;
    let map = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
    let (value, opening) = broadcast::prove_native(
        boundary,
        b,
        OpeningRole::Dynamic,
        &p.proof.remainder,
        &p.data,
        &map,
        &q.point,
        &s,
    )?;
    let source = Evaluation {
        point: q.point.clone(),
        value: q.value * Scalar::new(1u64 << c.shift) + value - range::signed(c.offset),
    };
    Ok((
        Proof {
            prepared: p.proof,
            value,
            opening,
        },
        source,
    ))
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    p: &Proof,
    q: &Evaluation,
    base: &[u8],
) -> Result<Evaluation, &'static str> {
    let _scope = crate::metrics::Scope::new("rescale");
    let s = binding(base, c, &p.prepared)?;
    let map = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
    broadcast::verify_native(
        boundary,
        b,
        OpeningRole::Dynamic,
        &p.prepared.remainder,
        &map,
        &q.point,
        p.value,
        &s,
        &p.opening,
    )?;
    Ok(Evaluation {
        point: q.point.clone(),
        value: q.value * Scalar::new(1u64 << c.shift) + p.value - range::signed(c.offset),
    })
}

fn witness_source(c: Config, base: &[u8], role: &[u8]) -> Result<Vec<u8>, &'static str> {
    bincode::serialize(&(b"rescale-forward-witness-v1", base, c, role))
        .map_err(|_| "rescale identity")
}
pub fn collect_witnesses(
    b: &Backend,
    w: &Witness,
    c: Config,
    base: &[u8],
) -> Result<(), &'static str> {
    c.validate()?;
    let source = witness_source(c, base, b"remainder")?;
    b.register_ready(
        &source,
        &[w.remainder.iter().copied().map(range::signed).collect()],
    )
    .map_err(|_| "rescale preparation")?;
    c.range_strategy.register(
        b,
        &source,
        0,
        &w.remainder,
        0,
        c.shift,
        &witness_source(c, base, b"remainder-range-v3")?,
    )?;
    c.range_strategy.register_virtual(
        b,
        &w.quotient,
        c.quotient_min,
        c.quotient_bits,
        &witness_source(c, base, b"quotient-range-v3")?,
    )
}

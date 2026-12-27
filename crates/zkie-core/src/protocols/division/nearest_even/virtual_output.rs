//! Nearest-even conversion with virtual numerator and rounded result.
//! Parity, half quotient and signed remainder are protocol witnesses.
//! The caller binds this preparation before choosing downstream points and
//! closes every returned rounded-range and numerator evaluation.
use super::*;
use crate::protocols::{
    arithmetic::affine_broadcast as affine_view,
    multipoint::Evaluation,
    opening::OpeningRole,
    tensor::{axis_map::AxisMap, broadcast},
};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct PreparedProof {
    pub roots: Roots,
    ranges: Vec<range::Proof>,
    rounded_range: range::VirtualProof,
    linear: Vec<linear::Proof>,
    product: Vec<product::Proof>,
}
pub struct Prepared {
    pub proof: PreparedProof,
    data: Data,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    pub prepared: PreparedProof,
    rounded: affine_view::Proof,
    remainder_value: Scalar,
    remainder_opening: crate::pcs::whir::Opening,
}
pub fn binding(
    base: &[u8],
    config: Config,
    min: i64,
    bits: u8,
    p: &PreparedProof,
) -> Result<Vec<u8>, &'static str> {
    let mut s = scope(base, config)?;
    s.extend_from_slice(b"virtual-rounded-v1");
    s.extend_from_slice(&min.to_le_bytes());
    s.push(bits);
    s.extend(bincode::serialize(p).map_err(|_| "RNE encoding")?);
    Ok(s)
}
fn roots_scope(
    base: &[u8],
    config: Config,
    min: i64,
    bits: u8,
    roots: &Roots,
) -> Result<Vec<u8>, &'static str> {
    let mut s = scope(base, config)?;
    s.extend_from_slice(b"virtual-rounded-ranges-v1");
    s.extend_from_slice(&min.to_le_bytes());
    s.push(bits);
    s.extend(bincode::serialize(roots).map_err(|_| "RNE roots encoding")?);
    Ok(s)
}
pub fn prepare(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    w: &Witness,
    config: Config,
    min: i64,
    bits: u8,
    base: &[u8],
) -> Result<(Prepared, Evaluation), &'static str> {
    let (_, half, specs) = parameters(config)?;
    range::checked_bounds(min, bits)?;
    if w.columns.len() != COUNT
        || w.columns
            .iter()
            .any(|v| v.len() != 1usize << b.num_variables())
    {
        return Err("RNE shape");
    }
    // No commitment to INPUT or ROUNDED. Duplicate placeholders are never opened.
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for column in &w.columns[2..] {
        let scalars: Vec<_> = column.iter().copied().map(signed).collect();
        let (r, d) = b
            .commit(&scalars, &mut b.context())
            .map_err(|_| "RNE auxiliary commit")?;
        roots.push(r);
        data.push(d);
    }
    roots.insert(0, roots[0].clone());
    roots.insert(0, roots[0].clone());
    data.insert(0, data[0].clone());
    data.insert(0, data[0].clone());
    let roots = Roots { columns: roots };
    let data = Data { columns: data };
    let s = roots_scope(base, config, min, bits, &roots)?;
    let (rounded_range, claim) =
        range::prove_virtual_bound(boundary, b, &w.columns[K], min, bits, &s)?;
    let mut ranges = Vec::new();
    for &(i, lo, width) in specs.iter().skip(1) {
        ranges.push(range::prove_bound(
            boundary,
            b,
            &roots.columns[i],
            data.columns[i].clone(),
            &w.columns[i],
            lo,
            width,
            &s,
        )?);
    }
    let mut linears = Vec::new();
    for (form, constant) in forms(1i64 << config.shift, half).into_iter().skip(2) {
        let st = affine(&roots, &form, constant);
        let ds: Vec<_> = form.iter().map(|(i, _)| data.columns[*i].clone()).collect();
        linears.push(linear::prove(
            boundary,
            linear::Version::Variables(b.num_variables()),
            b,
            &st,
            &ds,
        )?);
    }
    let mut products = Vec::new();
    for (a, c, out) in [(P, AP, FP), (P, AM, FM)] {
        let av: Vec<_> = w.columns[a].iter().copied().map(signed).collect();
        let cv: Vec<_> = w.columns[c].iter().copied().map(signed).collect();
        products.push(product::prove(
            boundary,
            product::Version::Variables(b.num_variables()),
            b,
            &product_roots(&roots, a, c, out),
            &product_data(&data, a, c, out),
            &av,
            &cv,
        )?);
    }
    Ok((
        Prepared {
            proof: PreparedProof {
                roots,
                ranges,
                rounded_range,
                linear: linears,
                product: products,
            },
            data,
        },
        claim,
    ))
}
pub fn verify_prepared(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    min: i64,
    bits: u8,
    p: &PreparedProof,
    base: &[u8],
) -> Result<Evaluation, &'static str> {
    let (_, half, specs) = parameters(config)?;
    range::checked_bounds(min, bits)?;
    if p.roots.columns.len() != COUNT
        || p.ranges.len() != specs.len() - 1
        || p.linear.len() != 2
        || p.product.len() != 2
        || p.roots.columns[0] != p.roots.columns[R]
        || p.roots.columns[1] != p.roots.columns[R]
    {
        return Err("RNE proof shape");
    }
    let s = roots_scope(base, config, min, bits, &p.roots)?;
    let claim = range::verify_virtual_bound(boundary, b, min, bits, &p.rounded_range, &s)?;
    for ((i, lo, width), proof) in specs.into_iter().skip(1).zip(&p.ranges) {
        range::verify_bound(boundary, b, &p.roots.columns[i], lo, width, proof, &s)?;
    }
    for ((form, constant), proof) in forms(1i64 << config.shift, half)
        .into_iter()
        .skip(2)
        .zip(&p.linear)
    {
        linear::verify(
            boundary,
            linear::Version::Variables(b.num_variables()),
            b,
            &affine(&p.roots, &form, constant),
            proof,
        )?;
    }
    for ((a, c, out), proof) in [(P, AP, FP), (P, AM, FM)].into_iter().zip(&p.product) {
        product::verify(
            boundary,
            product::Version::Variables(b.num_variables()),
            b,
            &product_roots(&p.roots, a, c, out),
            proof,
        )?;
    }
    Ok(claim)
}
fn rounded_statement<'a>(
    b: &'a Backend,
    roots: &'a Roots,
) -> Result<affine_view::Statement<'a>, &'static str> {
    Ok(affine_view::Statement {
        columns: vec![(H, 2), (P, 1)]
            .into_iter()
            .map(|(i, c)| {
                Ok(affine_view::Column {
                    backend: b,
                    root: &roots.columns[i],
                    coefficient: signed(c),
                    role: OpeningRole::Dynamic,
                    map: AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?,
                    zero_axes: vec![],
                })
            })
            .collect::<Result<_, &'static str>>()?,
        constant: signed(0),
    })
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    min: i64,
    bits: u8,
    p: Prepared,
    claim: &Evaluation,
    base: &[u8],
) -> Result<(Proof, Evaluation), &'static str> {
    let s = binding(base, config, min, bits, &p.proof)?;
    let rounded = affine_view::prove_evaluation(
        boundary,
        b,
        &rounded_statement(b, &p.proof.roots)?,
        &[p.data.columns[H].clone(), p.data.columns[P].clone()],
        &s,
        claim,
    )?;
    let map = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
    let (value, opening) = broadcast::prove_native(
        boundary,
        b,
        OpeningRole::Dynamic,
        &p.proof.roots.columns[R],
        &p.data.columns[R],
        &map,
        &claim.point,
        &s,
    )?;
    let source = Evaluation {
        point: claim.point.clone(),
        value: claim.value * signed(1i64 << config.shift) + value,
    };
    Ok((
        Proof {
            prepared: p.proof,
            rounded,
            remainder_value: value,
            remainder_opening: opening,
        },
        source,
    ))
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    min: i64,
    bits: u8,
    p: &Proof,
    claim: &Evaluation,
    base: &[u8],
) -> Result<Evaluation, &'static str> {
    let s = binding(base, config, min, bits, &p.prepared)?;
    affine_view::verify_evaluation(
        boundary,
        b,
        &rounded_statement(b, &p.prepared.roots)?,
        &s,
        claim,
        &p.rounded,
    )?;
    let map = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
    broadcast::verify_native(
        boundary,
        b,
        OpeningRole::Dynamic,
        &p.prepared.roots.columns[R],
        &map,
        &claim.point,
        p.remainder_value,
        &s,
        &p.remainder_opening,
    )?;
    Ok(Evaluation {
        point: claim.point.clone(),
        value: claim.value * signed(1i64 << config.shift) + p.remainder_value,
    })
}

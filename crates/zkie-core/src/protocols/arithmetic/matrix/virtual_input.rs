//! Matrix reduction with deferred input claims.
//! Successful verification only yields claims. The caller must route each
//! claim to the corresponding upstream producer before accepting a proof.
use super::{basis, point, Shape};
use crate::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::protocols::sumcheck::product_sumcheck;
use crate::Transcript;

pub struct Statement {
    pub shape: Shape,
    pub chunk_bits: usize,
    pub chunks: usize,
    pub binding: Vec<u8>,
    pub weight: Commitment,
    pub output: Commitment,
}
pub struct Data {
    pub weight: ProverData,
    pub output: ProverData,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputClaim {
    pub point: Vec<Scalar>,
    pub value: Scalar,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    output_value: Scalar,
    output_opening: Opening,
    reduction: product_sumcheck::Proof<Scalar>,
    inputs: Vec<Scalar>,
    weight_value: Scalar,
    weight_opening: Opening,
}
fn context(b: &Backend, s: &Statement) -> Result<Context, &'static str> {
    let (_, k, _, _) = s.shape.bits(b)?;
    if s.binding.is_empty()
        || s.chunk_bits > k
        || s.chunks == 0
        || s.chunks > (1usize << (k - s.chunk_bits))
    {
        return Err("virtual matrix configuration");
    }
    let mut c = b.context();
    c.append(b"zkie-matrix-virtual-input-v1", b"");
    c.append(b"binding", &s.binding);
    for n in [
        s.shape.rows,
        s.shape.inner,
        s.shape.columns,
        s.chunk_bits,
        s.chunks,
    ] {
        c.append(b"dimension", &(n as u64).to_le_bytes());
    }
    b.bind_commitment(&s.weight, &mut c)
        .map_err(|_| "matrix weight root")?;
    b.bind_commitment(&s.output, &mut c)
        .map_err(|_| "matrix output root")?;
    Ok(c)
}
fn challenges(c: &mut Context, r: usize, col: usize) -> (Vec<Scalar>, Vec<Scalar>) {
    let columns = (0..col).map(|_| c.challenge(b"matrix-column")).collect();
    let rows = (0..r).map(|_| c.challenge(b"matrix-row")).collect();
    (rows, columns)
}
fn evaluate(table: &[Scalar], coords: &[Scalar]) -> Result<Scalar, &'static str> {
    let expected = 1usize
        .checked_shl(coords.len() as u32)
        .ok_or("claim shape")?;
    if table.len() != expected {
        return Err("claim shape");
    }
    let factors = basis(coords);
    Ok(table
        .iter()
        .zip(factors)
        .fold(Scalar::new(0), |a, (v, f)| a + *v * f))
}
fn claims(
    s: &Statement,
    row: &[Scalar],
    k: &[Scalar],
    values: &[Scalar],
) -> Result<Vec<InputClaim>, &'static str> {
    if values.len() != s.chunks || k.len() != s.shape.inner.trailing_zeros() as usize {
        return Err("virtual claims");
    }
    let mut point = k[..s.chunk_bits].to_vec();
    point.extend_from_slice(row);
    Ok(values
        .iter()
        .map(|&value| InputClaim {
            point: point.clone(),
            value,
        })
        .collect())
}
fn combined(s: &Statement, k: &[Scalar], values: &[Scalar]) -> Result<Scalar, &'static str> {
    if values.len() != s.chunks || s.chunk_bits > k.len() {
        return Err("virtual claims");
    }
    let factors = basis(&k[s.chunk_bits..]);
    Ok(values
        .iter()
        .zip(factors)
        .fold(Scalar::new(0), |a, (v, f)| a + *v * f))
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement,
    d: &Data,
    chunks: &[Vec<Scalar>],
    weight: &[Scalar],
) -> Result<(Proof, Vec<InputClaim>), &'static str> {
    let (r, k, col, n) = s.shape.bits(b)?;
    let mut ctx = context(b, s)?;
    if chunks.len() != s.chunks || weight.len() != (1usize << n) {
        return Err("matrix table shape");
    }
    let chunk_len = 1usize
        .checked_shl((s.chunk_bits + r) as u32)
        .ok_or("chunk shape")?;
    if chunks.iter().any(|x| x.len() != chunk_len) {
        return Err("chunk shape");
    }
    let (rt, rc) = challenges(&mut ctx, r, col);
    let output_point = point(&rc, &rt, n);
    let (output_opening, output_value) = boundary
        .open(
            b,
            OpeningRole::Dynamic,
            &s.output,
            d.output.clone(),
            &output_point,
            &mut ctx,
        )
        .map_err(|_| "matrix output opening")?;
    let rows = basis(&rt);
    let columns = basis(&rc);
    let width = 1usize << s.chunk_bits;
    let mut left = vec![Scalar::new(0); s.shape.inner];
    let mut right = left.clone();
    for (i, chunk) in chunks.iter().enumerate() {
        for (t, &factor) in rows.iter().enumerate() {
            for k0 in 0..width {
                left[i * width + k0] += chunk[k0 + width * t] * factor;
            }
        }
    }
    for (j, &factor) in columns.iter().enumerate() {
        for k0 in 0..s.shape.inner {
            right[k0] += weight[k0 + s.shape.inner * j] * factor;
        }
    }
    let (sum, reduction, end) =
        product_sumcheck::prove::<F, _>(&left, &right, &mut ctx).map_err(|_| "matrix reduction")?;
    if sum != output_value || end.claim.point.len() != k {
        return Err("matrix product");
    }
    let mut p = end.claim.point[..s.chunk_bits].to_vec();
    p.extend_from_slice(&rt);
    let values = chunks
        .iter()
        .map(|x| evaluate(x, &p))
        .collect::<Result<Vec<_>, _>>()?;
    if combined(s, &end.claim.point, &values)? != end.left {
        return Err("matrix input claims");
    }
    let weight_point = point(&end.claim.point, &rc, n);
    let (weight_opening, weight_value) = boundary
        .open(
            b,
            OpeningRole::Static,
            &s.weight,
            d.weight.clone(),
            &weight_point,
            &mut ctx,
        )
        .map_err(|_| "matrix weight opening")?;
    if weight_value != end.right {
        return Err("matrix weight terminal");
    }
    let claims = claims(s, &rt, &end.claim.point, &values)?;
    Ok((
        Proof {
            output_value,
            output_opening,
            reduction,
            inputs: values,
            weight_value,
            weight_opening,
        },
        claims,
    ))
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement,
    p: &Proof,
) -> Result<Vec<InputClaim>, &'static str> {
    let (r, k, col, n) = s.shape.bits(b)?;
    let mut ctx = context(b, s)?;
    let (rt, rc) = challenges(&mut ctx, r, col);
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            &s.output,
            &point(&rc, &rt, n),
            &p.output_value,
            &p.output_opening,
            &mut ctx,
        )
        .map_err(|_| "matrix output opening")?;
    let end = product_sumcheck::verify::<F, _>(k, &p.output_value, &p.reduction, &mut ctx)
        .map_err(|_| "matrix reduction")?;
    boundary
        .verify(
            b,
            OpeningRole::Static,
            &s.weight,
            &point(&end.point, &rc, n),
            &p.weight_value,
            &p.weight_opening,
            &mut ctx,
        )
        .map_err(|_| "matrix weight opening")?;
    if combined(s, &end.point, &p.inputs)? * p.weight_value != end.product {
        return Err("matrix terminal");
    }
    claims(s, &rt, &end.point, &p.inputs)
}

//! Positive part of an authenticated bounded source plus a public offset.
//! Caller must authenticate the source interval and close all opening obligations.
use crate::protocols::{
    arithmetic::{affine, pointwise_product},
    multipoint::Evaluation,
    opening::OpeningBoundary,
    range,
};
use crate::{
    pcs::whir::{Backend, Commitment, ProverData, Scalar},
    Transcript,
};
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub input_min: i64,
    pub input_max: i64,
    pub offset: i64,
}
impl Config {
    pub fn widths(self) -> Result<(u8, u8), &'static str> {
        let center = ((1i128 << 64) - (1i128 << 32)) / 2;
        if [self.input_min, self.input_max, self.offset]
            .iter()
            .any(|&v| i128::from(v).abs() > center)
        {
            return Err("positive part centered inputs");
        }
        let lo = i128::from(self.input_min) + i128::from(self.offset);
        let hi = i128::from(self.input_max) + i128::from(self.offset);
        if self.input_min > self.input_max {
            return Err("positive part input bounds");
        }
        let bits = |x: u128| ((128 - x.leading_zeros()) as u8).max(1);
        let a = bits(hi.max(0) as u128);
        let d = bits((-lo).max(0) as u128);
        if a > 62 || d > 62 {
            return Err("positive part width");
        }
        let pa = (1i128 << a) - 1;
        let nd = (1i128 << d) - 1;
        let center = ((1i128 << 64) - (1i128 << 32)) / 2;
        if pa.checked_mul(nd).ok_or("positive part capacity")? > center
            || pa - lo > center
            || hi + nd > center
            || lo < -center
            || hi > center
        {
            return Err("positive part capacity");
        }
        range::checked_bounds(0, a)?;
        range::checked_bounds(0, d)?;
        Ok((a, d))
    }
}
pub struct Witness {
    pub positive: Vec<i64>,
    pub negative: Vec<i64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub positive: Commitment,
    pub negative: Commitment,
}
pub struct Data {
    pub positive: ProverData,
    pub negative: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    positive_range: range::Proof,
    negative_range: range::Proof,
    equation: affine::Proof,
    zero: pointwise_product::VirtualProof,
}
pub fn compute(c: Config, input: &[i64]) -> Result<Witness, &'static str> {
    c.widths()?;
    let mut positive = Vec::with_capacity(input.len());
    let mut negative = Vec::with_capacity(input.len());
    for &v in input {
        if v < c.input_min || v > c.input_max {
            return Err("positive part input");
        }
        let a = i128::from(v) + i128::from(c.offset);
        positive.push(i64::try_from(a.max(0)).map_err(|_| "positive part integer")?);
        negative.push(i64::try_from((-a).max(0)).map_err(|_| "positive part integer")?);
    }
    Ok(Witness { positive, negative })
}
pub fn commit(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let commit = |v: &[i64]| {
        b.commit(
            &v.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .map_err(|_| "positive part commit")
    };
    let (positive, pd) = commit(&w.positive)?;
    let (negative, nd) = commit(&w.negative)?;
    Ok((
        Roots { positive, negative },
        Data {
            positive: pd,
            negative: nd,
        },
    ))
}
fn statement(c: Config, input: &Commitment, r: &Roots) -> affine::Statement {
    affine::Statement {
        roots: vec![r.positive.clone(), r.negative.clone(), input.clone()],
        coefficients: vec![range::signed(1), range::signed(-1), range::signed(-1)],
        constant: range::signed(-c.offset),
    }
}
fn zero_claim(
    b: &Backend,
    c: Config,
    input: &Commitment,
    r: &Roots,
    binding: &[u8],
) -> Result<Evaluation, &'static str> {
    c.widths()?;
    if binding.is_empty() {
        return Err("positive part binding");
    }
    let mut ctx = b.context();
    ctx.append(b"zkie-positive-part-v1", binding);
    ctx.append(
        b"config",
        &bincode::serialize(&c).map_err(|_| "positive part config")?,
    );
    for root in [input, &r.positive, &r.negative] {
        b.bind_commitment(root, &mut ctx)
            .map_err(|_| "positive part root")?;
    }
    Ok(Evaluation {
        point: (0..b.num_variables())
            .map(|_| ctx.challenge(b"zero-point"))
            .collect(),
        value: Scalar::new(0),
    })
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    input: &Commitment,
    input_data: &ProverData,
    r: &Roots,
    d: &Data,
    w: &Witness,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    let _scope = crate::metrics::Scope::new("positive-part");
    let (a, n) = c.widths()?;
    let positive_range = range::prove(
        boundary,
        b,
        &r.positive,
        d.positive.clone(),
        &w.positive,
        0,
        a,
    )?;
    let negative_range = range::prove(
        boundary,
        b,
        &r.negative,
        d.negative.clone(),
        &w.negative,
        0,
        n,
    )?;
    let equation = affine::prove(
        boundary,
        affine::Version::Variables(b.num_variables()),
        b,
        &statement(c, input, r),
        &[d.positive.clone(), d.negative.clone(), input_data.clone()],
    )?;
    let claim = zero_claim(b, c, input, r, binding)?;
    let zero = pointwise_product::prove_virtual(
        boundary,
        b,
        &r.positive,
        &r.negative,
        &d.positive,
        &d.negative,
        &w.positive
            .iter()
            .copied()
            .map(range::signed)
            .collect::<Vec<_>>(),
        &w.negative
            .iter()
            .copied()
            .map(range::signed)
            .collect::<Vec<_>>(),
        &claim,
        binding,
    )?;
    Ok(Proof {
        positive_range,
        negative_range,
        equation,
        zero,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    input: &Commitment,
    r: &Roots,
    p: &Proof,
    binding: &[u8],
) -> Result<(), &'static str> {
    let _scope = crate::metrics::Scope::new("positive-part");
    let (a, n) = c.widths()?;
    range::verify(boundary, b, &r.positive, 0, a, &p.positive_range)?;
    range::verify(boundary, b, &r.negative, 0, n, &p.negative_range)?;
    affine::verify(
        boundary,
        affine::Version::Variables(b.num_variables()),
        b,
        &statement(c, input, r),
        &p.equation,
    )?;
    let claim = zero_claim(b, c, input, r, binding)?;
    pointwise_product::verify_virtual(
        boundary,
        b,
        &r.positive,
        &r.negative,
        &claim,
        binding,
        &p.zero,
    )
}

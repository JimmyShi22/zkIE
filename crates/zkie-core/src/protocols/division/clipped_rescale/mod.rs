//! Composition of existing range, affine and product relations for
//! I = max(floor((X + offset)/2^shift) + cutoff, 0), X <= 0.
//! No quotient column is committed. The caller closes source/output claims.
pub mod endpoint;
pub mod wide;

use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{
    arithmetic::{affine, pointwise_product},
    multipoint::Evaluation,
    opening::OpeningBoundary,
    range,
    shape::Shape,
};
use crate::Transcript;

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub shift: u8,
    pub offset: i64,
    pub cutoff: i64,
    pub input_bits: u8,
}
impl Config {
    pub fn widths(self) -> Result<(u8, u8), &'static str> {
        if self.shift == 0
            || self.shift > 62
            || self.input_bits == 0
            || self.input_bits > 62
            || self.cutoff <= 0
            || (self.offset != 0 && self.offset != 1i64 << (self.shift - 1))
        {
            return Err("clipped rescale configuration");
        }
        let a = 1i128 << self.shift;
        let lo = -((1i128 << self.input_bits) - 1);
        let qlo = (lo + i128::from(self.offset)).div_euclid(a);
        let bits = |v: u128| ((128 - v.leading_zeros()) as u8).max(1);
        let ib = bits(self.cutoff as u128);
        let tb = bits((-qlo - i128::from(self.cutoff)).max(0) as u128);
        range::checked_bounds(lo as i64, self.input_bits)?;
        range::checked_bounds(0, ib)?;
        range::checked_bounds(0, tb)?;
        let imax = (1i128 << ib) - 1;
        let tmax = (1i128 << tb) - 1;
        // All candidate integer residuals must lie strictly between -p and p.
        // Thus equality in the field lifts to integer equality. Checking this
        // before relying on the equation avoids circular range reasoning.
        let p = (1i128 << 64) - (1i128 << 32) + 1;
        let rhslo = a * (-i128::from(self.cutoff) - tmax) - i128::from(self.offset);
        let rhshi = a * (imax - i128::from(self.cutoff)) + a - 1 - i128::from(self.offset);
        if lo - rhshi <= -p || -rhslo >= p || imax * tmax >= p {
            return Err("clipped rescale field capacity");
        }
        Ok((ib, tb))
    }
}
pub struct Witness {
    pub input: Vec<i64>,
    pub index: Vec<i64>,
    pub tail: Vec<i64>,
    pub remainder: Vec<i64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub input: Commitment,
    pub index: Commitment,
    pub tail: Commitment,
    pub remainder: Commitment,
}
pub struct Data {
    pub input: ProverData,
    pub index: ProverData,
    pub tail: ProverData,
    pub remainder: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: Vec<range::Proof>,
    equation: affine::Proof,
    complement: pointwise_product::VirtualProof,
}
pub fn compute(c: Config, values: &[i64]) -> Result<Witness, &'static str> {
    c.widths()?;
    range::check_values(values, -((1i64 << c.input_bits) - 1), c.input_bits)?;
    let a = 1i128 << c.shift;
    let mut w = Witness {
        input: values.to_vec(),
        index: Vec::new(),
        tail: Vec::new(),
        remainder: Vec::new(),
    };
    for &x in values {
        let v = i128::from(x) + i128::from(c.offset);
        let q = v.div_euclid(a) + i128::from(c.cutoff);
        w.index
            .push(i64::try_from(q.max(0)).map_err(|_| "clipped rescale integer")?);
        w.tail
            .push(i64::try_from((-q).max(0)).map_err(|_| "clipped rescale integer")?);
        w.remainder.push(v.rem_euclid(a) as i64);
    }
    Ok(w)
}
pub fn commit(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let n = Shape::new(b.num_variables())?.lanes();
    let commit = |v: &[i64]| {
        if v.len() != n {
            return Err("clipped rescale shape");
        }
        b.commit(
            &v.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .map_err(|_| "clipped rescale commit")
    };
    let (input, di) = commit(&w.input)?;
    let (index, dx) = commit(&w.index)?;
    let (tail, dt) = commit(&w.tail)?;
    let (remainder, dr) = commit(&w.remainder)?;
    Ok((
        Roots {
            input,
            index,
            tail,
            remainder,
        },
        Data {
            input: di,
            index: dx,
            tail: dt,
            remainder: dr,
        },
    ))
}
fn statement(c: Config, r: &Roots) -> affine::Statement {
    let a = Scalar::new(1u64 << c.shift);
    affine::Statement {
        roots: vec![
            r.input.clone(),
            r.index.clone(),
            r.tail.clone(),
            r.remainder.clone(),
        ],
        coefficients: vec![Scalar::new(1), -a, a, range::signed(-1)],
        constant: range::signed(c.offset) + a * range::signed(c.cutoff),
    }
}
fn scope(c: Config, binding: &[u8]) -> Result<Vec<u8>, &'static str> {
    c.widths()?;
    if binding.is_empty() {
        return Err("clipped rescale binding");
    }
    let mut out = binding.to_vec();
    out.extend_from_slice(b"zkie-clipped-rescale-v1");
    out.extend_from_slice(&bincode::serialize(&c).map_err(|_| "clipped rescale encoding")?);
    Ok(out)
}
fn zero(b: &Backend, r: &Roots, binding: &[u8]) -> Result<Evaluation, &'static str> {
    let mut ctx = b.context();
    ctx.append(b"clipped-rescale", binding);
    for root in [&r.input, &r.index, &r.tail, &r.remainder] {
        b.bind_commitment(root, &mut ctx)
            .map_err(|_| "clipped rescale root")?;
    }
    Ok(Evaluation {
        point: (0..b.num_variables())
            .map(|_| ctx.challenge(b"zero-point"))
            .collect(),
        value: Scalar::new(0),
    })
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    r: &Roots,
    d: &Data,
    w: &Witness,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    let _scope = crate::metrics::Scope::new("clipped-rescale");
    let binding = scope(c, binding)?;
    let (ib, tb) = c.widths()?;
    let mut ranges = Vec::new();
    for (name, root, data, values, min, bits) in [
        (
            "delta",
            &r.input,
            &d.input,
            &w.input,
            -((1i64 << c.input_bits) - 1),
            c.input_bits,
        ),
        ("index", &r.index, &d.index, &w.index, 0, ib),
        ("tail", &r.tail, &d.tail, &w.tail, 0, tb),
        (
            "remainder",
            &r.remainder,
            &d.remainder,
            &w.remainder,
            0,
            c.shift,
        ),
    ] {
        let _range_scope = crate::metrics::Scope::new(name);
        ranges.push(range::prove_bound(
            boundary,
            b,
            root,
            data.clone(),
            values,
            min,
            bits,
            &binding,
        )?);
    }
    let equation = affine::prove(
        boundary,
        affine::Version::Variables(b.num_variables()),
        b,
        &statement(c, r),
        &[
            d.input.clone(),
            d.index.clone(),
            d.tail.clone(),
            d.remainder.clone(),
        ],
    )?;
    let claim = zero(b, r, &binding)?;
    let complement = pointwise_product::prove_virtual(
        boundary,
        b,
        &r.index,
        &r.tail,
        &d.index,
        &d.tail,
        &w.index
            .iter()
            .copied()
            .map(range::signed)
            .collect::<Vec<_>>(),
        &w.tail
            .iter()
            .copied()
            .map(range::signed)
            .collect::<Vec<_>>(),
        &claim,
        &binding,
    )?;
    Ok(Proof {
        ranges,
        equation,
        complement,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    r: &Roots,
    p: &Proof,
    binding: &[u8],
) -> Result<(), &'static str> {
    let _scope = crate::metrics::Scope::new("clipped-rescale");
    let binding = scope(c, binding)?;
    let (ib, tb) = c.widths()?;
    if p.ranges.len() != 4 {
        return Err("clipped rescale range count");
    }
    for ((name, root, min, bits), proof) in [
        (
            "delta",
            &r.input,
            -((1i64 << c.input_bits) - 1),
            c.input_bits,
        ),
        ("index", &r.index, 0, ib),
        ("tail", &r.tail, 0, tb),
        ("remainder", &r.remainder, 0, c.shift),
    ]
    .into_iter()
    .zip(&p.ranges)
    {
        let _range_scope = crate::metrics::Scope::new(name);
        range::verify_bound(boundary, b, root, min, bits, proof, &binding)?;
    }
    affine::verify(
        boundary,
        affine::Version::Variables(b.num_variables()),
        b,
        &statement(c, r),
        &p.equation,
    )?;
    pointwise_product::verify_virtual(
        boundary,
        b,
        &r.index,
        &r.tail,
        &zero(b, r, &binding)?,
        &binding,
        &p.complement,
    )
}

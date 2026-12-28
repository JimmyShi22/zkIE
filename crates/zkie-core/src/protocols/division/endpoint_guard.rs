//! Research-only endpoint and remainder guard using existing Core relations.
//! Caller authenticates index/remainder roots and proves remainder range.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{
    arithmetic::{affine, pointwise_product as product},
    opening::OpeningBoundary,
    range,
};
use p3_field::Field;
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub endpoint: i64,
    pub shift: u8,
}
impl Config {
    fn validate(self) -> Result<u8, &'static str> {
        if self.endpoint <= 0 || self.shift == 0 || self.shift > 61 {
            return Err("endpoint configuration");
        }
        let bits = (64 - self.endpoint.unsigned_abs().leading_zeros()) as u8;
        if bits > 30 {
            return Err("endpoint width");
        }
        range::checked_bounds(0, bits)?;
        range::checked_bounds(0, self.shift)?;
        Ok(bits)
    }
}
pub struct Witness {
    pub distance: Vec<i64>,
    pub flag: Vec<i64>,
    pub complement: Vec<i64>,
    pub inverse: Vec<Scalar>,
    pub adjusted: Vec<i64>,
    pub slack: Vec<i64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub distance: Commitment,
    pub flag: Commitment,
    pub complement: Commitment,
    pub inverse: Commitment,
    pub adjusted: Commitment,
    pub slack: Commitment,
}
pub struct Data {
    pub distance: ProverData,
    pub flag: ProverData,
    pub complement: ProverData,
    pub inverse: ProverData,
    pub adjusted: ProverData,
    pub slack: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: Vec<range::Proof>,
    distance: affine::Proof,
    complement: affine::Proof,
    adjusted: affine::Proof,
    inverse: product::Proof,
    slack: product::Proof,
}
pub fn compute(c: Config, index: &[i64], remainder: &[i64]) -> Result<Witness, &'static str> {
    c.validate()?;
    if index.len() != remainder.len() {
        return Err("endpoint shape");
    }
    let h = 1i64 << (c.shift - 1);
    let a = 1i64 << c.shift;
    let mut w = Witness {
        distance: vec![],
        flag: vec![],
        complement: vec![],
        inverse: vec![],
        adjusted: vec![],
        slack: vec![],
    };
    for (&i, &r) in index.iter().zip(remainder) {
        if !(0..=c.endpoint).contains(&i) || !(0..a).contains(&r) {
            return Err("endpoint input");
        }
        let d = c.endpoint - i;
        let flag = i64::from(d == 0);
        if flag == 1 && r > h {
            return Err("endpoint remainder");
        }
        w.distance.push(d);
        w.flag.push(flag);
        w.complement.push(1 - flag);
        w.inverse.push(if d == 0 {
            Scalar::new(0)
        } else {
            Scalar::new(d as u64).inverse()
        });
        w.adjusted.push(h - r);
        w.slack.push(if flag == 1 { h - r } else { 0 });
    }
    Ok(w)
}
pub fn commit(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let n = 1usize
        .checked_shl(b.num_variables() as u32)
        .ok_or("endpoint shape")?;
    let commit = |v: &[Scalar]| {
        if v.len() != n {
            return Err("endpoint shape");
        }
        b.commit(v, &mut b.context()).map_err(|_| "endpoint commit")
    };
    let scalars = |v: &[i64]| v.iter().copied().map(range::signed).collect::<Vec<_>>();
    let (distance, dd) = commit(&scalars(&w.distance))?;
    let (flag, fd) = commit(&scalars(&w.flag))?;
    let (complement, cd) = commit(&scalars(&w.complement))?;
    let (inverse, id) = commit(&w.inverse)?;
    let (adjusted, ad) = commit(&scalars(&w.adjusted))?;
    let (slack, sd) = commit(&scalars(&w.slack))?;
    Ok((
        Roots {
            distance,
            flag,
            complement,
            inverse,
            adjusted,
            slack,
        },
        Data {
            distance: dd,
            flag: fd,
            complement: cd,
            inverse: id,
            adjusted: ad,
            slack: sd,
        },
    ))
}
fn scope(c: Config, binding: &[u8]) -> Result<Vec<u8>, &'static str> {
    c.validate()?;
    if binding.is_empty() {
        return Err("endpoint binding");
    }
    let mut out = binding.to_vec();
    out.extend_from_slice(b"zkie-endpoint-guard-research-v1");
    out.extend_from_slice(&bincode::serialize(&c).map_err(|_| "endpoint config")?);
    Ok(out)
}
fn distance(c: Config, index: &Commitment, r: &Roots) -> affine::Statement {
    affine::Statement {
        roots: vec![r.distance.clone(), index.clone()],
        coefficients: vec![Scalar::new(1), Scalar::new(1)],
        constant: -range::signed(c.endpoint),
    }
}
fn complement(r: &Roots) -> affine::Statement {
    affine::Statement {
        roots: vec![r.flag.clone(), r.complement.clone()],
        coefficients: vec![Scalar::new(1), Scalar::new(1)],
        constant: -Scalar::new(1),
    }
}
fn adjusted(c: Config, remainder: &Commitment, r: &Roots) -> affine::Statement {
    affine::Statement {
        roots: vec![r.adjusted.clone(), remainder.clone()],
        coefficients: vec![Scalar::new(1), Scalar::new(1)],
        constant: -Scalar::new(1u64 << (c.shift - 1)),
    }
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    index: &Commitment,
    index_data: &ProverData,
    index_values: &[i64],
    remainder: &Commitment,
    remainder_data: &ProverData,
    r: &Roots,
    d: &Data,
    w: &Witness,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    let ib = c.validate()?;
    let bind = scope(c, binding)?;
    let mut ranges = Vec::new();
    for (root, data, values, bits) in [
        (index, index_data, index_values, ib),
        (&r.distance, &d.distance, &w.distance, ib),
        (&r.flag, &d.flag, &w.flag, 1),
        (&r.slack, &d.slack, &w.slack, c.shift),
    ] {
        ranges.push(range::prove_bound(
            boundary,
            b,
            root,
            data.clone(),
            values,
            0,
            bits,
            &bind,
        )?);
    }
    let v = || affine::Version::Variables(b.num_variables());
    let dist = affine::prove(
        boundary,
        v(),
        b,
        &distance(c, index, r),
        &[d.distance.clone(), index_data.clone()],
    )?;
    let comp = affine::prove(
        boundary,
        v(),
        b,
        &complement(r),
        &[d.flag.clone(), d.complement.clone()],
    )?;
    let adj = affine::prove(
        boundary,
        v(),
        b,
        &adjusted(c, remainder, r),
        &[d.adjusted.clone(), remainder_data.clone()],
    )?;
    let scalars = |v: &[i64]| v.iter().copied().map(range::signed).collect::<Vec<_>>();
    let version = || product::Version::Variables(b.num_variables());
    let inv = product::prove(
        boundary,
        version(),
        b,
        &product::Roots {
            left: r.distance.clone(),
            right: r.inverse.clone(),
            output: r.complement.clone(),
        },
        &product::Data {
            left: d.distance.clone(),
            right: d.inverse.clone(),
            output: d.complement.clone(),
        },
        &scalars(&w.distance),
        &w.inverse,
    )?;
    let slack = product::prove(
        boundary,
        version(),
        b,
        &product::Roots {
            left: r.flag.clone(),
            right: r.adjusted.clone(),
            output: r.slack.clone(),
        },
        &product::Data {
            left: d.flag.clone(),
            right: d.adjusted.clone(),
            output: d.slack.clone(),
        },
        &scalars(&w.flag),
        &scalars(&w.adjusted),
    )?;
    Ok(Proof {
        ranges,
        distance: dist,
        complement: comp,
        adjusted: adj,
        inverse: inv,
        slack,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    index: &Commitment,
    remainder: &Commitment,
    r: &Roots,
    p: &Proof,
    binding: &[u8],
) -> Result<(), &'static str> {
    let ib = c.validate()?;
    let bind = scope(c, binding)?;
    if p.ranges.len() != 4 {
        return Err("endpoint range count");
    }
    for ((root, bits), proof) in [
        (index, ib),
        (&r.distance, ib),
        (&r.flag, 1),
        (&r.slack, c.shift),
    ]
    .into_iter()
    .zip(&p.ranges)
    {
        range::verify_bound(boundary, b, root, 0, bits, proof, &bind)?;
    }
    let v = || affine::Version::Variables(b.num_variables());
    affine::verify(boundary, v(), b, &distance(c, index, r), &p.distance)?;
    affine::verify(boundary, v(), b, &complement(r), &p.complement)?;
    affine::verify(boundary, v(), b, &adjusted(c, remainder, r), &p.adjusted)?;
    let pv = || product::Version::Variables(b.num_variables());
    product::verify(
        boundary,
        pv(),
        b,
        &product::Roots {
            left: r.distance.clone(),
            right: r.inverse.clone(),
            output: r.complement.clone(),
        },
        &p.inverse,
    )?;
    product::verify(
        boundary,
        pv(),
        b,
        &product::Roots {
            left: r.flag.clone(),
            right: r.adjusted.clone(),
            output: r.slack.clone(),
        },
        &p.slack,
    )
}

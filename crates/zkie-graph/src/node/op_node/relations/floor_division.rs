//! Signed Euclidean floor division with a positive, bounded denominator.
//! Caller must bind input/output roots into an encompassing graph.
use crate::{
    node::op_node::linear_relation as linear, node::op_node::product_relation as product,
    node::op_node::range8 as range,
};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
const N: usize = 0;
const D: usize = 1;
const Q: usize = 2;
const R: usize = 3;
const DQ: usize = 4;
const SLACK: usize = 5;
const COUNT: usize = 6;
fn lanes(b: &Backend) -> Result<usize, &'static str> {
    zkie_core::protocols::shape::Shape::new(b.num_variables()).map(|s| s.lanes())
}
pub const NUMERATOR: usize = N;
pub const DENOMINATOR: usize = D;
pub const QUOTIENT: usize = Q;
const RANGES: [(usize, i64, u8); COUNT] = [
    (N, -(1i64 << 43), 44),
    (D, 1, 20),
    (Q, -(1i64 << 23), 24),
    (R, 0, 20),
    (DQ, -(1i64 << 43), 44),
    (SLACK, 0, 20),
];
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub columns: Vec<Commitment>,
}
pub struct Data {
    pub columns: Vec<ProverData>,
}
pub struct Witness {
    pub columns: Vec<Vec<i64>>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: Vec<range::Proof>,
    linears: Vec<linear::Proof>,
    product: product::Proof,
}
pub fn compute(n: &[i64], d: &[i64]) -> Result<Witness, &'static str> {
    if zkie_core::protocols::shape::Shape::from_lanes(n.len()).is_err() || d.len() != n.len() {
        return Err("shape");
    }
    let mut out = vec![Vec::with_capacity(n.len()); COUNT];
    for (&n, &d) in n.iter().zip(d) {
        if !(-(1i64 << 43)..(1i64 << 43)).contains(&n) || !(1..=(1i64 << 20)).contains(&d) {
            return Err("input range");
        }
        let q = n.div_euclid(d);
        let r = n.rem_euclid(d);
        if !(-(1i64 << 23)..(1i64 << 23)).contains(&q) {
            return Err("quotient range");
        }
        let dq = d.checked_mul(q).ok_or("overflow")?;
        let slack = d - r - 1;
        for (c, v) in out.iter_mut().zip([n, d, q, r, dq, slack]) {
            c.push(v);
        }
    }
    for &(i, min, width) in &RANGES {
        let lo = min as i128;
        let hi = lo + (1i128 << width);
        if out[i]
            .iter()
            .any(|&v| (v as i128) < lo || (v as i128) >= hi)
        {
            return Err("witness range");
        }
    }
    Ok(Witness { columns: out })
}
pub fn commit_witness(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let count = lanes(b)?;
    if w.columns.len() != COUNT || w.columns.iter().any(|v| v.len() != count) {
        return Err("shape");
    }
    let (mut roots, mut data) = (Vec::new(), Vec::new());
    for col in &w.columns {
        let v: Vec<_> = col.iter().copied().map(signed).collect();
        let (r, d) = b.commit(&v, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        data.push(d);
    }
    Ok((Roots { columns: roots }, Data { columns: data }))
}
fn forms() -> Vec<(Vec<(usize, i64)>, i64)> {
    vec![
        (vec![(N, 1), (DQ, -1), (R, -1)], 0),
        (vec![(SLACK, 1), (D, -1), (R, 1)], 1),
    ]
}
fn affine(r: &Roots, f: &[(usize, i64)], c: i64) -> linear::Statement {
    linear::Statement {
        roots: f.iter().map(|(i, _)| r.columns[*i].clone()).collect(),
        coefficients: f.iter().map(|(_, v)| signed(*v)).collect(),
        constant: signed(c),
    }
}
fn pr(r: &Roots) -> product::Roots {
    product::Roots {
        left: r.columns[D].clone(),
        right: r.columns[Q].clone(),
        output: r.columns[DQ].clone(),
    }
}
fn pd(d: &Data) -> product::Data {
    product::Data {
        left: d.columns[D].clone(),
        right: d.columns[Q].clone(),
        output: d.columns[DQ].clone(),
    }
}
pub fn prove(b: &Backend, r: &Roots, d: &Data, w: &Witness) -> Result<Proof, &'static str> {
    let count = lanes(b)?;
    if r.columns.len() != COUNT
        || d.columns.len() != COUNT
        || w.columns.len() != COUNT
        || w.columns.iter().any(|v| v.len() != count)
    {
        return Err("shape");
    }
    let mut ranges = Vec::new();
    for &(i, min, width) in &RANGES {
        ranges.push(range::prove(
            b,
            &r.columns[i],
            d.columns[i].clone(),
            &w.columns[i],
            min,
            width,
        )?);
    }
    let mut linears = Vec::new();
    for (f, c) in forms() {
        let ds: Vec<_> = f.iter().map(|(i, _)| d.columns[*i].clone()).collect();
        linears.push(linear::prove(b, &affine(r, &f, c), &ds)?);
    }
    let a: Vec<_> = w.columns[D].iter().copied().map(signed).collect();
    let c: Vec<_> = w.columns[Q].iter().copied().map(signed).collect();
    let product = product::prove(b, &pr(r), &pd(d), &a, &c)?;
    Ok(Proof {
        ranges,
        linears,
        product,
    })
}
pub fn verify(b: &Backend, r: &Roots, p: &Proof) -> Result<(), &'static str> {
    let fs = forms();
    if r.columns.len() != COUNT || p.ranges.len() != COUNT || p.linears.len() != fs.len() {
        return Err("shape");
    }
    for ((i, min, width), v) in RANGES.into_iter().zip(&p.ranges) {
        range::verify(b, &r.columns[i], min, width, v)?;
    }
    for ((f, c), v) in fs.into_iter().zip(&p.linears) {
        linear::verify(b, &affine(r, &f, c), v)?;
    }
    product::verify(b, &pr(r), &p.product)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn euclidean_boundaries() {
        let mut n = vec![0; 256];
        n[..7].copy_from_slice(&[-7, -6, -1, 0, 1, 6, 7]);
        let w = compute(&n, &vec![3; 256]).unwrap();
        assert_eq!(&w.columns[Q][..7], &[-3, -2, -1, 0, 0, 2, 2]);
        assert_eq!(&w.columns[R][..7], &[2, 0, 2, 0, 1, 0, 1]);
        assert!(compute(&n, &vec![0; 256]).is_err());
    }
    #[test]
    fn inconsistent_remainder_is_rejected() {
        use zkie_core::pcs::whir::Parameters;
        let b = Backend::new(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let mut w = compute(&vec![-7; 256], &vec![3; 256]).unwrap();
        w.columns[R][0] = 1;
        let (r, data) = commit_witness(&b, &w).unwrap();
        assert!(prove(&b, &r, &data, &w).is_err());
    }
    #[test]
    fn component_roundtrip() {
        use zkie_core::pcs::whir::Parameters;
        let b = Backend::new(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let n: Vec<_> = (0..256).map(|i| i as i64 - 128).collect();
        let d = vec![7; 256];
        let w = compute(&n, &d).unwrap();
        let (r, data) = commit_witness(&b, &w).unwrap();
        let t = std::time::Instant::now();
        let p = prove(&b, &r, &data, &w).unwrap();
        eprintln!("floor prove={:?}", t.elapsed());
        let t = std::time::Instant::now();
        verify(&b, &r, &p).unwrap();
        eprintln!("floor verify={:?}", t.elapsed());
    }
}

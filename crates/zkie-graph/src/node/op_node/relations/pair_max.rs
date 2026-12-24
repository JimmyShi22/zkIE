//! Bounded signed lane-wise maximum research component.
//! The caller must bind both inputs and the output to its graph.
use crate::{
    node::op_node::linear_relation as linear, node::op_node::product_relation as product,
    node::op_node::range8 as range,
};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
const A: usize = 0;
const B: usize = 1;
const D: usize = 2;
const FLAG: usize = 3;
const OTHER: usize = 4;
const ND: usize = 5;
const POS: usize = 6;
const NEG: usize = 7;
const Y: usize = 8;
const COUNT: usize = 9;
fn lanes(b: &Backend) -> Result<usize, &'static str> {
    zkie_core::protocols::shape::Shape::new(b.num_variables()).map(|s| s.lanes())
}
pub const LEFT: usize = A;
pub const RIGHT: usize = B;
pub const OUTPUT: usize = Y;
const RANGES: [(usize, i64, u8); 5] = [
    (A, -(1 << 30), 31),
    (B, -(1 << 30), 31),
    (FLAG, 0, 1),
    (POS, 0, 31),
    (NEG, 0, 31),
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
    products: Vec<product::Proof>,
}
pub fn compute(a: &[i64], b: &[i64]) -> Result<Witness, &'static str> {
    if zkie_core::protocols::shape::Shape::from_lanes(a.len()).is_err() || b.len() != a.len() {
        return Err("shape");
    }
    let mut columns = vec![Vec::with_capacity(a.len()); COUNT];
    for (&a, &b) in a.iter().zip(b) {
        if !(-(1 << 30)..(1 << 30)).contains(&a) || !(-(1 << 30)..(1 << 30)).contains(&b) {
            return Err("input range");
        }
        let d = a - b;
        let flag = i64::from(d >= 0);
        let other = 1 - flag;
        let nd = -d - 1;
        let pos = flag * d;
        let neg = other * nd;
        for (c, v) in columns
            .iter_mut()
            .zip([a, b, d, flag, other, nd, pos, neg, b + pos])
        {
            c.push(v);
        }
    }
    Ok(Witness { columns })
}
pub fn commit_witness(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let count = lanes(b)?;
    if w.columns.len() != COUNT || w.columns.iter().any(|v| v.len() != count) {
        return Err("shape");
    }
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for col in &w.columns {
        let v: Vec<_> = col.iter().map(|&x| signed(x)).collect();
        let (r, d) = b.commit(&v, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        data.push(d);
    }
    Ok((Roots { columns: roots }, Data { columns: data }))
}
fn forms() -> Vec<(Vec<(usize, i64)>, i64)> {
    vec![
        (vec![(D, 1), (A, -1), (B, 1)], 0),
        (vec![(FLAG, 1), (OTHER, 1)], -1),
        (vec![(ND, 1), (D, 1)], 1),
        (vec![(Y, 1), (B, -1), (POS, -1)], 0),
    ]
}
fn affine(r: &Roots, f: &[(usize, i64)], c: i64) -> linear::Statement {
    linear::Statement {
        roots: f.iter().map(|(i, _)| r.columns[*i].clone()).collect(),
        coefficients: f.iter().map(|(_, x)| signed(*x)).collect(),
        constant: signed(c),
    }
}
fn pr(r: &Roots, a: usize, b: usize, c: usize) -> product::Roots {
    product::Roots {
        left: r.columns[a].clone(),
        right: r.columns[b].clone(),
        output: r.columns[c].clone(),
    }
}
fn pd(d: &Data, a: usize, b: usize, c: usize) -> product::Data {
    product::Data {
        left: d.columns[a].clone(),
        right: d.columns[b].clone(),
        output: d.columns[c].clone(),
    }
}
pub fn prove(b: &Backend, r: &Roots, d: &Data, w: &Witness) -> Result<Proof, &'static str> {
    let count = lanes(b)?;
    if r.columns.len() != COUNT
        || d.columns.len() != COUNT
        || w.columns.len() != COUNT
        || w.columns.iter().any(|x| x.len() != count)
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
    let mut ps = Vec::new();
    for (a, c, out) in [(FLAG, D, POS), (OTHER, ND, NEG)] {
        let av: Vec<_> = w.columns[a].iter().map(|&x| signed(x)).collect();
        let cv: Vec<_> = w.columns[c].iter().map(|&x| signed(x)).collect();
        ps.push(product::prove(
            b,
            &pr(r, a, c, out),
            &pd(d, a, c, out),
            &av,
            &cv,
        )?);
    }
    Ok(Proof {
        ranges,
        linears,
        products: ps,
    })
}
pub fn verify(b: &Backend, r: &Roots, p: &Proof) -> Result<(), &'static str> {
    if r.columns.len() != COUNT
        || p.ranges.len() != RANGES.len()
        || p.linears.len() != forms().len()
        || p.products.len() != 2
    {
        return Err("shape");
    }
    for ((i, min, width), proof) in RANGES.into_iter().zip(&p.ranges) {
        range::verify(b, &r.columns[i], min, width, proof)?;
    }
    for ((f, c), proof) in forms().into_iter().zip(&p.linears) {
        linear::verify(b, &affine(r, &f, c), proof)?;
    }
    for ((a, c, out), proof) in [(FLAG, D, POS), (OTHER, ND, NEG)]
        .into_iter()
        .zip(&p.products)
    {
        product::verify(b, &pr(r, a, c, out), proof)?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn boundaries_and_component_roundtrip() {
        let b = Backend::new(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let mut a: Vec<_> = (0..256).map(|i| i as i64 - 128).collect();
        let mut c: Vec<_> = (0..256).map(|i| 127 - i as i64).collect();
        a[..5].copy_from_slice(&[-(1 << 30), (1 << 30) - 1, 0, 1, -1]);
        c[..5].copy_from_slice(&[(1 << 30) - 1, -(1 << 30), 0, 0, 0]);
        let w = compute(&a, &c).unwrap();
        for i in 0..256 {
            assert_eq!(w.columns[Y][i], a[i].max(c[i]));
        }
        let (roots, data) = commit_witness(&b, &w).unwrap();
        let start = std::time::Instant::now();
        let mut p = prove(&b, &roots, &data, &w).unwrap();
        let proving = start.elapsed();
        let start = std::time::Instant::now();
        verify(&b, &roots, &p).unwrap();
        let verifying = start.elapsed();
        let bytes = bincode::serialize(&p).unwrap();
        eprintln!(
            "prove={proving:?} verify={verifying:?} proof_bytes={}",
            bytes.len()
        );
        let last = p.products.pop().unwrap();
        assert!(verify(&b, &roots, &p).is_err());
        p.products.push(last);
        let decoded: Proof = bincode::deserialize(&bytes).unwrap();
        verify(&b, &roots, &decoded).unwrap();
    }
}

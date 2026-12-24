//! Signed integer RNE division by a positive, per-row denominator.
//!
//! This bounded research component composes existing range, linear and product
//! relations. It is not a complete Model, approved proof DAG or production
//! security claim. The caller must bind the N, D and Q roots to its own graph.
use crate::{
    node::op_node::linear_relation as linear, node::op_node::product_relation as product,
    node::op_node::range8 as range,
};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};

const N: usize = 0;
const D: usize = 1;
const Q: usize = 2;
const R: usize = 3;
const H: usize = 4;
const P: usize = 5;
const CP: usize = 6;
const CM: usize = 7;
const AP: usize = 8;
const AM: usize = 9;
const FP: usize = 10;
const FM: usize = 11;
const DQ: usize = 12;
const COUNT: usize = 13;
pub const NUMERATOR_COLUMN: usize = N;
pub const DENOMINATOR_COLUMN: usize = D;
pub const QUOTIENT_COLUMN: usize = Q;
const RANGE: [(usize, i64, u8); 13] = [
    (N, -(1i64 << 35), 36),
    (D, 1, 20),
    (Q, -(1i64 << 15), 16),
    (R, -(1i64 << 20), 21),
    (H, -(1i64 << 14), 15),
    (P, 0, 1),
    (CP, 0, 22),
    (CM, 0, 22),
    (AP, -1, 22),
    (AM, -1, 22),
    (FP, 0, 22),
    (FM, 0, 22),
    (DQ, -(1i64 << 35), 36),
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

/// Exactly 256 lanes. Padding lanes must be selected and bound by the caller.
pub fn compute(n: &[i64], d: &[i64]) -> Result<Witness, &'static str> {
    if n.len() != 256 || d.len() != 256 {
        return Err("shape");
    }
    let mut columns = vec![Vec::with_capacity(256); COUNT];
    for (&n, &d) in n.iter().zip(d) {
        if !(-(1i64 << 35)..(1i64 << 35)).contains(&n) || !(1..=(1i64 << 20)).contains(&d) {
            return Err("input range");
        }
        let floor = n.div_euclid(d);
        let rem = n.rem_euclid(d);
        let q = if rem > d - rem || (rem == d - rem && floor.rem_euclid(2) != 0) {
            floor + 1
        } else {
            floor
        };
        if !(-(1i64 << 15)..(1i64 << 15)).contains(&q) {
            return Err("quotient range");
        }
        let dq = d * q;
        let r = n - dq;
        let h = q.div_euclid(2);
        let p = q.rem_euclid(2);
        let cp = d + 2 * r;
        let cm = d - 2 * r;
        let ap = cp - 1;
        let am = cm - 1;
        let values = [n, d, q, r, h, p, cp, cm, ap, am, p * ap, p * am, dq];
        for (column, value) in columns.iter_mut().zip(values) {
            column.push(value);
        }
    }
    Ok(Witness { columns })
}
pub fn commit_witness(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    if w.columns.len() != COUNT || w.columns.iter().any(|v| v.len() != 256) {
        return Err("shape");
    }
    let mut roots = Vec::with_capacity(COUNT);
    let mut data = Vec::with_capacity(COUNT);
    for column in &w.columns {
        let values: Vec<_> = column.iter().map(|&x| signed(x)).collect();
        let (root, opening) = b.commit(&values, &mut b.context()).map_err(|_| "commit")?;
        roots.push(root);
        data.push(opening);
    }
    Ok((Roots { columns: roots }, Data { columns: data }))
}
fn forms() -> Vec<(Vec<(usize, i64)>, i64)> {
    vec![
        (vec![(N, 1), (DQ, -1), (R, -1)], 0),
        (vec![(Q, 1), (H, -2), (P, -1)], 0),
        (vec![(CP, 1), (D, -1), (R, -2)], 0),
        (vec![(CM, 1), (D, -1), (R, 2)], 0),
        (vec![(AP, 1), (CP, -1)], 1),
        (vec![(AM, 1), (CM, -1)], 1),
    ]
}
fn affine(roots: &Roots, form: &[(usize, i64)], constant: i64) -> linear::Statement {
    linear::Statement {
        roots: form
            .iter()
            .map(|(i, _)| roots.columns[*i].clone())
            .collect(),
        coefficients: form.iter().map(|(_, c)| signed(*c)).collect(),
        constant: signed(constant),
    }
}
fn product_roots(roots: &Roots, a: usize, b: usize, c: usize) -> product::Roots {
    product::Roots {
        left: roots.columns[a].clone(),
        right: roots.columns[b].clone(),
        output: roots.columns[c].clone(),
    }
}
fn product_data(data: &Data, a: usize, b: usize, c: usize) -> product::Data {
    product::Data {
        left: data.columns[a].clone(),
        right: data.columns[b].clone(),
        output: data.columns[c].clone(),
    }
}
const PRODUCTS: [(usize, usize, usize); 3] = [(D, Q, DQ), (P, AP, FP), (P, AM, FM)];
pub fn prove(b: &Backend, roots: &Roots, data: &Data, w: &Witness) -> Result<Proof, &'static str> {
    if roots.columns.len() != COUNT
        || data.columns.len() != COUNT
        || w.columns.len() != COUNT
        || w.columns.iter().any(|v| v.len() != 256)
    {
        return Err("shape");
    }
    for &(i, min, width) in &RANGE {
        let lo = i128::from(min);
        let hi = lo + (1i128 << width);
        if w.columns[i]
            .iter()
            .any(|&x| i128::from(x) < lo || i128::from(x) >= hi)
        {
            return Err("range");
        }
    }
    let mut ranges = Vec::new();
    for &(i, min, width) in &RANGE {
        ranges.push(range::prove(
            b,
            &roots.columns[i],
            data.columns[i].clone(),
            &w.columns[i],
            min,
            width,
        )?);
    }
    let mut linears = Vec::new();
    for (form, constant) in forms() {
        let statement = affine(roots, &form, constant);
        let opening_data: Vec<_> = form.iter().map(|(i, _)| data.columns[*i].clone()).collect();
        linears.push(linear::prove(b, &statement, &opening_data)?);
    }
    let mut products = Vec::new();
    for (a, c, out) in PRODUCTS {
        let av: Vec<_> = w.columns[a].iter().map(|&x| signed(x)).collect();
        let cv: Vec<_> = w.columns[c].iter().map(|&x| signed(x)).collect();
        products.push(product::prove(
            b,
            &product_roots(roots, a, c, out),
            &product_data(data, a, c, out),
            &av,
            &cv,
        )?);
    }
    Ok(Proof {
        ranges,
        linears,
        products,
    })
}
pub fn verify(b: &Backend, roots: &Roots, proof: &Proof) -> Result<(), &'static str> {
    if roots.columns.len() != COUNT
        || proof.ranges.len() != RANGE.len()
        || proof.linears.len() != forms().len()
        || proof.products.len() != PRODUCTS.len()
    {
        return Err("shape");
    }
    for ((i, min, width), p) in RANGE.into_iter().zip(&proof.ranges) {
        range::verify(b, &roots.columns[i], min, width, p)?;
    }
    for ((form, constant), p) in forms().into_iter().zip(&proof.linears) {
        linear::verify(b, &affine(roots, &form, constant), p)?;
    }
    for ((a, c, out), p) in PRODUCTS.into_iter().zip(&proof.products) {
        product::verify(b, &product_roots(roots, a, c, out), p)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn signed_ties_and_domain_are_deterministic() {
        let mut n = vec![0i64; 256];
        let mut d = vec![1i64; 256];
        for (i, (num, den)) in [
            (1, 2),
            (-1, 2),
            (3, 2),
            (-3, 2),
            (5, 2),
            (-5, 2),
            (1 << 19, 1 << 20),
        ]
        .into_iter()
        .enumerate()
        {
            n[i] = num;
            d[i] = den;
        }
        let w = compute(&n, &d).unwrap();
        assert_eq!(&w.columns[Q][..7], &[0, 0, 2, -2, 2, -2, 0]);
        d[0] = 0;
        assert!(compute(&n, &d).is_err());
        d[0] = (1 << 20) + 1;
        assert!(compute(&n, &d).is_err());
    }
    #[test]
    fn variable_denominator_rne_component_roundtrip() {
        let b = Backend::new(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let n: Vec<_> = (0..256).map(|i| (i as i64 - 128) * 3).collect();
        let d: Vec<_> = (0..256).map(|i| 1 + (i as i64 % 19)).collect();
        let started = std::time::Instant::now();
        let w = compute(&n, &d).unwrap();
        let compute_time = started.elapsed();
        assert_eq!(
            compute(&vec![0; 256], &vec![0; 256]).err(),
            Some("input range")
        );
        let started = std::time::Instant::now();
        let (roots, data) = commit_witness(&b, &w).unwrap();
        let commit_time = started.elapsed();
        let started = std::time::Instant::now();
        let mut proof = prove(&b, &roots, &data, &w).unwrap();
        let prove_time = started.elapsed();
        let started = std::time::Instant::now();
        verify(&b, &roots, &proof).unwrap();
        let verify_time = started.elapsed();
        eprintln!(
            "component compute={:?} column_commit={:?} prove={:?} verify={:?}",
            compute_time, commit_time, prove_time, verify_time
        );
        let last = proof.linears.pop().unwrap();
        assert!(verify(&b, &roots, &proof).is_err());
        proof.linears.push(last);
        let mut altered: Vec<_> = n.iter().map(|&x| signed(x)).collect();
        altered[0] += Scalar::new(1);
        let (wrong, _) = b.commit(&altered, &mut b.context()).unwrap();
        let mut other = Roots {
            columns: roots.columns.clone(),
        };
        other.columns[N] = wrong;
        assert!(verify(&b, &other, &proof).is_err());
        let bytes = bincode::serialize(&proof).unwrap();
        eprintln!("component proof_bytes={}", bytes.len());
        let decoded: Proof = bincode::deserialize(&bytes).unwrap();
        verify(&b, &roots, &decoded).unwrap();
    }
}

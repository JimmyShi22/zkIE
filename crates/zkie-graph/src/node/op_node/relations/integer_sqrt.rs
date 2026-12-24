//! Bounded per-lane floor square root, built from existing graph components.
//! Research component only: input/output roots must be bound by a caller.
use crate::{
    node::op_node::linear_relation as linear, node::op_node::product_relation as product,
    node::op_node::range8 as range,
};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
const T: usize = 0;
const S: usize = 1;
const S2: usize = 2;
const LOW: usize = 3;
const HIGH: usize = 4;
const COUNT: usize = 5;
fn lanes(b: &Backend) -> Result<usize, &'static str> {
    zkie_core::protocols::shape::Shape::new(b.num_variables()).map(|s| s.lanes())
}
pub const RADICAND_COLUMN: usize = T;
pub const ROOT_COLUMN: usize = S;
const RANGE: [(usize, i64, u8); 5] = [
    (T, 0, 40),
    (S, 0, 20),
    (S2, 0, 40),
    (LOW, 0, 21),
    (HIGH, 0, 21),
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

pub fn compute(values: &[i64]) -> Result<Witness, &'static str> {
    if zkie_core::protocols::shape::Shape::from_lanes(values.len()).is_err() {
        return Err("shape");
    }
    let mut columns = vec![Vec::with_capacity(values.len()); COUNT];
    for &t in values {
        if !(0..(1i64 << 40)).contains(&t) {
            return Err("input range");
        }
        let mut lo = 0i64;
        let mut hi = 1i64 << 20;
        while lo + 1 < hi {
            let middle = (lo + hi) / 2;
            if middle * middle <= t {
                lo = middle
            } else {
                hi = middle
            }
        }
        let square = lo * lo;
        let values = [t, lo, square, t - square, square + 2 * lo - t];
        for (column, value) in columns.iter_mut().zip(values) {
            column.push(value);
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
    for column in &w.columns {
        let values: Vec<_> = column.iter().map(|&x| signed(x)).collect();
        let (root, opening) = b.commit(&values, &mut b.context()).map_err(|_| "commit")?;
        roots.push(root);
        data.push(opening);
    }
    Ok((Roots { columns: roots }, Data { columns: data }))
}
fn forms() -> Vec<Vec<(usize, i64)>> {
    vec![
        vec![(LOW, 1), (T, -1), (S2, 1)],
        vec![(HIGH, 1), (S2, -1), (S, -2), (T, 1)],
    ]
}
fn affine(roots: &Roots, form: &[(usize, i64)]) -> linear::Statement {
    linear::Statement {
        roots: form
            .iter()
            .map(|(i, _)| roots.columns[*i].clone())
            .collect(),
        coefficients: form.iter().map(|(_, c)| signed(*c)).collect(),
        constant: Scalar::new(0),
    }
}
fn product_roots(roots: &Roots) -> product::Roots {
    product::Roots {
        left: roots.columns[S].clone(),
        right: roots.columns[S].clone(),
        output: roots.columns[S2].clone(),
    }
}
fn product_data(data: &Data) -> product::Data {
    product::Data {
        left: data.columns[S].clone(),
        right: data.columns[S].clone(),
        output: data.columns[S2].clone(),
    }
}
pub fn prove(b: &Backend, roots: &Roots, data: &Data, w: &Witness) -> Result<Proof, &'static str> {
    let count = lanes(b)?;
    if roots.columns.len() != COUNT
        || data.columns.len() != COUNT
        || w.columns.len() != COUNT
        || w.columns.iter().any(|v| v.len() != count)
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
    for form in forms() {
        let statement = affine(roots, &form);
        let opening_data: Vec<_> = form.iter().map(|(i, _)| data.columns[*i].clone()).collect();
        linears.push(linear::prove(b, &statement, &opening_data)?);
    }
    let values: Vec<_> = w.columns[S].iter().map(|&x| signed(x)).collect();
    let proof = product::prove(
        b,
        &product_roots(roots),
        &product_data(data),
        &values,
        &values,
    )?;
    Ok(Proof {
        ranges,
        linears,
        product: proof,
    })
}
pub fn verify(b: &Backend, roots: &Roots, proof: &Proof) -> Result<(), &'static str> {
    if roots.columns.len() != COUNT
        || proof.ranges.len() != RANGE.len()
        || proof.linears.len() != forms().len()
    {
        return Err("shape");
    }
    for ((i, min, width), p) in RANGE.into_iter().zip(&proof.ranges) {
        range::verify(b, &roots.columns[i], min, width, p)?;
    }
    for (form, p) in forms().into_iter().zip(&proof.linears) {
        linear::verify(b, &affine(roots, &form), p)?;
    }
    product::verify(b, &product_roots(roots), &proof.product)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn root_boundaries() {
        let mut v = vec![0i64; 256];
        v[..8].copy_from_slice(&[0, 1, 2, 3, 4, 8, 9, (1i64 << 40) - 1]);
        let w = compute(&v).unwrap();
        assert_eq!(&w.columns[S][..8], &[0, 1, 1, 1, 2, 2, 3, (1 << 20) - 1]);
        v[0] = -1;
        assert!(compute(&v).is_err());
        v[0] = 1i64 << 40;
        assert!(compute(&v).is_err());
    }
    #[test]
    fn floor_root_component_roundtrip() {
        let b = Backend::new(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let values: Vec<_> = (0..256)
            .map(|i| {
                let a = i as i64 * 11;
                a * a + i as i64
            })
            .collect();
        let start = std::time::Instant::now();
        let w = compute(&values).unwrap();
        let compute_time = start.elapsed();
        let start = std::time::Instant::now();
        let (roots, data) = commit_witness(&b, &w).unwrap();
        let commit_time = start.elapsed();
        let start = std::time::Instant::now();
        let mut proof = prove(&b, &roots, &data, &w).unwrap();
        let prove_time = start.elapsed();
        let start = std::time::Instant::now();
        verify(&b, &roots, &proof).unwrap();
        let verify_time = start.elapsed();
        eprintln!(
            "component compute={:?} column_commit={:?} prove={:?} verify={:?}",
            compute_time, commit_time, prove_time, verify_time
        );
        let last = proof.linears.pop().unwrap();
        assert!(verify(&b, &roots, &proof).is_err());
        proof.linears.push(last);
        let bytes = bincode::serialize(&proof).unwrap();
        eprintln!("component proof_bytes={}", bytes.len());
        let decoded: Proof = bincode::deserialize(&bytes).unwrap();
        verify(&b, &roots, &decoded).unwrap();
    }
}

//! Composite committed RNE power-of-two division. Research-only 256 rows.
//! No graph integration, no production security audit, no general division.
use crate::{
    node::data_node::affine_adapter as linear, node::data_node::product_adapter as product,
    node::data_node::range_adapter as range,
};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
const Z: usize = 0;
const K: usize = 1;
const R: usize = 2;
const H: usize = 3;
const P: usize = 4;
const AP: usize = 5;
const AM: usize = 6;
const FP: usize = 7;
const FM: usize = 8;
const COUNT: usize = 9;
fn parameters(shift: u8) -> Result<(i64, i64, Vec<(usize, i64, u8)>), &'static str> {
    if shift == 0 || shift > 23 {
        return Err("shift");
    }
    let scale = 1i64 << shift;
    let half = scale / 2;
    let ranges = vec![
        (Z, -(1i64 << 55), 56),
        (K, -(1i64 << 31), 32),
        (H, -(1i64 << 30), 31),
        (R, -half, shift + 1),
        (R, -(3 * half - 1), shift + 1),
        (P, 0, 1),
        (FP, 0, shift),
        (FM, 0, shift),
    ];
    Ok((scale, half, ranges))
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
    linear: Vec<linear::Proof>,
    product: Vec<product::Proof>,
}
fn signed(v: i64) -> Scalar {
    if v >= 0 {
        Scalar::new(v as u64)
    } else {
        Scalar::new(0) - Scalar::new(v.unsigned_abs())
    }
}
fn rne(z: i64, scale: i64, half: i64) -> (i64, i64) {
    let q = z.div_euclid(scale);
    let rem = z.rem_euclid(scale);
    let k = if rem > half || (rem == half && q.rem_euclid(2) != 0) {
        q + 1
    } else {
        q
    };
    (k, z - scale * k)
}
/// Generates all non-challenge witness columns from Z; no external hint.
pub fn compute(z: &[i64], shift: u8) -> Result<Witness, &'static str> {
    let (scale, half, _) = parameters(shift)?;
    if z.len() != 256 {
        return Err("shape");
    }
    let mut cols = vec![Vec::with_capacity(256); COUNT];
    for &v in z {
        if !(-(1i64 << 55)..(1i64 << 55)).contains(&v) {
            return Err("input range");
        }
        let (k, r) = rne(v, scale, half);
        if !(-(1i64 << 31)..(1i64 << 31)).contains(&k) {
            return Err("index range");
        }
        let h = k.div_euclid(2);
        let p = k.rem_euclid(2);
        let limit = half - 1;
        let vals = [
            v,
            k,
            r,
            h,
            p,
            limit + r,
            limit - r,
            p * (limit + r),
            p * (limit - r),
        ];
        for (out, x) in cols.iter_mut().zip(vals) {
            out.push(x);
        }
    }
    Ok(Witness { columns: cols })
}
pub fn commit_witness(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    if w.columns.len() != COUNT || w.columns.iter().any(|x| x.len() != 256) {
        return Err("shape");
    }
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for column in &w.columns {
        let scalars: Vec<_> = column.iter().map(|x| signed(*x)).collect();
        let (r, d) = b.commit(&scalars, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        data.push(d);
    }
    Ok((Roots { columns: roots }, Data { columns: data }))
}
fn affine(roots: &Roots, which: &[(usize, i64)], constant: i64) -> linear::Statement {
    linear::Statement {
        roots: which
            .iter()
            .map(|(i, _)| roots.columns[*i].clone())
            .collect(),
        coefficients: which.iter().map(|(_, c)| signed(*c)).collect(),
        constant: signed(constant),
    }
}
fn forms(scale: i64, half: i64) -> Vec<(Vec<(usize, i64)>, i64)> {
    vec![
        (vec![(Z, 1), (K, -scale), (R, -1)], 0),
        (vec![(K, 1), (H, -2), (P, -1)], 0),
        (vec![(AP, 1), (R, -1)], -(half - 1)),
        (vec![(AM, 1), (R, 1)], -(half - 1)),
    ]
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
pub fn prove(
    b: &Backend,
    roots: &Roots,
    data: &Data,
    w: &Witness,
    shift: u8,
) -> Result<Proof, &'static str> {
    let (scale, half, rangespec) = parameters(shift)?;
    if roots.columns.len() != COUNT
        || data.columns.len() != COUNT
        || w.columns.len() != COUNT
        || w.columns.iter().any(|v| v.len() != 256)
    {
        return Err("shape");
    }
    // Fail early for malformed local witness; the verifier still checks all ranges.
    for &(i, min, width) in &rangespec {
        let low = i128::from(min);
        let high = low + (1i128 << width);
        if w.columns[i]
            .iter()
            .any(|&v| i128::from(v) < low || i128::from(v) >= high)
        {
            return Err("range");
        }
    }
    let mut ranges = Vec::new();
    for &(i, min, width) in &rangespec {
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
    for (form, constant) in forms(scale, half) {
        let s = affine(roots, &form, constant);
        let d: Vec<_> = form.iter().map(|(i, _)| data.columns[*i].clone()).collect();
        linears.push(linear::prove(b, &s, &d)?);
    }
    let mut products = Vec::new();
    for (a, c, out) in [(P, AP, FP), (P, AM, FM)] {
        let av: Vec<_> = w.columns[a].iter().map(|x| signed(*x)).collect();
        let cv: Vec<_> = w.columns[c].iter().map(|x| signed(*x)).collect();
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
        linear: linears,
        product: products,
    })
}
pub fn verify(b: &Backend, roots: &Roots, shift: u8, p: &Proof) -> Result<(), &'static str> {
    let (scale, half, rangespec) = parameters(shift)?;
    if roots.columns.len() != COUNT
        || p.ranges.len() != rangespec.len()
        || p.linear.len() != 4
        || p.product.len() != 2
    {
        return Err("shape");
    }
    for ((i, min, width), proof) in rangespec.into_iter().zip(&p.ranges) {
        range::verify(b, &roots.columns[i], min, width, proof)?;
    }
    for ((form, constant), proof) in forms(scale, half).into_iter().zip(&p.linear) {
        linear::verify(b, &affine(roots, &form, constant), proof)?;
    }
    for ((a, c, out), proof) in [(P, AP, FP), (P, AM, FM)].into_iter().zip(&p.product) {
        product::verify(b, &product_roots(roots, a, c, out), proof)?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn signed_half_even_rounding_with_linked_commitments() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let z: Vec<_> = (0..256).map(|i| (i as i64 - 128) * 256).collect();
        let w = compute(&z, 9).unwrap();
        for i in 0..256 {
            if w.columns[R][i].abs() == 256 {
                assert_eq!(w.columns[P][i], 0);
            }
        }
        let (roots, data) = commit_witness(&backend, &w).unwrap();
        let mut proof = prove(&backend, &roots, &data, &w, 9).unwrap();
        assert!(verify(&backend, &roots, 9, &proof).is_ok());
        let mut changed: Vec<_> = w.columns[Z].iter().map(|x| signed(*x)).collect();
        changed[0] += Scalar::new(1);
        let (bad, _) = backend.commit(&changed, &mut backend.context()).unwrap();
        let mut wrong = Roots {
            columns: roots.columns.clone(),
        };
        wrong.columns[Z] = bad;
        assert!(verify(&backend, &wrong, 9, &proof).is_err());
        let last = proof.ranges.pop().unwrap();
        assert!(verify(&backend, &roots, 9, &proof).is_err());
        proof.ranges.push(last);
        // Z=+256 with odd K=1 is a forbidden tie, despite a valid decomposition.
        let mut bad = compute(&z, 9).unwrap();
        let i = 129;
        assert_eq!(bad.columns[Z][i], 256);
        for (column, value) in [
            (K, 1),
            (R, -256),
            (H, 0),
            (P, 1),
            (AP, -1),
            (AM, 511),
            (FP, -1),
            (FM, 511),
        ] {
            bad.columns[column][i] = value;
        }
        let (bad_roots, bad_data) = commit_witness(&backend, &bad).unwrap();
        assert!(prove(&backend, &bad_roots, &bad_data, &bad, 9).is_err());
    }
}

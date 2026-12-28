pub use zkie_core::protocols::division::floor_division::*;
// Signed Euclidean floor division with a positive, bounded denominator.
// Caller must bind input/output roots into an encompassing graph.
use crate::{
    node::data_node::affine_adapter as linear, node::data_node::product_adapter as product,
    node::data_node::range_adapter as range,
};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
fn lanes(b: &Backend) -> Result<usize, &'static str> {
    zkie_core::protocols::shape::Shape::new(b.num_variables()).map(|s| s.lanes())
}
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

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: Vec<range::Proof>,
    linears: Vec<linear::Proof>,
    product: product::Proof,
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
    prove_with_bits(b, r, d, w, 20)
}
pub fn prove_with_bits(
    b: &Backend,
    r: &Roots,
    d: &Data,
    w: &Witness,
    denominator_bits: u8,
) -> Result<Proof, &'static str> {
    let ranges_config = ranges(denominator_bits)?;
    let count = lanes(b)?;
    if r.columns.len() != COUNT
        || d.columns.len() != COUNT
        || w.columns.len() != COUNT
        || w.columns.iter().any(|v| v.len() != count)
    {
        return Err("shape");
    }
    let mut ranges = Vec::new();
    for &(i, min, width) in &ranges_config {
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
    verify_with_bits(b, r, p, 20)
}
pub fn verify_with_bits(
    b: &Backend,
    r: &Roots,
    p: &Proof,
    denominator_bits: u8,
) -> Result<(), &'static str> {
    let ranges_config = ranges(denominator_bits)?;
    let fs = forms();
    if r.columns.len() != COUNT || p.ranges.len() != COUNT || p.linears.len() != fs.len() {
        return Err("shape");
    }
    for ((i, min, width), v) in ranges_config.into_iter().zip(&p.ranges) {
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
        let b = crate::test_support::backend(Parameters {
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
        let b = crate::test_support::backend(Parameters {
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
    #[test]
    fn configured_24_bit_denominator_roundtrip_and_version_binding() {
        use zkie_core::pcs::whir::Parameters;
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let mut n = vec![464943848i64; 256];
        let mut d = vec![1i64 << 24; 256];
        n[0] = -1;
        d[0] = (1 << 24) - 1;
        let w = compute_with_bits(&n, &d, 24).unwrap();
        assert_eq!(w.columns[Q][0], -1);
        assert_eq!(w.columns[R][0], (1 << 24) - 2);
        let (roots, data) = commit_witness(&b, &w).unwrap();
        let proof = prove_with_bits(&b, &roots, &data, &w, 24).unwrap();
        verify_with_bits(&b, &roots, &proof, 24).unwrap();
        assert!(verify_with_bits(&b, &roots, &proof, 20).is_err());
        d[0] = (1 << 24) + 1;
        assert!(compute_with_bits(&n, &d, 24).is_err());
        d[0] = 0;
        assert!(compute_with_bits(&n, &d, 24).is_err());
    }
}

pub fn commit_witness_named(
    b: &Backend,
    w: &Witness,
    source: &[u8],
) -> Result<(Roots, Data), &'static str> {
    let columns: Vec<_> = w
        .columns
        .iter()
        .map(|v| v.iter().copied().map(signed).collect())
        .collect();
    let (roots, data): (Vec<_>, Vec<_>) = b
        .commit_ready_named(source, &columns)
        .map_err(|_| "named witness commit")?
        .into_iter()
        .unzip();
    Ok((Roots { columns: roots }, Data { columns: data }))
}

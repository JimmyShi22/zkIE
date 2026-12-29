pub use zkie_core::protocols::division::integer_sqrt::*;
// Bounded per-lane floor square root, built from existing graph components.
// Research component only: input/output roots must be bound by a caller.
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
    prove_with_bits(b, roots, data, w, 40)
}
pub fn prove_with_bits(
    b: &Backend,
    roots: &Roots,
    data: &Data,
    w: &Witness,
    input_bits: u8,
) -> Result<Proof, &'static str> {
    // S is proven in [0,2^(input_bits/2)); the existing square relation
    // then places S2 in [0,2^input_bits) as an integer because input_bits<=60.
    // Both values are below the centered field bound; no modular lift is used.
    let ranges_config = ranges(input_bits)?;
    let count = lanes(b)?;
    if roots.columns.len() != COUNT
        || data.columns.len() != COUNT
        || w.columns.len() != COUNT
        || w.columns.iter().any(|v| v.len() != count)
    {
        return Err("shape");
    }
    for &(i, min, width) in &ranges_config {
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
    for &(i, min, width) in ranges_config.iter().filter(|(i, _, _)| *i != S2) {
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
    let proof = product::prove_square(b, &product_roots(roots), &product_data(data), &values)?;
    Ok(Proof {
        ranges,
        linears,
        product: proof,
    })
}
pub fn verify(b: &Backend, roots: &Roots, proof: &Proof) -> Result<(), &'static str> {
    verify_with_bits(b, roots, proof, 40)
}
pub fn verify_with_bits(
    b: &Backend,
    roots: &Roots,
    proof: &Proof,
    input_bits: u8,
) -> Result<(), &'static str> {
    // S is proven in [0,2^(input_bits/2)); the existing square relation
    // then places S2 in [0,2^input_bits) as an integer because input_bits<=60.
    // Both values are below the centered field bound; no modular lift is used.
    let ranges_config = ranges(input_bits)?;
    if roots.columns.len() != COUNT
        || proof.ranges.len() != ranges_config.len() - 1
        || proof.linears.len() != forms().len()
    {
        return Err("shape");
    }
    for ((i, min, width), p) in ranges_config
        .into_iter()
        .filter(|(i, _, _)| *i != S2)
        .zip(&proof.ranges)
    {
        range::verify(b, &roots.columns[i], min, width, p)?;
    }
    for (form, p) in forms().into_iter().zip(&proof.linears) {
        linear::verify(b, &affine(roots, &form), p)?;
    }
    product::verify_square(b, &product_roots(roots), &proof.product)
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
        let b = crate::test_support::backend(Parameters {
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
    #[test]
    fn configured_48_bit_radicand_roundtrip_and_version_binding() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let mut input = vec![0i64; 256];
        input[..7].copy_from_slice(&[
            0,
            1,
            2,
            (1 << 40) - 1,
            1 << 40,
            (1 << 48) - 2,
            (1 << 48) - 1,
        ]);
        let w = compute_with_bits(&input, 48).unwrap();
        assert_eq!(w.columns[S][6], (1 << 24) - 1);
        let (roots, data) = commit_witness(&b, &w).unwrap();
        let proof = prove_with_bits(&b, &roots, &data, &w, 48).unwrap();
        verify_with_bits(&b, &roots, &proof, 48).unwrap();
        assert!(verify_with_bits(&b, &roots, &proof, 40).is_err());
        input[0] = 1 << 48;
        assert!(compute_with_bits(&input, 48).is_err());
        assert!(compute_with_bits(&input, 47).is_err());
    }
    #[test]
    fn derived_square_range_keeps_product_binding_at_max_width() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 5,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let mut input = vec![0i64; 32];
        input[0] = (1i64 << 60) - 1;
        input[1] = 9;
        let mut w = compute_with_bits(&input, 60).unwrap();
        let (r, d) = commit_witness(&b, &w).unwrap();
        let p = prove_with_bits(&b, &r, &d, &w, 60).unwrap();
        verify_with_bits(&b, &r, &p, 60).unwrap();
        assert_eq!(p.ranges.len(), 4);
        // Preserve the two linear equalities while changing the square column.
        // The retained product relation must still reject the wrong witness.
        w.columns[S2][1] -= 1;
        w.columns[LOW][1] += 1;
        w.columns[HIGH][1] -= 1;
        let (r, d) = commit_witness(&b, &w).unwrap();
        if let Ok(p) = prove_with_bits(&b, &r, &d, &w, 60) {
            assert!(verify_with_bits(&b, &r, &p, 60).is_err());
        }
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

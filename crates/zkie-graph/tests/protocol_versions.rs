use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::{
    node::data_node::affine_adapter as linear, node::data_node::linear512,
    node::data_node::product512, node::data_node::product_adapter as product,
};

#[test]
fn legacy_256_proofs_are_not_accepted_as_512_versions() {
    let params = Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    };
    let b8 = support::backend(params).unwrap();
    let b9 = support::backend(Parameters {
        num_variables: 9,
        ..params
    })
    .unwrap();
    let left: Vec<_> = (0..256).map(Scalar::new).collect();
    let right: Vec<_> = (0..256).map(|v| Scalar::new(v % 7)).collect();
    let output: Vec<_> = left.iter().zip(&right).map(|(a, b)| *a * *b).collect();
    let doubled: Vec<_> = left.iter().map(|a| *a * Scalar::new(2)).collect();
    let (lr, ld) = b8.commit(&left, &mut b8.context()).unwrap();
    let (rr, rd) = b8.commit(&right, &mut b8.context()).unwrap();
    let (zr, zd) = b8.commit(&output, &mut b8.context()).unwrap();
    let (dr, dd) = b8.commit(&doubled, &mut b8.context()).unwrap();
    let statement = linear::Statement {
        roots: vec![lr.clone(), dr],
        coefficients: vec![Scalar::new(2), Scalar::new(0) - Scalar::new(1)],
        constant: Scalar::new(0),
    };
    let affine = linear::prove(&b8, &statement, &[ld.clone(), dd]).unwrap();
    assert!(linear::verify(&b8, &statement, &affine).is_ok());
    assert!(linear512::verify(&b9, &statement, &affine).is_err());
    let roots = product::Roots {
        left: lr,
        right: rr,
        output: zr,
    };
    let data = product::Data {
        left: ld,
        right: rd,
        output: zd,
    };
    let proof = product::prove(&b8, &roots, &data, &left, &right).unwrap();
    assert!(product::verify(&b8, &roots, &proof).is_ok());
    assert!(product512::verify(&b9, &roots, &proof).is_err());
}

mod support;

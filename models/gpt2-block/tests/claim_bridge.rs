mod support;
use zkie_core::pcs::whir::{Parameters, Scalar};
use zkie_graph::node::data_node::claim_bridge;

#[test]
fn bridge_binds_request_slot_and_root() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let table: Vec<_> = (0..256).map(Scalar::new).collect();
    let (root, data) = b.commit(&table, &mut b.context()).unwrap();
    let (claim, proof) = claim_bridge::prove(&b, &root, data, b"request", 3).unwrap();
    assert_eq!(
        claim.value,
        zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| table[i]).unwrap()
    );
    assert_eq!(
        claim,
        claim_bridge::verify(&b, &root, b"request", 3, &proof).unwrap()
    );
    assert!(claim_bridge::verify(&b, &root, b"different", 3, &proof).is_err());
    assert!(claim_bridge::verify(&b, &root, b"request", 4, &proof).is_err());
    let mut altered = table;
    altered[0] += Scalar::new(1);
    let (other, _) = b.commit(&altered, &mut b.context()).unwrap();
    assert!(claim_bridge::verify(&b, &other, b"request", 3, &proof).is_err());
    assert!(claim_bridge::verify(&b, &root, b"", 3, &proof).is_err());
}

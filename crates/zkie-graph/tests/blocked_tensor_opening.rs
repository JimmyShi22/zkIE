use zkie_core::pcs::whir::{Parameters, Scalar};
use zkie_graph::node::data_node::tensor_view::{
    blocked_axis_slice, prove_blocked_openings, verify_blocked_openings, BlockedLayout,
};
use zkie_graph::Claim;
mod support;
#[test]
fn every_blocked_claim_is_opened_and_bound() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let values: Vec<_> = (0..32).map(|i| Scalar::new((i * 7 + 3) as u64)).collect();
    let (root, data) = b.commit(&values, &mut b.context()).unwrap();
    let l = BlockedLayout {
        feature: 2,
        rows: 4,
        batches: 4,
        block_batches: 2,
    };
    let mut claims = Vec::new();
    for block in 0..2 {
        let mut group = Vec::new();
        for extra in 0..2 {
            let point: Vec<_> = (0..4)
                .map(|i| Scalar::new((i + 2 + extra) as u64))
                .collect();
            let blank = Claim {
                point,
                value: Scalar::new(0),
            };
            let mapped = blocked_axis_slice(&blank, 2, 4, 4, 2, block).unwrap();
            let value =
                zkie_core::protocols::tensor::public::evaluate(&mapped.point, |i| values[i])
                    .unwrap();
            group.push(Claim { value, ..blank });
        }
        claims.push(group);
    }
    let proof = prove_blocked_openings(&b, &root, &data, l, &claims, b"request").unwrap();
    verify_blocked_openings(&b, &root, l, &claims, b"request", &proof).unwrap();
    assert!(verify_blocked_openings(&b, &root, l, &claims, b"wrong", &proof).is_err());
    let mut bad = claims.clone();
    bad[1][0].value += Scalar::new(1);
    assert!(verify_blocked_openings(&b, &root, l, &bad, b"request", &proof).is_err());
    bad.pop();
    assert!(verify_blocked_openings(&b, &root, l, &bad, b"request", &proof).is_err());
}

use zkie_core::pcs::whir::{Parameters, Scalar};
use zkie_core::protocols::range;
use zkie_graph::node::op_node::attention_value::{AttentionValue, Config};
use zkie_graph::node::op_node::linear::Range;
mod support;

fn evaluate(values: &[i64], point: &[Scalar]) -> Scalar {
    let mut a: Vec<_> = values.iter().copied().map(range::signed).collect();
    for &r in point {
        a = a
            .chunks_exact(2)
            .map(|x| x[0] + r * (x[1] - x[0]))
            .collect();
    }
    assert_eq!(a.len(), 1);
    a[0]
}
#[test]
fn rectangular_proof_emits_claims_for_original_operands() {
    let cfg = Config {
        heads: 2,
        tokens: 16,
        head_dimension: 8,
        probability_fraction_bits: 20,
        value_fraction_bits: 24,
        probability_range: Range {
            min: 0,
            max: 1 << 20,
        },
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        value_range: Range {
            min: -(1 << 27),
            max: (1 << 27) - 1,
        },
    };
    let op = AttentionValue::new(cfg).unwrap();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let mut p = vec![0; 2 * 16 * 16];
    for head in 0..2 {
        for row in 0..16 {
            p[(head * 16 + row) * 16] = 1 << 20;
        }
    }
    let v: Vec<i64> = (0..2 * 16 * 8).map(|x| x as i64 - 128).collect();
    let o = op.compute(&p, &v, 16).unwrap();
    let (proof, claims) = op
        .prove_tensor(&backend, &backend, &p, &v, &o, 16, b"request")
        .unwrap();
    let verified = op
        .verify_tensor(&backend, &backend, &o, b"request", &proof)
        .unwrap();
    for (a, b) in [
        (&claims.probability, &verified.probability),
        (&claims.value, &verified.value),
        (&claims.value_range, &verified.value_range),
    ] {
        assert_eq!(a, b);
    }
    assert_eq!(
        evaluate(&p, &claims.probability.point),
        claims.probability.value
    );
    assert_eq!(evaluate(&v, &claims.value.point), claims.value.value);
    assert_eq!(
        evaluate(&v, &claims.value_range.point),
        claims.value_range.value
    );
    let point: Vec<_> = (2..10).map(Scalar::new).collect();
    let context_claim = zkie_graph::node::op_node::batched_matmul::proof::TensorClaim {
        value: evaluate(&o, &point),
        point,
    };
    let (virtual_proof, virtual_claims) = op
        .prove_tensor_virtual_output(
            &backend,
            &backend,
            &p,
            &v,
            &o,
            16,
            b"request",
            &context_claim,
        )
        .unwrap();
    let virtual_verified = op
        .verify_tensor_virtual_output(
            &backend,
            &backend,
            b"request",
            &virtual_proof,
            &context_claim,
        )
        .unwrap();
    assert_eq!(virtual_claims.probability, virtual_verified.probability);
    assert_eq!(virtual_claims.value, virtual_verified.value);
    let mut altered = context_claim.clone();
    altered.value += Scalar::new(1);
    assert!(op
        .verify_tensor_virtual_output(&backend, &backend, b"request", &virtual_proof, &altered)
        .is_err());
    assert!(op
        .verify_tensor_virtual_output(&backend, &backend, b"other", &virtual_proof, &context_claim)
        .is_err());
    let mut wrong = o.clone();
    wrong[0] += 1;
    assert!(op
        .verify_tensor(&backend, &backend, &wrong, b"request", &proof)
        .is_err());
    assert!(op
        .verify_tensor(&backend, &backend, &o, b"other", &proof)
        .is_err());
}

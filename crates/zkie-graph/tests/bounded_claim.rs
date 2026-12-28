//! Inclusive range adapter uses the existing Core range and merge protocols.
use zkie_core::{
    pcs::whir::{Parameters, Scalar},
    protocols::{multipoint::Evaluation, range},
};
use zkie_graph::node::data_node::bounded_claim;
mod support;
fn eval(values: &[i64], point: &[Scalar]) -> Scalar {
    let mut table: Vec<_> = values.iter().copied().map(range::signed).collect();
    for &r in point {
        table = table
            .chunks_exact(2)
            .map(|v| v[0] * (Scalar::new(1) - r) + v[1] * r)
            .collect();
    }
    table[0]
}
#[test]
fn inclusive_endpoints_and_bound_claim() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    for limit in [8i64, 1i64 << 60] {
        let values: Vec<_> = (0..256)
            .map(|i| match i % 4 {
                0 => -limit,
                1 => limit,
                2 => 0,
                _ => 1,
            })
            .collect();
        let point = vec![Scalar::new(3); 8];
        let c = Evaluation {
            value: eval(&values, &point),
            point,
        };
        let (p, pending) =
            bounded_claim::prove(&b, &values, -limit, limit, b"request", &c).unwrap();
        let checked = bounded_claim::verify(&b, -limit, limit, b"request", &c, &p).unwrap();
        assert_eq!(pending, checked);
        assert_eq!(checked.value, eval(&values, &checked.point));
        assert!(bounded_claim::verify(&b, -limit, limit, b"other", &c, &p).is_err());
        let mut wrong = c.clone();
        wrong.value += Scalar::new(1);
        assert!(bounded_claim::verify(&b, -limit, limit, b"request", &wrong, &p).is_err());
        let mut outside = values.clone();
        outside[0] = -limit - 1;
        assert!(bounded_claim::prove(&b, &outside, -limit, limit, b"request", &c).is_err());
        outside[0] = limit + 1;
        assert!(bounded_claim::prove(&b, &outside, -limit, limit, b"request", &c).is_err());
    }
}

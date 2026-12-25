use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::causal_softmax::maximum::{prove_maximum, verify_maximum};
fn b(n: usize) -> Backend {
    Backend::new(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap()
}
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
#[test]
fn max_reduces_only_unmasked_values() {
    let r = b(5);
    let t = b(8);
    let scores: Vec<i64> = (0..256)
        .map(|i| ((i * 13 % 101) as i64 - 50) * (1i64 << 50))
        .collect();
    let mask: Vec<i64> = (0..256)
        .map(|i| i64::from(i / 8 != 31 && i % 8 <= i / 8 % 8))
        .collect();
    let values: Vec<_> = scores.iter().copied().map(signed).collect();
    let (sr, sd) = t.commit(&values, &mut t.context()).unwrap();
    let (max, mask_root, proof, _) =
        prove_maximum(&r, &t, &scores, &sr, &sd, &mask, b"max-test").unwrap();
    let m: Vec<_> = mask.iter().copied().map(signed).collect();
    let (expected, _) = t.commit(&m, &mut t.context()).unwrap();
    assert!(mask_root == expected);
    verify_maximum(&r, &t, &sr, &expected, b"max-test", &proof).unwrap();
    for i in 0..32 {
        let expected = scores[i * 8..i * 8 + 8]
            .iter()
            .zip(&mask[i * 8..i * 8 + 8])
            .filter_map(|(&v, &m)| if m == 1 { Some(v) } else { None })
            .max()
            .unwrap_or(-(1i64 << 60));
        assert_eq!(max[i], expected);
    }
    assert!(verify_maximum(&r, &t, &sr, &expected, b"wrong", &proof).is_err());
    let mut altered = m;
    altered[1] = Scalar::new(1);
    let (wrong, _) = t.commit(&altered, &mut t.context()).unwrap();
    assert!(verify_maximum(&r, &t, &sr, &wrong, b"max-test", &proof).is_err());
}

use zkie_core::pcs::whir::{Backend, GoldilocksSumcheckField as F, Parameters, Scalar};
use zkie_core::protocols::sumcheck::mul_reduction;

#[test]
fn serial_mul_reduction_matches_independent_evaluation() {
    let n = 16;
    let a: Vec<_> = (0..1 << n)
        .map(|i| Scalar::new((i * 7 + 1) as u64))
        .collect();
    let b: Vec<_> = (0..1 << n)
        .map(|i| Scalar::new((i * 11 + 2) as u64))
        .collect();
    let point: Vec<_> = (0..n).map(|i| Scalar::new((i * 13 + 3) as u64)).collect();
    let expected = a
        .iter()
        .zip(&b)
        .enumerate()
        .fold(Scalar::new(0), |acc, (index, (x, y))| {
            let weight = point
                .iter()
                .enumerate()
                .fold(Scalar::new(1), |w, (bit, r)| {
                    w * if index & (1 << bit) != 0 {
                        *r
                    } else {
                        Scalar::new(1) - *r
                    }
                });
            acc + weight * *x * *y
        });
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let (claim, proof, terminal) =
        mul_reduction::prove::<F, _>(&a, &b, &point, &mut backend.context()).unwrap();
    assert_eq!(claim, expected);
    let verified =
        mul_reduction::verify::<F, _>(&point, &claim, &proof, &mut backend.context()).unwrap();
    assert_eq!(verified, terminal.claim);
}

mod support;

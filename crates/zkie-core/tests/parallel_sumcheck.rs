use rayon::ThreadPoolBuilder;
use zkie_core::pcs::whir::{Backend, GoldilocksSumcheckField as F, Parameters, Scalar};
use zkie_core::protocols::sumcheck::mul_reduction;

#[test]
fn mul_reduction_matches_with_one_and_twelve_threads() {
    let n = 16;
    let a: Vec<_> = (0..1 << n)
        .map(|i| Scalar::new((i * 7 + 1) as u64))
        .collect();
    let b: Vec<_> = (0..1 << n)
        .map(|i| Scalar::new((i * 11 + 2) as u64))
        .collect();
    let point: Vec<_> = (0..n).map(|i| Scalar::new((i * 13 + 3) as u64)).collect();
    let run = |threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let backend = Backend::new(Parameters {
                    version: 1,
                    num_variables: n,
                    security_bits: 32,
                    pow_bits: 10,
                })
                .unwrap();
                mul_reduction::prove::<F, _>(&a, &b, &point, &mut backend.context()).unwrap()
            })
    };
    assert_eq!(run(1), run(12));
}

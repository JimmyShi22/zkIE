use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::{
    division::constant_divisor::{self as floor, Config},
    opening::{OpeningBoundary, OpeningRole},
};
use zkie_core::{OpeningProver, OpeningVerifier};
struct Direct;
impl OpeningBoundary for Direct {
    fn open(
        &self,
        b: &Backend,
        _: OpeningRole,
        _: &Commitment,
        d: ProverData,
        p: &Vec<Scalar>,
        c: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        b.prove_opening(d, p, c).map_err(|_| "open")
    }
    fn verify(
        &self,
        b: &Backend,
        _: OpeningRole,
        r: &Commitment,
        p: &Vec<Scalar>,
        v: &Scalar,
        o: &Opening,
        c: &mut Context,
    ) -> Result<(), &'static str> {
        b.verify_opening(r, p, v, o, c).map_err(|_| "verify")
    }
}
#[test]
fn euclidean_floor_bounded_and_authenticated() {
    let cfg = Config {
        divisor: 768,
        numerator_min: -4096,
        numerator_bits: 13,
        quotient_min: -16,
        quotient_bits: 5,
    };
    for n in [8, 10] {
        let b = support::backend(Parameters {
            version: 1,
            num_variables: n,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let samples = [
            -1537, -1536, -769, -768, -767, -1, 0, 1, 767, 768, 769, 1536,
        ];
        let values: Vec<i64> = (0..(1 << n)).map(|i| samples[i % samples.len()]).collect();
        let w = floor::compute(&values, cfg).unwrap();
        for i in 0..values.len() {
            assert_eq!(values[i], w.quotient[i] * 768 + w.remainder[i]);
            assert!((0..768).contains(&w.remainder[i]));
        }
        let (r, d) = floor::commit(&b, &w).unwrap();
        let p = floor::prove(&Direct, &b, cfg, &r, &d, &w).unwrap();
        floor::verify(&Direct, &b, cfg, &r, &p).unwrap();
        assert!(floor::verify(
            &Direct,
            &b,
            Config {
                divisor: 769,
                ..cfg
            },
            &r,
            &p
        )
        .is_err());
        let mut bad = floor::compute(&values, cfg).unwrap();
        bad.remainder[0] += 1;
        let (r, d) = floor::commit(&b, &bad).unwrap();
        assert!(floor::prove(&Direct, &b, cfg, &r, &d, &bad).is_err());
        let mut bad = floor::compute(&values, cfg).unwrap();
        bad.remainder[0] = 768;
        bad.slack[0] = -1;
        let (r, d) = floor::commit(&b, &bad).unwrap();
        assert!(floor::prove(&Direct, &b, cfg, &r, &d, &bad).is_err());
    }
    let implied = Config {
        divisor: 768,
        numerator_min: -(1i64 << 20),
        numerator_bits: 21,
        quotient_min: -16,
        quotient_bits: 5,
    };
    assert_eq!(implied.numerator_range_implied(), Ok(true));
    assert_eq!(cfg.numerator_range_implied(), Ok(false));
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let values = vec![-769; 256];
    let w = floor::compute(&values, implied).unwrap();
    let (r, d) = floor::commit(&b, &w).unwrap();
    let proof = floor::prove(&Direct, &b, implied, &r, &d, &w).unwrap();
    floor::verify(&Direct, &b, implied, &r, &proof).unwrap();
    assert!(Config {
        divisor: 768,
        numerator_min: -(1i64 << 61),
        numerator_bits: 62,
        quotient_min: -(1i64 << 55),
        quotient_bits: 56
    }
    .validate()
    .is_err());
}

mod support;

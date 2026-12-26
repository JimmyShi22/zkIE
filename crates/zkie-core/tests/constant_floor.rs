use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::{
    division::constant_floor::{self as floor, Config},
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
fn signed_floor_and_batched_dimensions() {
    let cfg = Config {
        shift: 2,
        numerator_min: -128,
        numerator_bits: 8,
        quotient_min: -64,
        quotient_bits: 7,
    };
    for n in [7, 8, 9] {
        let b = support::backend(Parameters {
            version: 1,
            num_variables: n,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let values: Vec<_> = (0..1usize << n).map(|i| (i % 256) as i64 - 128).collect();
        let w = floor::compute(&values, cfg).unwrap();
        assert_eq!((w.quotient[127], w.remainder[127]), (-1, 3));
        let (r, d) = floor::commit(&b, &w).unwrap();
        let p = floor::prove(&Direct, &b, cfg, &r, &d, &w).unwrap();
        assert!(floor::verify(&Direct, &b, cfg, &r, &p).is_ok());
        assert!(floor::verify(&Direct, &b, Config { shift: 3, ..cfg }, &r, &p).is_err());
        let mut bad = floor::compute(&values, cfg).unwrap();
        bad.remainder[0] += 1;
        let (r, d) = floor::commit(&b, &bad).unwrap();
        assert!(floor::prove(&Direct, &b, cfg, &r, &d, &bad).is_err());
    }
    assert!(Config {
        shift: 30,
        numerator_min: -(1i64 << 61),
        numerator_bits: 62,
        quotient_min: -(1i64 << 50),
        quotient_bits: 51
    }
    .validate()
    .is_err());
}

#[test]
fn numerator_range_is_reused_only_when_mathematically_implied() {
    let aligned = Config {
        shift: 2,
        numerator_min: -128,
        numerator_bits: 8,
        quotient_min: -32,
        quotient_bits: 6,
    };
    assert_eq!(aligned.numerator_range_implied(), Ok(true));
    let unaligned = Config {
        quotient_min: -64,
        quotient_bits: 7,
        ..aligned
    };
    assert_eq!(unaligned.numerator_range_implied(), Ok(false));
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let values: Vec<i64> = (0..256).map(|i| i as i64 - 128).collect();
    for cfg in [aligned, unaligned] {
        let w = floor::compute(&values, cfg).unwrap();
        let (r, d) = floor::commit(&b, &w).unwrap();
        let proof = floor::prove(&Direct, &b, cfg, &r, &d, &w).unwrap();
        floor::verify(&Direct, &b, cfg, &r, &proof).unwrap();
        if cfg == aligned {
            assert!(floor::verify(&Direct, &b, unaligned, &r, &proof).is_err());
        }
    }
    let mut bad = floor::compute(&values, aligned).unwrap();
    bad.numerator[0] = 128;
    bad.quotient[0] = 32;
    bad.remainder[0] = 0;
    let (r, d) = floor::commit(&b, &bad).unwrap();
    assert!(floor::prove(&Direct, &b, aligned, &r, &d, &bad).is_err());
}

mod support;

#[test]
fn virtual_floor_returns_a_claim_bound_to_its_numerator() {
    let cfg = Config {
        shift: 2,
        numerator_min: -128,
        numerator_bits: 8,
        quotient_min: -32,
        quotient_bits: 6,
    };
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let values: Vec<i64> = (0..256).map(|i| i as i64 - 128).collect();
    let w = floor::compute(&values, cfg).unwrap();
    let (roots, data) = floor::commit_virtual(&b, &w).unwrap();
    let (p, claim) = floor::prove_virtual(&Direct, &b, cfg, &roots, &data, &w, b"request").unwrap();
    let actual = zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| {
        zkie_core::protocols::range::signed(values[i])
    })
    .unwrap();
    assert_eq!(claim.value, actual);
    let v = floor::verify_virtual(&Direct, &b, cfg, &roots, &p, b"request").unwrap();
    assert_eq!(v.point, claim.point);
    assert_eq!(v.value, claim.value);
    assert!(floor::verify_virtual(&Direct, &b, cfg, &roots, &p, b"different").is_err());
    assert!(floor::verify_virtual(
        &Direct,
        &b,
        Config {
            quotient_min: -64,
            quotient_bits: 7,
            ..cfg
        },
        &roots,
        &p,
        b"request"
    )
    .is_err());
    let mut bad = floor::compute(&values, cfg).unwrap();
    bad.remainder[0] = 4;
    let (r, d) = floor::commit_virtual(&b, &bad).unwrap();
    assert!(floor::prove_virtual(&Direct, &b, cfg, &r, &d, &bad, b"request").is_err());
}

#[test]
fn q51_to_q12_floor_preserves_signed_remainder_and_boundaries() {
    let shift = 51 - 12;
    let divisor = 1i64 << shift;
    let cfg = Config {
        shift,
        numerator_min: -(1i64 << 57),
        numerator_bits: 58,
        quotient_min: -(1i64 << 18),
        quotient_bits: 19,
    };
    cfg.validate().unwrap();
    assert_eq!(cfg.numerator_range_implied(), Ok(true));
    let mut values = vec![0i64; 256];
    values[..8].copy_from_slice(&[
        -divisor - 1,
        -divisor,
        -1,
        0,
        1,
        divisor - 1,
        divisor,
        (1i64 << 57) - 1,
    ]);
    let w = floor::compute(&values, cfg).unwrap();
    assert_eq!(&w.quotient[..7], &[-2, -1, -1, 0, 0, 0, 1]);
    assert_eq!(
        &w.remainder[..7],
        &[divisor - 1, 0, divisor - 1, 0, 1, divisor - 1, 0]
    );
    assert!(floor::compute(&[1i64 << 57], cfg).is_err());
    assert!(floor::compute(&[-(1i64 << 57) - 1], cfg).is_err());
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let (roots, data) = floor::commit_virtual(&b, &w).unwrap();
    let (proof, claim) =
        floor::prove_virtual(&Direct, &b, cfg, &roots, &data, &w, b"q51-to-q12").unwrap();
    let checked = floor::verify_virtual(&Direct, &b, cfg, &roots, &proof, b"q51-to-q12").unwrap();
    assert_eq!(checked.point, claim.point);
    assert_eq!(checked.value, claim.value);
    assert!(floor::verify_virtual(
        &Direct,
        &b,
        Config { shift: 38, ..cfg },
        &roots,
        &proof,
        b"q51-to-q12"
    )
    .is_err());
    let mut bad = floor::compute(&values, cfg).unwrap();
    bad.remainder[0] = divisor;
    let (bad_roots, bad_data) = floor::commit_virtual(&b, &bad).unwrap();
    assert!(
        floor::prove_virtual(&Direct, &b, cfg, &bad_roots, &bad_data, &bad, b"q51-to-q12").is_err()
    );
}

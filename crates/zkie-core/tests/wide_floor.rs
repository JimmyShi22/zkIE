use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::{
    division::wide_floor as wide,
    opening::{OpeningBoundary, OpeningRole},
};
use zkie_core::{OpeningProver, OpeningVerifier};
mod support;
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
fn cfg() -> wide::Config {
    wide::Config {
        numerator_min: -(1 << 58),
        numerator_bits: 59,
        quotient_min: -(1 << 17),
        quotient_bits: 18,
        product_min: -(1 << 59),
        product_bits: 60,
        denominator_min: 1 << 30,
        denominator_max: (3 << 44) - 1,
    }
}
#[test]
fn wide_relation_roundtrip_and_binding() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let c = cfg();
    let d = vec![1 << 40; 256];
    let n: Vec<_> = (0..256)
        .map(|i| {
            if i % 2 == 0 {
                -((1i64 << 50) + i)
            } else {
                (1i64 << 50) + i
            }
        })
        .collect();
    let w = wide::compute(&n, &d, c).unwrap();
    let (roots, data) = wide::commit(&b, &w).unwrap();
    let proof = wide::prove(&Direct, &b, c, &roots, &data, &w).unwrap();
    wide::verify(&Direct, &b, c, &roots, &proof).unwrap();
    let mut other = cfg();
    other.denominator_max -= 1;
    assert!(wide::verify(&Direct, &b, other, &roots, &proof).is_err());
    for kind in 0..4 {
        let mut wrong = w.clone();
        match kind {
            0 => wrong.remainder[0] += 1,
            1 => wrong.product[0] += 1,
            2 => wrong.denominator_slack[0] += 1,
            _ => wrong.quotient[0] += 1,
        }
        let (bad_roots, bad_data) = wide::commit(&b, &wrong).unwrap();
        assert!(wide::verify(&Direct, &b, c, &bad_roots, &proof).is_err());
        match wide::prove(&Direct, &b, c, &bad_roots, &bad_data, &wrong) {
            Err(_) => (),
            Ok(bad_proof) => assert!(wide::verify(&Direct, &b, c, &bad_roots, &bad_proof).is_err()),
        }
    }
}

#![cfg(feature = "research-test-hooks")]

use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::opening::{OpeningBoundary, OpeningRole};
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

mod support;
use zkie_core::protocols::{division::endpoint_guard as guard, range};
#[test]
fn endpoint_and_remainder_are_bound() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let c = guard::Config {
        endpoint: 12,
        shift: 4,
    };
    let i = [0, 11, 12, 12].repeat(8);
    let r = [15, 15, 8, 0].repeat(8);
    let w = guard::compute(c, &i, &r).unwrap();
    assert!(guard::compute(c, &[12], &[9]).is_err());
    assert!(guard::compute(c, &[13], &[0]).is_err());
    assert!(guard::compute(c, &[-1], &[0]).is_err());
    assert!(guard::compute(c, &[0], &[16]).is_err());
    let (ir, id) = b
        .commit(
            &i.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .unwrap();
    let (rr, rd) = b
        .commit(
            &r.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .unwrap();
    let rp = range::prove_bound(&Direct, &b, &rr, rd.clone(), &r, 0, 4, b"request").unwrap();
    range::verify_bound(&Direct, &b, &rr, 0, 4, &rp, b"request").unwrap();
    let (roots, data) = guard::commit(&b, &w).unwrap();
    let p = guard::prove(
        &Direct, &b, c, &ir, &id, &i, &rr, &rd, &roots, &data, &w, b"request",
    )
    .unwrap();
    guard::verify(&Direct, &b, c, &ir, &rr, &roots, &p, b"request").unwrap();
    assert!(guard::verify(&Direct, &b, c, &ir, &rr, &roots, &p, b"other").is_err());
    assert!(guard::verify(
        &Direct,
        &b,
        guard::Config { endpoint: 11, ..c },
        &ir,
        &rr,
        &roots,
        &p,
        b"request"
    )
    .is_err());
    let mut wrong_r = r.clone();
    wrong_r[2] = 9;
    let (wr, wd) = b
        .commit(
            &wrong_r
                .iter()
                .copied()
                .map(range::signed)
                .collect::<Vec<_>>(),
            &mut b.context(),
        )
        .unwrap();
    assert!(guard::verify(&Direct, &b, c, &ir, &wr, &roots, &p, b"request").is_err());
    let mut bad = guard::compute(c, &i, &r).unwrap();
    bad.adjusted[2] = -1;
    bad.slack[2] = 0;
    let (br, bd) = guard::commit(&b, &bad).unwrap();
    assert!(
        guard::prove(&Direct, &b, c, &ir, &id, &i, &wr, &wd, &br, &bd, &bad, b"request").is_err()
    );
}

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
use zkie_core::protocols::{division::clipped_rescale::endpoint as guard, range};
#[test]
fn endpoint_reuses_remainder_bit_and_rejects_bad_half() {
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
    let flags = vec![1i64; 32];
    let mut remainder = vec![8i64; 32];
    let flag_table = flags.iter().copied().map(range::signed).collect::<Vec<_>>();
    let (fr, fd) = b.commit(&flag_table, &mut b.context()).unwrap();
    let (rr, rd) = b
        .commit(
            &remainder
                .iter()
                .copied()
                .map(range::signed)
                .collect::<Vec<_>>(),
            &mut b.context(),
        )
        .unwrap();
    let (rp, bits) =
        range::prove_shared_bound(&Direct, &b, &rr, rd.clone(), &remainder, 0, 4, b"request")
            .unwrap();
    range::verify_bound(&Direct, &b, &rr, 0, 4, &rp, b"request").unwrap();
    let w = guard::compute_bits(c, &flags, &remainder).unwrap();
    let (roots, data) = guard::commit_bits(&b, &w).unwrap();
    let p = guard::prove_bits(
        &Direct, &b, c, &fr, &fd, &flags, &rr, &rd, &bits, &roots, &data, &w, b"request",
    )
    .unwrap();
    guard::verify_bits(&Direct, &b, c, &fr, &rr, &rp, &roots, &p, b"request").unwrap();
    assert!(guard::verify_bits(&Direct, &b, c, &fr, &rr, &rp, &roots, &p, b"other").is_err());
    remainder[0] = 9;
    assert!(guard::compute_bits(c, &flags, &remainder).is_err());
    let (br, bd) = b
        .commit(
            &remainder
                .iter()
                .copied()
                .map(range::signed)
                .collect::<Vec<_>>(),
            &mut b.context(),
        )
        .unwrap();
    let (_, bad_bits) =
        range::prove_shared_bound(&Direct, &b, &br, bd.clone(), &remainder, 0, 4, b"request")
            .unwrap();
    let mut bad = guard::compute_bits(c, &flags, &vec![8; 32]).unwrap();
    bad.low[0] = 1;
    let (broots, bdata) = guard::commit_bits(&b, &bad).unwrap();
    assert!(guard::prove_bits(
        &Direct, &b, c, &fr, &fd, &flags, &br, &bd, &bad_bits, &broots, &bdata, &bad, b"request"
    )
    .is_err());
}

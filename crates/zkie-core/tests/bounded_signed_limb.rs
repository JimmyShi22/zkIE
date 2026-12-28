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
use zkie_core::protocols::{range, tensor::bounded_signed_limb as limb};

#[test]
fn native_limb_boundaries_and_bound_proof() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let c = limb::Config {
        limb_bits: 62,
        extra: 1 << 55,
    };
    let bound = 1i64 << 62;
    let values = [
        -bound,
        -bound + 1,
        -1,
        0,
        1,
        bound - 1,
        bound,
        bound + (1 << 55),
    ]
    .repeat(4);
    let w = limb::compute(c, &values).unwrap();
    assert!(limb::compute(c, &[bound + (1 << 55) + 1]).is_err());
    assert!(limb::compute(c, &[-bound - 1]).is_err());
    let scalars = values
        .iter()
        .copied()
        .map(range::signed)
        .collect::<Vec<_>>();
    let (root, data) = b.commit(&scalars, &mut b.context()).unwrap();
    let (roots, internal) = limb::commit(&b, &w).unwrap();
    let p = limb::prove(
        &Direct,
        &b,
        c,
        &root,
        &data,
        &roots,
        &internal,
        &w,
        b"row-binding",
    )
    .unwrap();
    limb::verify(&Direct, &b, c, &root, &roots, &p, b"row-binding").unwrap();
    let mut changed = scalars.clone();
    changed[0] += Scalar::new(1);
    let (wrong_root, _) = b.commit(&changed, &mut b.context()).unwrap();
    assert!(limb::verify(&Direct, &b, c, &wrong_root, &roots, &p, b"row-binding").is_err());
    assert!(limb::verify(&Direct, &b, c, &root, &roots, &p, b"other-binding").is_err());
    assert!(limb::verify(
        &Direct,
        &b,
        limb::Config {
            extra: (1 << 55) - 1,
            ..c
        },
        &root,
        &roots,
        &p,
        b"row-binding"
    )
    .is_err());
    // A self-consistent representation just above the inclusive upper bound
    // must fail the conditional relation, not merely the host input check.
    let mut out_of_range = scalars.clone();
    out_of_range[7] = range::signed(bound + (1 << 55) + 1);
    let (bad_source, bad_source_data) = b.commit(&out_of_range, &mut b.context()).unwrap();
    let mut upper = w.clone();
    upper.low[7] = (1 << 55) + 1;
    upper.slack[7] = 0;
    upper.sum[7] = upper.low[7];
    let (upper_roots, upper_data) = limb::commit(&b, &upper).unwrap();
    assert!(limb::prove(
        &Direct,
        &b,
        c,
        &bad_source,
        &bad_source_data,
        &upper_roots,
        &upper_data,
        &upper,
        b"row-binding"
    )
    .is_err());

    // Even if the source and all new columns are committed, contradictory
    // high bits and an invalid upper limb cannot satisfy the constraints.
    for case in 0..2 {
        let mut bad = w.clone();
        if case == 0 {
            bad.high0[0] = 1;
            bad.high1[0] = 1;
        } else {
            bad.low[7] = (1 << 55) + 1;
            bad.sum[7] = bad.low[7];
        }
        let (br, bd) = limb::commit(&b, &bad).unwrap();
        match limb::prove(&Direct, &b, c, &root, &data, &br, &bd, &bad, b"row-binding") {
            Ok(bp) => {
                assert!(limb::verify(&Direct, &b, c, &root, &br, &bp, b"row-binding").is_err())
            }
            Err(_) => {}
        }
    }
}

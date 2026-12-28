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
use zkie_core::protocols::{
    range,
    tensor::{axis_map::AxisMap, bounded_broadcast as bound, bounded_signed_limb as limb},
};
#[test]
fn row_binding_and_invalid_tensor_high_limb() {
    let mk = |n| {
        support::backend(Parameters {
            version: 1,
            num_variables: n,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap()
    };
    let rows = mk(5);
    let tensor = mk(6);
    let b = 1i64 << 62;
    let cs = (0..32)
        .map(|i| match i % 3 {
            0 => -b,
            1 => 0,
            _ => b,
        })
        .collect::<Vec<_>>();
    let js = (0..32).map(|i| (i % 3) as u8).collect::<Vec<_>>();
    let lw = limb::compute(
        limb::Config {
            limb_bits: 62,
            extra: 1 << 55,
        },
        &cs,
    )
    .unwrap();
    let (cr, cd) = rows
        .commit(
            &cs.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut rows.context(),
        )
        .unwrap();
    let (lr, ld) = limb::commit(&rows, &lw).unwrap();
    let lp = limb::prove(
        &Direct,
        &rows,
        limb::Config {
            limb_bits: 62,
            extra: 1 << 55,
        },
        &cr,
        &cd,
        &lr,
        &ld,
        &lw,
        b"request",
    )
    .unwrap();
    limb::verify(
        &Direct,
        &rows,
        limb::Config {
            limb_bits: 62,
            extra: 1 << 55,
        },
        &cr,
        &lr,
        &lp,
        b"request",
    )
    .unwrap();
    let ks = (0..64).map(|i| js[i / 2]).collect::<Vec<_>>();
    let (values, gaps) = bound::compute(&js, |i| i / 2, &ks).unwrap();
    let map = AxisMap::new(6, (1..6).collect()).unwrap();
    let (r, d) = bound::commit(&tensor, &values, &gaps).unwrap();
    let p = bound::prove(
        &Direct, &rows, &tensor, &map, &lr.high0, &lr.high1, &ld.high0, &ld.high1, &r, &d, &values,
        &gaps, b"request",
    )
    .unwrap();
    bound::verify(
        &Direct, &rows, &tensor, &map, &lr.high0, &lr.high1, &r, &p, b"request",
    )
    .unwrap();
    assert!(
        bound::verify(&Direct, &rows, &tensor, &map, &lr.high0, &lr.high1, &r, &p, b"other")
            .is_err()
    );
    let wrong = AxisMap::new(6, vec![0, 2, 3, 4, 5]).unwrap();
    assert!(bound::verify(
        &Direct, &rows, &tensor, &wrong, &lr.high0, &lr.high1, &r, &p, b"request"
    )
    .is_err());
    let mut bad = values.clone();
    bad[0] = 1;
    let (br, bd) = bound::commit(&tensor, &bad, &gaps).unwrap();
    assert!(bound::prove(
        &Direct, &rows, &tensor, &map, &lr.high0, &lr.high1, &ld.high0, &ld.high1, &br, &bd, &bad,
        &gaps, b"request"
    )
    .is_err());
    let mut kbad = ks;
    kbad[0] = 1;
    assert!(bound::compute(&js, |i| i / 2, &kbad).is_err());
}

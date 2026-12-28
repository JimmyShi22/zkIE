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

use zkie_core::protocols::division::{
    clipped_rescale as cr,
    constant_floor::{requantize, Rounding},
};
#[test]
fn integer_grid_boundaries_and_configuration() {
    for shift in [1, 14, 37, 39, 41] {
        for rounding in [Rounding::Floor, Rounding::NearestTiesPositiveInfinity] {
            let c = cr::Config {
                shift,
                offset: rounding.offset(shift).unwrap(),
                cutoff: 196608,
                input_bits: (shift + 25).min(62),
            };
            c.widths().unwrap();
            let a = 1i128 << shift;
            let mut input = vec![0, -1, -((1i64 << c.input_bits) - 1)];
            for q in [-196609i128, -196608, -196607, -2, -1, 0] {
                for r in [0, a / 2 - 1, a / 2, a / 2 + 1, a - 1] {
                    let x = q * a + r;
                    if x <= 0 && x >= -((1i128 << c.input_bits) - 1) {
                        input.push(x as i64);
                    }
                }
            }
            let w = cr::compute(c, &input).unwrap();
            for (i, &x) in input.iter().enumerate() {
                let q = requantize(x.into(), shift, rounding).unwrap();
                assert_eq!(w.index[i] as i128, (q + c.cutoff as i128).max(0));
                assert_eq!(
                    x as i128 + c.offset as i128,
                    a * (w.index[i] as i128 - c.cutoff as i128 - w.tail[i] as i128)
                        + w.remainder[i] as i128
                );
                assert_eq!(w.index[i] as i128 * w.tail[i] as i128, 0);
                assert!(w.index[i] >= 0 && w.index[i] <= c.cutoff);
            }
            assert!(cr::compute(c, &[1]).is_err());
            assert!(cr::compute(c, &[-(1i64 << c.input_bits)]).is_err());
        }
    }
    let c = cr::Config {
        shift: 37,
        offset: 1 << 36,
        cutoff: 196608,
        input_bits: 62,
    };
    assert!(cr::Config { offset: 7, ..c }.widths().is_err());
    assert!(cr::Config { shift: 0, ..c }.widths().is_err());
    assert!(cr::Config {
        cutoff: i64::MAX,
        ..c
    }
    .widths()
    .is_err());
}
#[test]
fn proof_binds_input_remainder_tail_and_configuration() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let c = cr::Config {
        shift: 4,
        offset: 8,
        cutoff: 12,
        input_bits: 12,
    };
    let values = [0, -1, -7, -8, -9, -191, -192, -193].repeat(4);
    let w = cr::compute(c, &values).unwrap();
    let (roots, data) = cr::commit(&b, &w).unwrap();
    zkie_core::metrics::reset();
    zkie_core::metrics::enable(true);
    let p = cr::prove(&Direct, &b, c, &roots, &data, &w, b"binding").unwrap();
    cr::verify(&Direct, &b, c, &roots, &p, b"binding").unwrap();
    zkie_core::metrics::enable(false);
    let scopes = zkie_core::metrics::scoped_snapshot();
    for name in ["delta", "index", "tail", "remainder"] {
        for event in ["range_prove", "range_verify"] {
            assert!(
                scopes.iter().any(|(path, kind, count, _)| path
                    .ends_with(&format!("clipped-rescale/{name}/range"))
                    && *kind == event
                    && *count == 1),
                "missing {name} {event} measurement: {scopes:?}"
            );
        }
    }
    assert!(cr::verify(&Direct, &b, c, &roots, &p, b"other").is_err());
    assert!(cr::verify(
        &Direct,
        &b,
        cr::Config { offset: 0, ..c },
        &roots,
        &p,
        b"binding"
    )
    .is_err());
    assert!(cr::verify(
        &Direct,
        &b,
        cr::Config { cutoff: 11, ..c },
        &roots,
        &p,
        b"binding"
    )
    .is_err());
    for column in 0..4 {
        let mut bad = cr::compute(c, &values).unwrap();
        match column {
            0 => bad.input[0] = -2,
            1 => bad.index[0] += 1,
            2 => bad.tail[0] = 1,
            _ => bad.remainder[0] += 1,
        };
        let (br, bd) = cr::commit(&b, &bad).unwrap();
        assert!(cr::verify(&Direct, &b, c, &br, &p, b"binding").is_err());
        match cr::prove(&Direct, &b, c, &br, &bd, &bad, b"binding") {
            Ok(bp) => assert!(cr::verify(&Direct, &b, c, &br, &bp, b"binding").is_err()),
            Err(_) => {}
        }
    }
}

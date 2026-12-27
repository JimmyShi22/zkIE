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
#[test]
fn positive_part_binds_endpoints_offset_and_output() {
    use zkie_core::protocols::arithmetic::positive_part as pp;
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let c = pp::Config {
        input_min: -1023,
        input_max: 0,
        offset: 256,
    };
    let input = [-1023, -257, -256, -255, -1, 0, -200, -300].repeat(4);
    let w = pp::compute(c, &input).unwrap();
    assert_eq!(
        w.positive,
        input.iter().map(|v| (v + 256).max(0)).collect::<Vec<_>>()
    );
    let vals: Vec<_> = input
        .iter()
        .copied()
        .map(zkie_core::protocols::range::signed)
        .collect();
    let (root, data) = b.commit(&vals, &mut b.context()).unwrap();
    let (r, d) = pp::commit(&b, &w).unwrap();
    let p = pp::prove(&Direct, &b, c, &root, &data, &r, &d, &w, b"test").unwrap();
    pp::verify(&Direct, &b, c, &root, &r, &p, b"test").unwrap();
    assert!(pp::verify(&Direct, &b, c, &root, &r, &p, b"wrong").is_err());
    assert!(pp::verify(
        &Direct,
        &b,
        pp::Config { offset: 255, ..c },
        &root,
        &r,
        &p,
        b"test"
    )
    .is_err());
    let mut bad = pp::compute(c, &input).unwrap();
    bad.positive[0] = 1;
    let (br, bd) = pp::commit(&b, &bad).unwrap();
    assert!(pp::prove(&Direct, &b, c, &root, &data, &br, &bd, &bad, b"test").is_err());
    assert!(pp::verify(&Direct, &b, c, &root, &br, &p, b"test").is_err());
    assert!(pp::compute(c, &[1]).is_err());
    assert!(pp::compute(c, &[-1024]).is_err());
    assert!(pp::Config {
        input_min: i64::MAX,
        input_max: i64::MAX,
        offset: i64::MIN
    }
    .widths()
    .is_err());
    assert!(pp::Config {
        input_min: -(1 << 60),
        input_max: 1 << 60,
        offset: 0
    }
    .widths()
    .is_err());
}

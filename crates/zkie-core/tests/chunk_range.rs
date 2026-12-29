//! Exact range composition and retained top-bit tests, using existing PCS and LogUp.
mod support;
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        opening::{OpeningBoundary, OpeningRole},
        range::{self, chunked},
    },
    OpeningProver, OpeningVerifier,
};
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
fn exact_chunks_partial_top_and_config_rejection() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 6,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    for (bits, width, retain, min) in [(8, 25, false, 0), (12, 25, false, -123), (16, 37, true, 0)]
    {
        let c = chunked::Config {
            minimum: min,
            width,
            chunk_bits: bits,
            retain_top_bits: retain,
        };
        let max = (1i64 << width) - 1;
        let x: Vec<_> = (0..64)
            .map(|i| {
                min + match i % 6 {
                    0 => 0,
                    1 => max,
                    2 => 1,
                    3 => (1i64 << (width - 1)) - 1,
                    4 => 1i64 << (width - 1),
                    _ => max - 1,
                }
            })
            .collect();
        let f: Vec<_> = x.iter().copied().map(range::signed).collect();
        let (r, d) = b.commit(&f, &mut b.context()).unwrap();
        let (p, top) = chunked::prove(&Direct, &b, c, &r, &d, &x, b"range-test").unwrap();
        chunked::verify(&Direct, &b, c, &r, &p, b"range-test").unwrap();
        assert_eq!(top.is_some(), retain);
        let bytes = bincode::serialize(&p).unwrap();
        let restored = bincode::deserialize(&bytes).unwrap();
        chunked::verify(&Direct, &b, c, &r, &restored, b"range-test").unwrap();
        assert!(chunked::verify(&Direct, &b, c, &r, &p, b"other-request").is_err());
        assert!(chunked::verify(
            &Direct,
            &b,
            chunked::Config {
                width: width - 1,
                ..c
            },
            &r,
            &p,
            b"range-test"
        )
        .is_err());
        assert!(chunked::verify(
            &Direct,
            &b,
            chunked::Config {
                retain_top_bits: !retain,
                ..c
            },
            &r,
            &p,
            b"range-test"
        )
        .is_err());
        let mut bad = x.clone();
        bad[0] = min - 1;
        assert!(chunked::prove(&Direct, &b, c, &r, &d, &bad, b"range-test").is_err());
        bad[0] = min + (1i64 << width);
        assert!(chunked::prove(&Direct, &b, c, &r, &d, &bad, b"range-test").is_err());
        let mut wrong = f;
        wrong[0] += Scalar::new(1);
        let (wr, _) = b.commit(&wrong, &mut b.context()).unwrap();
        assert!(chunked::verify(&Direct, &b, c, &wr, &p, b"range-test").is_err());
    }
}

#[test]
fn virtual_chunks_return_exact_source_evaluation() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 6,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    for (width, min) in [(29, -(1 << 28)), (19, -(1 << 18)), (39, 0)] {
        let c = chunked::Config {
            minimum: min,
            width,
            chunk_bits: 16,
            retain_top_bits: false,
        };
        let x: Vec<_> = (0..64)
            .map(|i| min + if i % 3 == 0 { (1i64 << width) - 1 } else { i })
            .collect();
        let (p, claim) = chunked::prove_virtual(&Direct, &b, c, &x, b"virtual-range").unwrap();
        assert_eq!(
            claim,
            chunked::verify_virtual(&Direct, &b, c, &p, b"virtual-range").unwrap()
        );
        let mut v: Vec<_> = x.iter().copied().map(range::signed).collect();
        for r in &claim.point {
            for i in 0..v.len() / 2 {
                v[i] = v[2 * i] + *r * (v[2 * i + 1] - v[2 * i]);
            }
            v.truncate(v.len() / 2);
        }
        assert_eq!(claim.value, v[0]);
        assert!(chunked::verify_virtual(&Direct, &b, c, &p, b"other").is_err());
        assert!(chunked::verify_virtual(
            &Direct,
            &b,
            chunked::Config {
                minimum: min + 1,
                ..c
            },
            &p,
            b"virtual-range"
        )
        .is_err());
        let (root, _) = b
            .commit(
                &x.iter().copied().map(range::signed).collect::<Vec<_>>(),
                &mut b.context(),
            )
            .unwrap();
        assert!(chunked::verify(&Direct, &b, c, &root, &p, b"virtual-range").is_err());
    }
}

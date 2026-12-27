//! Isolated component comparison; not a model or protocol replacement.
use std::{sync::Arc, time::Instant};
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        opening::{OpeningBoundary, OpeningRole},
        range,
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

fn main() {
    use zkie_core::protocols::arithmetic::{affine, bounded_max as old, positive_part as new};
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 16,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap(),
    ));
    let k = 16 << 14;
    let lo = -((1i64 << 25) - 1);
    let q: Vec<i64> = (0..65536)
        .map(|i| [lo, -k - 1, -k, -k + 1, -1, 0, -1000000, -100][i % 8])
        .collect();
    let (qr, qd) = b
        .commit(
            &q.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .unwrap();
    let a: Vec<i64> = q.iter().map(|v| v + k).collect();
    let oc = old::Config { bits: 25 };
    let nc = new::Config {
        input_min: lo,
        input_max: 0,
        offset: k,
    };
    let ow = old::compute(&a, &vec![0; 65536], oc).unwrap();
    let nw = new::compute(nc, &q).unwrap();
    assert_eq!(ow.columns[old::OUTPUT], nw.positive);
    zkie_core::metrics::enable(true);
    for repeat in 0..3 {
        for variant in if repeat % 2 == 0 { [0, 1] } else { [1, 0] } {
            zkie_core::metrics::reset();
            let t = Instant::now();
            let (psec, vsec, bytes) = if variant == 0 {
                let (r, d) = old::commit_public_constant(&b, &ow, oc, 0).unwrap();
                let p = old::prove_public_constant_with_bound(
                    &Direct,
                    &b,
                    oc,
                    0,
                    Some((lo + k, k)),
                    &r,
                    &d,
                    &ow,
                )
                .unwrap();
                let st = affine::Statement {
                    roots: vec![r.column(old::LEFT).unwrap().clone(), qr.clone()],
                    coefficients: vec![range::signed(1), range::signed(-1)],
                    constant: range::signed(-k),
                };
                let link = affine::prove(
                    &Direct,
                    affine::Version::Variables(16),
                    &b,
                    &st,
                    &[d.column(old::LEFT).unwrap().clone(), qd.clone()],
                )
                .unwrap();
                let ps = t.elapsed().as_secs_f64();
                let v = Instant::now();
                old::verify_public_constant_with_bound(
                    &Direct,
                    &b,
                    oc,
                    0,
                    Some((lo + k, k)),
                    &r,
                    &p,
                )
                .unwrap();
                affine::verify(&Direct, affine::Version::Variables(16), &b, &st, &link).unwrap();
                (
                    ps,
                    v.elapsed().as_secs_f64(),
                    bincode::serialized_size(&p).unwrap()
                        + bincode::serialized_size(&link).unwrap(),
                )
            } else {
                let (r, d) = new::commit(&b, &nw).unwrap();
                let p = new::prove(&Direct, &b, nc, &qr, &qd, &r, &d, &nw, b"clip-local").unwrap();
                let ps = t.elapsed().as_secs_f64();
                let v = Instant::now();
                new::verify(&Direct, &b, nc, &qr, &r, &p, b"clip-local").unwrap();
                (
                    ps,
                    v.elapsed().as_secs_f64(),
                    bincode::serialized_size(&p).unwrap(),
                )
            };
            println!("clip repeat={repeat} variant={variant} prove={psec:.9} verify={vsec:.9} bytes={bytes} metrics={:?}",zkie_core::metrics::snapshot());
        }
    }
}

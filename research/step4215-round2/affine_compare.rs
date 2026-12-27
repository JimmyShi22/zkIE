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
    use zkie_core::protocols::{
        arithmetic::{affine, pointwise_product as product},
        multipoint::Evaluation,
    };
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
    let k = 20480i64;
    let index: Vec<_> = (0..65536)
        .map(|i| range::signed(if i % 2 == 0 { k } else { (i % 20000) as i64 }))
        .collect();
    let delta: Vec<_> = (0..65536)
        .map(|i| Scalar::new(if i % 2 == 0 { i as u64 } else { 0 }))
        .collect();
    let shifted: Vec<_> = index.iter().map(|x| *x + range::signed(-k)).collect();
    let (ir, id) = b.commit(&index, &mut b.context()).unwrap();
    let (dr, dd) = b.commit(&delta, &mut b.context()).unwrap();
    let claim = Evaluation {
        point: vec![Scalar::new(7); 16],
        value: Scalar::new(0),
    };
    zkie_core::metrics::enable(true);
    for rep in 0..3 {
        for variant in if rep % 2 == 0 { [0, 1] } else { [1, 0] } {
            zkie_core::metrics::reset();
            let t = Instant::now();
            let (ps, vs, bytes) = if variant == 0 {
                let (sr, sd) = b.commit(&shifted, &mut b.context()).unwrap();
                let st = affine::Statement {
                    roots: vec![sr.clone(), ir.clone()],
                    coefficients: vec![range::signed(1), range::signed(-1)],
                    constant: range::signed(k),
                };
                let link = affine::prove(
                    &Direct,
                    affine::Version::Variables(16),
                    &b,
                    &st,
                    &[sd.clone(), id.clone()],
                )
                .unwrap();
                let p = product::prove_virtual(
                    &Direct,
                    &b,
                    &dr,
                    &sr,
                    &dd,
                    &sd,
                    &delta,
                    &shifted,
                    &claim,
                    b"affine-column",
                )
                .unwrap();
                let ps = t.elapsed().as_secs_f64();
                let t = Instant::now();
                affine::verify(&Direct, affine::Version::Variables(16), &b, &st, &link).unwrap();
                product::verify_virtual(&Direct, &b, &dr, &sr, &claim, b"affine-column", &p)
                    .unwrap();
                (
                    ps,
                    t.elapsed().as_secs_f64(),
                    bincode::serialized_size(&p).unwrap()
                        + bincode::serialized_size(&link).unwrap(),
                )
            } else {
                let p = product::prove_virtual_right_offset(
                    &Direct,
                    &b,
                    &dr,
                    &ir,
                    &dd,
                    &id,
                    &delta,
                    &index,
                    range::signed(-k),
                    &claim,
                    b"affine-column",
                )
                .unwrap();
                let ps = t.elapsed().as_secs_f64();
                let t = Instant::now();
                product::verify_virtual_right_offset(
                    &Direct,
                    &b,
                    &dr,
                    &ir,
                    range::signed(-k),
                    &claim,
                    b"affine-column",
                    &p,
                )
                .unwrap();
                let vs = t.elapsed().as_secs_f64();
                assert!(product::verify_virtual_right_offset(
                    &Direct,
                    &b,
                    &dr,
                    &ir,
                    range::signed(1 - k),
                    &claim,
                    b"affine-column",
                    &p
                )
                .is_err());
                (ps, vs, bincode::serialized_size(&p).unwrap())
            };
            println!("affine repeat={rep} variant={variant} prove={ps:.9} verify={vs:.9} bytes={bytes} metrics={:?}",zkie_core::metrics::snapshot());
        }
    }
}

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
        arithmetic::positive_part as clip,
        division::{clipped_rescale as joint, constant_floor as old},
    };
    let nv = std::env::var("COMPARE_VARIABLES")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(16);
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: nv,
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
    let shift = 37;
    let k = 12 << 14;
    let a = 1i64 << shift;
    let h = a / 2;
    let oc = old::Config {
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        shift,
        offset: h,
        numerator_min: -((1i64 << 61) + (1i64 << 55)),
        numerator_bits: 62,
        quotient_min: -((1 << 25) - 1),
        quotient_bits: 25,
    };
    let cc = clip::Config {
        input_min: oc.quotient_min,
        input_max: 0,
        offset: k,
    };
    let nc = joint::Config {
        shift,
        offset: h,
        cutoff: k,
        input_bits: 62,
    };
    let values: Vec<i64> = (0..1usize << nv)
        .map(|i| {
            [
                0,
                -1,
                -h,
                -h - 1,
                -a * k - h,
                -a * k - h - 1,
                oc.numerator_min,
                -(a * 3),
            ][i % 8]
        })
        .collect();
    let ow = old::compute(&values, oc).unwrap();
    let cw = clip::compute(cc, &ow.quotient).unwrap();
    let nw = joint::compute(nc, &values).unwrap();
    assert_eq!(nw.index, cw.positive);
    assert_eq!(nw.tail, cw.negative);
    assert_eq!(nw.remainder, ow.remainder);
    zkie_core::metrics::enable(true);
    for repeat in 0..3 {
        for variant in if repeat % 2 == 0 { [0, 1] } else { [1, 0] } {
            zkie_core::metrics::reset();
            let t = Instant::now();
            let (psec, vsec, bytes) = if variant == 0 {
                let (r, d) = old::commit(&b, &ow).unwrap();
                let p = old::prove(&Direct, &b, oc, &r, &d, &ow).unwrap();
                let np = range::prove(
                    &Direct,
                    &b,
                    &r.numerator,
                    d.numerator.clone(),
                    &values,
                    -((1i64 << 62) - 1),
                    62,
                )
                .unwrap();
                let (cr, cd) = clip::commit(&b, &cw).unwrap();
                let cp = clip::prove(
                    &Direct,
                    &b,
                    cc,
                    &r.quotient,
                    &d.quotient,
                    &cr,
                    &cd,
                    &cw,
                    b"compare",
                )
                .unwrap();
                let ps = t.elapsed().as_secs_f64();
                let vt = Instant::now();
                old::verify(&Direct, &b, oc, &r, &p).unwrap();
                range::verify(&Direct, &b, &r.numerator, -((1i64 << 62) - 1), 62, &np).unwrap();
                clip::verify(&Direct, &b, cc, &r.quotient, &cr, &cp, b"compare").unwrap();
                (
                    ps,
                    vt.elapsed().as_secs_f64(),
                    bincode::serialized_size(&(r, p, np, cr, cp)).unwrap(),
                )
            } else {
                let (r, d) = joint::commit(&b, &nw).unwrap();
                let p = joint::prove(&Direct, &b, nc, &r, &d, &nw, b"compare").unwrap();
                let ps = t.elapsed().as_secs_f64();
                let vt = Instant::now();
                joint::verify(&Direct, &b, nc, &r, &p, b"compare").unwrap();
                (
                    ps,
                    vt.elapsed().as_secs_f64(),
                    bincode::serialized_size(&(r, p)).unwrap(),
                )
            };
            println!("joint_rescale variables={nv} repeat={repeat} variant={variant} prove={psec:.9} verify={vsec:.9} bytes={bytes} metrics={:?}",zkie_core::metrics::snapshot());
        }
    }
}

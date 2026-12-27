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
    let bytes =
        std::fs::read(std::env::var("ZKIE_RANGE_SOURCE").expect("frozen c_fc tensor")).unwrap();
    let x: Vec<i64> = bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(x.len(), 64 * 3072);
    let bound = 1_378_585_286_400i128;
    let qlo = (-bound + 2048).div_euclid(4096);
    let qhi = (bound + 2048).div_euclid(4096);
    assert!(qlo >= -(1 << 29) && qhi < (1 << 29));
    let abs = qlo.unsigned_abs().max(qhi.unsigned_abs());
    assert!(abs < (1 << 29));
    println!(
        "contract quotient=[{qlo},{qhi}] tail_max={} signed_bits=30 nonnegative_bits=29",
        abs.saturating_sub(5 * 4096)
    );
    let q: Vec<i64> = (0..64)
        .flat_map(|t| (0..1024).map(move |f| (t, f)))
        .map(|(t, f)| {
            let v = x[t * 3072 + f];
            assert!(i128::from(v).abs() <= bound);
            (v + 2048).div_euclid(4096)
        })
        .collect();
    let tail: Vec<i64> = q.iter().map(|v| (v.abs() - 5 * 4096).max(0)).collect();
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap(),
    );
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 16,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(pool);
    let roots: Vec<_> = [&q, &tail]
        .iter()
        .map(|v| {
            b.commit(
                &v.iter().copied().map(range::signed).collect::<Vec<_>>(),
                &mut b.context(),
            )
            .unwrap()
        })
        .collect();
    let variants = [
        ("signed44", 0, 44),
        ("signed30", 0, 30),
        ("signed32", 0, 32),
        ("tail44", 1, 44),
        ("tail29", 1, 29),
        ("tail32", 1, 32),
    ];
    zkie_core::metrics::enable(true);
    for repeat in 0..3 {
        let order: Vec<usize> = if repeat % 2 == 0 {
            (0..6).collect()
        } else {
            (0..6).rev().collect()
        };
        for j in order {
            let (name, source, width) = variants[j];
            let v = if source == 0 { &q } else { &tail };
            let min = if source == 0 {
                -(1i64 << (width - 1))
            } else {
                0
            };
            zkie_core::metrics::reset();
            let start = Instant::now();
            let p = range::prove_bound(
                &Direct,
                &b,
                &roots[source].0,
                roots[source].1.clone(),
                v,
                min,
                width,
                b"round2-local-range-comparison",
            )
            .unwrap();
            let seconds = start.elapsed().as_secs_f64();
            let metrics = zkie_core::metrics::snapshot();
            let domains = zkie_core::metrics::domain_snapshot();
            let start = Instant::now();
            range::verify_bound(
                &Direct,
                &b,
                &roots[source].0,
                min,
                width,
                &p,
                b"round2-local-range-comparison",
            )
            .unwrap();
            println!("sample repeat={repeat} variant={name} prove={seconds:.9} verify={:.9} bytes={} metrics={metrics:?} domains={domains:?}",start.elapsed().as_secs_f64(),bincode::serialized_size(&p).unwrap());
        }
    }
}

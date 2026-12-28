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
// Research-only composition of existing protocols; no model dispatch changes.
fn main() {
    use zkie_core::protocols::division::constant_divisor as div;
    use zkie_graph::node::op_node::integer_sqrt as sqrt;
    let tokens: usize = std::env::var("ZKIE_TOKENS").unwrap().parse().unwrap();
    assert!([64, 512].contains(&tokens));
    let raw = std::fs::read(std::env::var("ZKIE_ROW_INPUT").unwrap()).unwrap();
    let input: Vec<i64> = raw
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(input.len(), tokens * 768);
    let mean_config = div::Config {
        divisor: 768,
        numerator_min: -(1 << 25),
        numerator_bits: 26,
        quotient_min: -(1 << 15),
        quotient_bits: 16,
    };
    let sum: Vec<i64> = input.chunks_exact(768).map(|r| r.iter().sum()).collect();
    let variance: Vec<i64> = input
        .chunks_exact(768)
        .zip(&sum)
        .map(|(r, &s)| {
            let a = s.div_euclid(768);
            let q: i128 = r
                .iter()
                .map(|&x| {
                    let d = i128::from(x - a);
                    d * d
                })
                .sum();
            i64::try_from(q + 128849).unwrap()
        })
        .collect();
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap(),
    );
    zkie_core::metrics::enable(true);
    for repeat in 0..2 {
        let order = if repeat == 0 {
            [256usize, 1]
        } else {
            [1usize, 256]
        };
        for expansion in order {
            let mut b = Backend::new(Parameters {
                version: 1,
                num_variables: (tokens * expansion).trailing_zeros() as usize,
                security_bits: 32,
                pow_bits: 10,
            })
            .unwrap();
            b.set_execution_pool(pool.clone());
            let expand = |v: &[i64]| {
                v.iter()
                    .flat_map(|&x| std::iter::repeat_n(x, expansion))
                    .collect::<Vec<_>>()
            };
            zkie_core::metrics::reset();
            let t = Instant::now();
            let w = div::compute(&expand(&sum), mean_config).unwrap();
            let (roots, data) = div::commit(&b, &w).unwrap();
            let commit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let p = div::prove(&Direct, &b, mean_config, &roots, &data, &w).unwrap();
            let prove = t.elapsed().as_secs_f64();
            let m = zkie_core::metrics::snapshot();
            let t = Instant::now();
            div::verify(&Direct, &b, mean_config, &roots, &p).unwrap();
            println!("sample relation=mean tokens={tokens} expansion={expansion} repeat={repeat} commit={commit:.9} prove={prove:.9} verify={:.9} bytes={} metrics={m:?}",t.elapsed().as_secs_f64(),bincode::serialized_size(&p).unwrap());
            zkie_core::metrics::reset();
            let t = Instant::now();
            let w = sqrt::compute_with_bits(&expand(&variance), 40).unwrap();
            let (roots, data) = sqrt::commit_witness(&b, &w).unwrap();
            let commit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let p = sqrt::prove_with_bits(&b, &roots, &data, &w, 40).unwrap();
            let prove = t.elapsed().as_secs_f64();
            let m = zkie_core::metrics::snapshot();
            let t = Instant::now();
            sqrt::verify_with_bits(&b, &roots, &p, 40).unwrap();
            println!("sample relation=sqrt tokens={tokens} expansion={expansion} repeat={repeat} commit={commit:.9} prove={prove:.9} verify={:.9} bytes={} metrics={m:?}",t.elapsed().as_secs_f64(),bincode::serialized_size(&p).unwrap());
        }
    }
    println!("scope=isolated-existing-relations not-integrated-LayerNorm no-cross-domain-closure-cost-included");
}

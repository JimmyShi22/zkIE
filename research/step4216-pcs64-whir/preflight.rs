//! Research-only constructor and single-opening cost preflight.
use std::{env, sync::Arc, time::Instant};
use zkie_core::{
    pcs::whir::{Backend, Parameters, Scalar},
    OpeningVerifier,
};

fn main() {
    let args: Vec<_> = env::args().collect();
    if args.get(1).map(String::as_str) == Some("construct") {
        for (s, p) in [
            (32, 10),
            (90, 17),
            (128, 32),
            (128, 41),
            (128, 42),
            (128, 50),
            (128, 51),
        ] {
            for v in 6..=22 {
                let params = Parameters {
                    version: 1,
                    num_variables: v,
                    security_bits: s,
                    pow_bits: p,
                };
                println!(
                    "construct params={params:?} result={:?}",
                    Backend::new(params).map(|_| ())
                );
            }
        }
        return;
    }
    let security: usize = args[1].parse().unwrap();
    let pow: usize = args[2].parse().unwrap();
    let variables: usize = args[3].parse().unwrap();
    let threads: usize = args[4].parse().unwrap();
    let mut backend = Backend::new(Parameters {
        version: 1,
        num_variables: variables,
        security_bits: security,
        pow_bits: pow,
    })
    .unwrap();
    backend.set_execution_pool(Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap(),
    ));
    assert_eq!(backend.execution_threads(), threads);
    let table: Vec<_> = (0..1usize << variables)
        .map(|v| Scalar::new((v as u64) * 7 + 3))
        .collect();
    let point: Vec<_> = (0..variables).map(|v| Scalar::new(v as u64 + 7)).collect();
    let mut context = backend.context();
    let start = Instant::now();
    let (root, data) = backend.commit(&table, &mut context).unwrap();
    println!(
        "params={security}/{pow} variables={variables} threads={} commitment_s={:.9}",
        backend.execution_threads(),
        start.elapsed().as_secs_f64()
    );
    let start = Instant::now();
    let (proof, value) = backend.open(data, &point, &mut context).unwrap();
    println!(
        "opening_s={:.9} proof_bytes={}",
        start.elapsed().as_secs_f64(),
        bincode::serialized_size(&proof).unwrap()
    );
    let mut verify = backend.context();
    backend.bind_commitment(&root, &mut verify).unwrap();
    let start = Instant::now();
    backend
        .verify_opening(&root, &point, &value, &proof, &mut verify)
        .unwrap();
    println!("verify_s={:.9} result=ok", start.elapsed().as_secs_f64());
}

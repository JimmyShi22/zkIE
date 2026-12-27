//! Eager versus shared immutable prover data; each mode runs in its own process.
use std::{sync::Arc, time::Instant};
use zkie_core::{
    pcs::whir::{Backend, Parameters, Scalar},
    OpeningProver, OpeningVerifier,
};
fn main() {
    let eager = std::env::args().nth(1).unwrap() == "eager";
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 18,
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
    let values: Vec<_> = (0..1 << 18).map(|i| Scalar::new(i as u64)).collect();
    let (root, data) = b.commit(&values, &mut b.context()).unwrap();
    let t = Instant::now();
    let copies: Vec<_> = (0..16)
        .map(|_| {
            if eager {
                data.research_eager_clone()
            } else {
                data.clone()
            }
        })
        .collect();
    let clone_seconds = t.elapsed().as_secs_f64();
    let point = vec![Scalar::new(3); 18];
    let mut pc = b.context();
    b.bind_commitment(&root, &mut pc).unwrap();
    let t = Instant::now();
    let (proof, value) = b.prove_opening(copies[0].clone(), &point, &mut pc).unwrap();
    let opening = t.elapsed().as_secs_f64();
    let mut vc = b.context();
    b.bind_commitment(&root, &mut vc).unwrap();
    b.verify_opening(&root, &point, &value, &proof, &mut vc)
        .unwrap();
    println!("eager={eager} copies={} clone_seconds={clone_seconds:.9} opening_seconds={opening:.9} proof_bytes={}",copies.len(),bincode::serialized_size(&proof).unwrap());
    std::hint::black_box(copies);
}

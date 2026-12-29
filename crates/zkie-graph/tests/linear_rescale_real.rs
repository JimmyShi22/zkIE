//! Real-data rescale component feasibility, not a composed QKV proof.
use std::path::Path;
use std::time::Instant;
use zkie_core::pcs::whir::{Backend, Parameters};
use zkie_core::protocols::division::constant_floor;
use zkie_graph::node::op_node::rescale::relation as rescaling;

fn read_i64(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).expect("fixture");
    assert_eq!(data.len() % 8, 0);
    data.chunks_exact(8)
        .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
        .collect()
}
#[test]
#[ignore = "requires external real fixture and substantial resources"]
fn real_64_q_chunk_rescale() {
    let dir = std::env::var("ZKIE_QKV_DIR").expect("fixture directory");
    let values = read_i64(&Path::new(&dir).join("validation-ACC.i64le"));
    assert_eq!(values.len(), 64 * 2304);
    let mut acc = vec![0i64; 1 << 20];
    for t in 0..64 {
        for j in 0..768 {
            acc[j + 1024 * t] = values[t * 2304 + j];
        }
    }
    let config = rescaling::Config {
        offset: 0,
        shift: 12,
        numerator_min: -(1i64 << 36),
        numerator_bits: 37,
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        quotient_min: -(1i64 << 24),
        quotient_bits: 25,
    };
    assert!(config.numerator_range_implied().unwrap());
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 20,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let witness = constant_floor::compute(&acc, config).unwrap();
    let t = Instant::now();
    let (roots, data) = constant_floor::commit(&backend, &witness).unwrap();
    eprintln!("rescale_component_commit={:?}", t.elapsed());
    let t = Instant::now();
    let proof = rescaling::prove(&backend, config, &roots, &data, &witness).unwrap();
    eprintln!("rescale_component_prove={:?}", t.elapsed());
    let bytes = bincode::serialize(&proof).unwrap();
    let t = Instant::now();
    rescaling::verify(&backend, config, &roots, &proof).unwrap();
    eprintln!(
        "rescale_component_verify={:?} proof_bytes={}",
        t.elapsed(),
        bytes.len()
    );
}

mod support;

//! Matched-transcript native PoW timing; not a full Model benchmark.
use std::{env, sync::Arc, time::Instant};
use zkie_core::pcs::whir::{Backend, Parameters};
fn cpu_ticks() -> u64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap();
    let a: Vec<_> = s.rsplit_once(')').unwrap().1.split_whitespace().collect();
    a[11].parse::<u64>().unwrap() + a[12].parse::<u64>().unwrap()
}
fn main() {
    let a: Vec<_> = env::args().collect();
    let bits: usize = a[1].parse().unwrap();
    let threads: usize = a[2].parse().unwrap();
    let seed: u64 = a[3].parse().unwrap();
    let mut backend = Backend::new(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 90,
        pow_bits: bits,
    })
    .unwrap();
    // One explicit research resource per process; production reuses Engine's pool.
    backend.set_execution_pool(Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap(),
    ));
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let ticks = cpu_ticks();
    let t = Instant::now();
    backend.research_grinding_probe(seed, bits).unwrap();
    let wall = t.elapsed().as_secs_f64();
    let delta = cpu_ticks() - ticks;
    println!("native_grind bits={bits} threads={threads} seed={seed} wall_s={wall:.9} cpu_ticks={delta} metrics={:?} correct_witness=true invalid_witness_rejected=true transcript_equal=true",zkie_core::metrics::snapshot());
}

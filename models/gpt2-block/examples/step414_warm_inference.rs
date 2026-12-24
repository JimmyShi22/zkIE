//! Alternate this identical entry point between source versions for warm samples.
use std::time::Instant;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_gpt2_block::{
    model::{Block, Input},
    numeric::run,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let p = Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    };
    let model = Block::new(7, p)?;
    let c = model.commit()?;
    let x = Input(
        run(7)?
            .input
            .iter()
            .map(|r| r.iter().map(|&v| v as i64).collect())
            .collect(),
    );
    for _ in 0..2 {
        model.clear_timings();
        std::hint::black_box(model.inference(&x, &c)?);
    }
    for i in 0..3 {
        model.clear_timings();
        let t = Instant::now();
        let context = model.inference(&x, &c)?;
        let ns = t.elapsed().as_nanos();
        std::hint::black_box(context);
        let timings = model.timings();
        let node: u128 = timings
            .iter()
            .filter(|v| v.phase == "inference")
            .map(|v| v.nanos)
            .sum();
        println!(
            "sample={} total_ns={} node_ns={} node_count={}",
            i,
            ns,
            node,
            timings.iter().filter(|v| v.phase == "inference").count()
        );
    }
    model.clear_timings();
    let t = Instant::now();
    std::hint::black_box(model.request_key(&x, &c)?);
    let key = t.elapsed().as_nanos();
    model.clear_timings();
    let t = Instant::now();
    std::hint::black_box(model.compute(&x, &c)?);
    let compute = t.elapsed().as_nanos();
    println!("segments key_ns={} compute_ns={}", key, compute);
    Ok(())
}

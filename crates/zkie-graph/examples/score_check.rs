use std::{env, fs};
use zkie_graph::node::op_node::batched_matmul::{BatchedMatMul, Config};
use zkie_graph::node::op_node::linear::Range;
fn read(path: &str) -> Result<Vec<i64>, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 8 != 0 {
        return Err("invalid file length".into());
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
        .collect())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 4 {
        return Err("usage: score_check Q K expected".into());
    }
    let range = Range {
        min: -(1 << 28),
        max: (1 << 28) - 1,
    };
    let op = BatchedMatMul::new(Config {
        batches: 12,
        rows: 64,
        inner: 64,
        columns: 64,
        left_fraction_bits: 24,
        right_fraction_bits: 24,
        scale_down_bits: 3,
        left_range: range,
        right_range: range,
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
    })?;
    let actual = op.compute(&read(&args[1])?, &read(&args[2])?)?;
    let expected = read(&args[3])?;
    if actual != expected {
        return Err("independent reference mismatch".into());
    }
    println!(
        "matched={} output_fraction_bits={} accumulator_bound={}",
        actual.len(),
        op.output_fraction_bits(),
        op.accumulator_abs()
    );
    Ok(())
}

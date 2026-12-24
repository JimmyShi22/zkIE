// Emits packed graph stages for the independent integer replay.
use p3_field::PrimeField64;
use zkie_core::pcs::whir::Scalar;
use zkie_gpt2_block::model::{backend, build, values};
fn scalar(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
fn signed(x: Scalar) -> i64 {
    let n = x.as_canonical_u64();
    const P: u64 = 18446744069414584321;
    if n > P / 2 {
        (i128::from(n) - i128::from(P)) as i64
    } else {
        n as i64
    }
}
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let seed: u64 = args[0].parse().unwrap();
    let b = backend();
    let (plan, slots, stages, _) = build(&b, None);
    let mut entries = values(seed);
    if args.len() > 1 {
        assert_eq!(args.len(), 13);
        let x: Vec<i64> = args[1..].iter().map(|v| v.parse().unwrap()).collect();
        entries.insert(
            "input",
            (0..256)
                .map(|i| {
                    let row = (i >> 4) & 3;
                    let f = i & 3;
                    scalar(if row < 3 { x[row * 4 + f] } else { 0 })
                })
                .collect(),
        );
    }
    let inputs: Vec<_> = slots
        .iter()
        .map(|(n, s)| (*s, entries[n].as_slice()))
        .collect();
    let tables = plan
        .compute_from_terminals(&inputs, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    for name in [
        "input",
        "layernorm1",
        "q",
        "k",
        "v",
        "attention",
        "projection",
        "residual1",
        "layernorm2",
        "expansion",
        "gelu",
        "mlp_projection",
        "output",
    ] {
        let t = if name == "input" {
            &entries[name]
        } else {
            &tables[&stages[name]]
        };
        let cols = if name == "expansion" || name == "gelu" {
            16
        } else {
            4
        };
        print!("{name}");
        for row in 0..3 {
            for col in 0..cols {
                print!(" {}", signed(t[(row << 4) | col]));
            }
        }
        println!();
    }
}

//! Numerical comparison only; neither instance is a complete OpNode proof.
use std::{env, fs, process};
use zkie_graph::node::op_node::layer_norm::{
    reciprocal_instance::{Config, Frozen},
    reciprocal_strategy::Strategy,
    PortBudget, PortPrecision, PortPrecisions,
};
fn read(path: &str) -> Result<Vec<i64>, String> {
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() % 8 != 0 {
        return Err("i64 encoding".into());
    }
    Ok(raw
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect())
}
fn p(f: u8, w: u8, min: i64, max: i64) -> PortPrecision {
    PortPrecision {
        fraction_bits: f,
        total_bits: w,
        min,
        max,
        zero_point: 0,
        budget: PortBudget {
            reference: "experimental",
            metric: "absolute",
            aggregation: "element",
            domain: "bounded inputs",
            numerator: 1,
            denominator: 1,
            worst_case: false,
        },
    }
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 9 {
        return Err("expected low/high input, gamma, beta, reference paths".into());
    }
    for (name, paths, fx, fb, width, bmax) in [
        ("LN1", &args[1..5], 12, 12, 16, 1295268),
        ("LN2", &args[5..9], 51, 19, 58, 165794422),
    ] {
        let x = read(&paths[0])?;
        let gamma = read(&paths[1])?;
        let beta = read(&paths[2])?;
        let expected = read(&paths[3])?;
        if x.len() != 64 * 768
            || expected.len() != 64 * 768
            || gamma.len() != 768
            || beta.len() != 768
        {
            return Err("fixture shape".into());
        }
        let lim = 1i64 << (width - 1);
        let input = p(fx, width, -lim, lim - 1);
        let affine = p(12, 14, -(1 << 13), (1 << 13) - 1);
        let output = p(12, 21, -(1 << 20), (1 << 20) - 1);
        let cfg = Config {
            features: 768,
            ports: PortPrecisions {
                x: input,
                a: input,
                b: p(fb, 29, 1, bmax),
                gamma: affine,
                beta: affine,
                y: output,
            },
            normalized_fraction_bits: 12,
            normalized_total_bits: 18,
            limb_bits: 20,
            epsilon_numerator: 1,
            epsilon_denominator: 100000,
        };
        let node = Frozen::new(cfg).map_err(|e| e.to_string())?;
        for row in 0..60 {
            let out = node
                .compute_row(&x[row * 768..(row + 1) * 768], &gamma, &beta)
                .map_err(|e| format!("{name} row {row}: {e}"))?;
            if out.output != expected[row * 768..(row + 1) * 768] {
                return Err(format!("{name} row {row} mismatch"));
            }
        }
        let method = match node.strategy() {
            Strategy::Direct(_) => "direct".to_string(),
            Strategy::Split(c) => format!("split-{}", c.split_bits),
        };
        println!("{name}: 46080 real integer values match independent reference; selected {method}; {:?}",node.profile().map_err(|e|e.to_string())?);
    }
    println!("Integer Compute only; no producer binding, proof or Block acceptance.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}

//! Compare the experimental row compute against an independent saved integer reference.
use std::{env, fs, process};
use zkie_graph::node::op_node::layer_norm::reciprocal_compute::{self, Config};

fn read(path: &str) -> Result<Vec<i64>, String> {
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() % 8 != 0 {
        return Err("invalid i64 input".into());
    }
    Ok(raw
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 6 && args.len() != 7 {
        return Err(
            "usage: reciprocal_reference_check RESIDUAL GAMMA BETA REFERENCE FRACTION_BITS".into(),
        );
    }
    let x = read(&args[1])?;
    let gamma = read(&args[2])?;
    let beta = read(&args[3])?;
    let reference = read(&args[4])?;
    let fraction: u8 = args[5].parse().map_err(|_| "invalid fraction")?;
    if x.len() != 64 * 768 || reference.len() != x.len() || gamma.len() != 768 || beta.len() != 768
    {
        return Err("invalid input shape".into());
    }
    let cfg = Config {
        features: 768,
        input_fraction_bits: 51,
        reciprocal_fraction_bits: fraction,
        normalized_fraction_bits: 12,
        weight_fraction_bits: 12,
        epsilon_numerator: 1,
        epsilon_denominator: 100000,
        input_min: -(1i64 << 57),
        input_max: (1i64 << 57) - 1,
    };
    let stats = if args.len() == 7 {
        let raw = fs::read(&args[6]).map_err(|e| e.to_string())?;
        if raw.len() != 60 * 17 * 16 {
            return Err("invalid statistics fixture".into());
        }
        Some(
            raw.chunks_exact(16)
                .map(|v| i128::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };
    let mut matches = 0;
    let mut matched_stats = 0;
    for row in 0..60 {
        let out = reciprocal_compute::compute(cfg, &x[row * 768..(row + 1) * 768], &gamma, &beta)
            .map_err(|e| format!("row {row}: {e}"))?;
        if let Some(expected) = &stats {
            let stat = reciprocal_compute::limb_statistics(&out, 39 + fraction, 20)
                .map_err(|e| e.to_string())?;
            let mut values = vec![
                stat.quotient_sum,
                i128::try_from(stat.quotient_square_sum).map_err(|_| "statistics overflow")?,
            ];
            values.extend(
                stat.remainder_sums
                    .iter()
                    .map(|&x| i128::try_from(x).unwrap()),
            );
            values.extend(stat.quotient_remainder_sums.iter().copied());
            for items in &stat.remainder_product_sums {
                values.extend(items.iter().map(|&x| i128::try_from(x).unwrap()));
            }
            if values.len() != 17 || values != expected[row * 17..(row + 1) * 17] {
                return Err(format!("statistics mismatch row {row}"));
            }
            matched_stats += values.len();
        }
        for (col, (&actual, &expected)) in out
            .output
            .iter()
            .zip(&reference[row * 768..(row + 1) * 768])
            .enumerate()
        {
            if actual != expected {
                return Err(format!("mismatch row {row} column {col}"));
            }
            matches += 1;
        }
    }
    if reference[60 * 768..].iter().any(|v| *v != 0) {
        return Err("reference padding".into());
    }
    println!(
        "Q{fraction}: {matches} valid elements matched; 3072 reference padding elements are zero"
    );
    if stats.is_some() {
        println!("{matched_stats} row limb statistics matched");
    }
    println!("offline compute/reference comparison only; no proof or model acceptance");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}

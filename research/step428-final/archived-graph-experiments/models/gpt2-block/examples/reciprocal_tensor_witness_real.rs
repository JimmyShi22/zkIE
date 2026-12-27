//! Tensor host witness check; no proof, model binding or end-to-end claim closure.
use std::{env, fs, process};
use zkie_graph::node::op_node::layer_norm::{
    reciprocal_instance::{Config, Frozen},
    reciprocal_tensor_witness, PortBudget, PortPrecision, PortPrecisions,
};
fn read(path: &str) -> Result<Vec<i64>, String> {
    let b = fs::read(path).map_err(|e| e.to_string())?;
    if b.len() % 8 != 0 {
        return Err("input format".into());
    }
    Ok(b.chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect())
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 8 {
        return Err("expected shift, source, mean, gamma, beta, output, fixture prefix".into());
    }
    let shift: u8 = args[1].parse().map_err(|_| "shift")?;
    let (fx, fb, width, bmax) = match shift {
        12 => (12, 12, 16, 1295268),
        58 => (51, 19, 58, 165794422),
        _ => return Err("unsupported test fixture".into()),
    };
    let budget = PortBudget {
        reference: "experimental",
        metric: "absolute",
        aggregation: "element",
        domain: "bounded inputs",
        numerator: 1,
        denominator: 1,
        worst_case: false,
    };
    let port = |fraction_bits, total_bits, min, max| PortPrecision {
        fraction_bits,
        total_bits,
        min,
        max,
        zero_point: 0,
        budget,
    };
    let limit = 1i64 << (width - 1);
    let x = port(fx, width, -limit, limit - 1);
    let affine = port(12, 14, -(1 << 13), (1 << 13) - 1);
    let output = port(12, 21, -(1 << 20), (1 << 20) - 1);
    let cfg = Config {
        features: 768,
        ports: PortPrecisions {
            x,
            a: x,
            b: port(fb, 29, 1, bmax),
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
    let frozen = Frozen::new(cfg).map_err(|e| e.to_string())?;
    let profile = frozen.profile().map_err(|e| e.to_string())?;
    if profile.product_shift != shift {
        return Err("profile shift".into());
    }

    let source = read(&args[2])?;
    let fixture = read(&args[3])?;
    let gamma = read(&args[4])?;
    let beta = read(&args[5])?;
    let expected = read(&args[6])?;
    let tables = if shift == 12 { 17 } else { 10 };
    if source.len() != tables * 16384
        || gamma.len() != 768
        || beta.len() != 768
        || expected.len() != 64 * 768
    {
        return Err("fixture shape".into());
    }
    let mut x = vec![0i64; 64 * 768];
    for row in 0..60 {
        for k in 0..3 {
            let t = if shift == 12 { 12 + k } else { k };
            x[row * 768 + k * 256..row * 768 + (k + 1) * 256]
                .copy_from_slice(&source[t * 16384 + row * 256..t * 16384 + (row + 1) * 256]);
        }
    }
    let w = reciprocal_tensor_witness::compute(&frozen, &x, &gamma, &beta, 64, 60)
        .map_err(|e| e.to_string())?;
    if w.output[..60 * 768] != expected[..60 * 768] || w.output[60 * 768..].iter().any(|&v| v != 0)
    {
        return Err("output mismatch".into());
    }
    let limbs = profile.remainder_limbs;
    let nf = 3 + 3 * limbs;
    if fixture.len() < nf * 16384 {
        return Err("mean fixture shape".into());
    }
    for row in 0..60 {
        for k in 0..3 {
            for col in 0..256 {
                let off = row * 768 + k * 256 + col;
                if w.normalized[off] != fixture[k * 16384 + row * 256 + col] {
                    return Err("normalized mismatch".into());
                }
                for r in 0..limbs {
                    if w.remainder_limbs[r][off]
                        != fixture[(3 + 3 * r + k) * 16384 + row * 256 + col]
                    {
                        return Err("remainder mismatch".into());
                    }
                }
            }
        }
    }
    let write = |name: &str, tables: &[Vec<i64>]| -> Result<(), String> {
        let mut out = Vec::new();
        for table in tables {
            for value in table {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        fs::write(format!("{}-{name}.i64le", args[7]), out).map_err(|e| e.to_string())
    };
    let pack = |values: &[i64], chunk: usize| -> Vec<i64> {
        (0..64)
            .flat_map(|row| {
                values[row * 768 + chunk * 256..row * 768 + (chunk + 1) * 256]
                    .iter()
                    .copied()
            })
            .collect()
    };
    let broadcast = |values: &[i64]| -> Vec<i64> {
        values
            .iter()
            .flat_map(|&v| std::iter::repeat(v).take(256))
            .collect()
    };
    write("row", &w.row_terminals)?;
    let mut mean = Vec::new();
    for k in 0..3 {
        mean.push(pack(&w.normalized, k));
    }
    for r in 0..limbs {
        for k in 0..3 {
            mean.push(pack(&w.remainder_limbs[r], k));
        }
    }
    mean.push(broadcast(&w.reciprocal));
    mean.push(broadcast(&w.mean_remainder));
    for values in &w.mean_rhs {
        mean.push(broadcast(values));
    }
    for values in &w.mean_carries {
        mean.push(broadcast(values));
    }
    write("mean", &mean)?;
    let mut product = Vec::new();
    if shift == 12 {
        for k in 0..3 {
            product.push(pack(&w.normalized, k));
        }
        for r in 0..3 {
            for k in 0..3 {
                product.push(if r < limbs {
                    pack(&w.remainder_limbs[r], k)
                } else {
                    vec![0; 16384]
                });
            }
        }
        for k in 0..3 {
            product.push(pack(&x, k));
        }
        product.push(broadcast(&w.mean));
        product.push(broadcast(&w.reciprocal));
    } else {
        for k in 0..3 {
            product.push(pack(&x, k));
        }
        product.push(broadcast(&w.mean));
        let parts = w
            .split_fragments
            .as_ref()
            .ok_or("missing split fragments")?;
        for v in parts {
            for k in 0..3 {
                product.push(pack(v, k));
            }
        }
    }
    write("product", &product)?;
    write("unmasked-output", &[w.unmasked_output.clone()])?;
    let mut bad = x.clone();
    bad[60 * 768] = 1;
    if reciprocal_tensor_witness::compute(&frozen, &bad, &gamma, &beta, 64, 60).is_ok() {
        return Err("nonzero padding accepted".into());
    }
    println!("60 real rows: 46080 output and normalized/remainder elements match; four zero rows; nonzero padding rejected; host witness only");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}

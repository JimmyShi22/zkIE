//! Host witness comparison with independently generated real-data row fixtures.
use std::{env, fs, process};
use zkie_graph::node::op_node::layer_norm::{
    reciprocal_instance::{Config, Frozen},
    reciprocal_row_witness, PortBudget, PortPrecision, PortPrecisions,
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
    if args.len() != 5 {
        return Err("expected shift, source, row fixture and output".into());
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
    let expected = read(&args[3])?;
    let tables = if shift == 12 { 17 } else { 10 };
    if source.len() != tables * 16384 {
        return Err("source shape".into());
    }
    let terminals = zkie_graph::node::op_node::layer_norm::reciprocal_row_plan::build(&frozen)
        .map_err(|e| e.to_string())?
        .terminals
        .len();
    if expected.len() != terminals * 64 {
        return Err("row fixture shape".into());
    }
    let mut generated = vec![0i64; terminals * 64];
    for row in 0..60 {
        let mut x = Vec::with_capacity(768);
        for k in 0..3 {
            let t = if shift == 12 { 12 + k } else { k };
            x.extend_from_slice(&source[t * 16384 + row * 256..t * 16384 + (row + 1) * 256]);
        }
        let (_, got) =
            reciprocal_row_witness::compute(&frozen, &x, &vec![4096; 768], &vec![0; 768])
                .map_err(|e| format!("row {row}: {e}"))?;
        for i in 0..terminals {
            generated[i * 64 + row] = got[i];
            if got[i] != expected[i * 64 + row] {
                return Err(format!(
                    "row {row} terminal {i}: got {}, expected {}",
                    got[i],
                    expected[i * 64 + row]
                ));
            }
        }
    }
    let (z, got) =
        reciprocal_row_witness::compute(&frozen, &vec![0; 768], &vec![4096; 768], &vec![0; 768])
            .map_err(|e| e.to_string())?;
    if z.mean != 0 || z.reciprocal == 0 || got.len() != terminals {
        return Err("zero row".into());
    }
    for i in 0..terminals {
        for row in 60..64 {
            generated[i * 64 + row] = got[i];
        }
    }
    let mut bytes = Vec::with_capacity(generated.len() * 8);
    for value in generated {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&args[4], bytes).map_err(|e| e.to_string())?;
    println!("60 real rows matched {terminals} independently generated native row terminals; zero row computed; host witness only, no proof or model acceptance");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}

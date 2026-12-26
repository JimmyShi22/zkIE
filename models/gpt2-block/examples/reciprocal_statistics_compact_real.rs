//! Real-data component check only. All inputs are independently committed.
use std::{collections::HashMap, env, fs, process, time::Instant};
use zkie_core::pcs::whir::{Backend, Parameters};
use zkie_graph::{
    builder::Builder,
    node::op_node::layer_norm::reciprocal_statistics::{self, Config},
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
};
fn plan(limbs: usize) -> (Plan, Vec<Slot>, Slot) {
    let mut g = Builder::new();
    let slots: Vec<_> = (0..3 + 3 * limbs).map(|_| g.terminal()).collect();
    let remainder: Vec<Vec<Slot>> = (0..limbs)
        .map(|k| slots[3 + 3 * k..6 + 3 * k].to_vec())
        .collect();
    let stats = reciprocal_statistics::append_squares(
        &mut g,
        Config {
            chunks: 3,
            feature_bits: 8,
            quotient_bits: 18,
            limb_bits: 20,
            limbs,
        },
        &slots[..3],
        &remainder,
    )
    .unwrap();
    let mut root = stats[0];
    for &s in &stats[1..] {
        root = g.add_op(root, s).unwrap();
    }
    (g.finish(root, true).unwrap(), slots, root)
}
fn read(path: &str) -> Result<Vec<i64>, String> {
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() % 8 != 0 {
        return Err("fixture encoding".into());
    }
    Ok(raw
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 3 {
        return Err("expected compact fixture and limb count".into());
    }
    let limbs: usize = args[2].parse().map_err(|_| "limb count")?;
    if !(1..=3).contains(&limbs) {
        return Err("limb count".into());
    }
    let data = read(&args[1])?;
    let feature = 3 + 3 * limbs;
    if data.len() < feature * 16384 {
        return Err("fixture shape".into());
    }
    let mut expected = vec![0i64; 64];
    for row in 0..64 {
        let mut total: i128 = 0;
        for chunk in 0..3 {
            for col in 0..256 {
                let offset = row * 256 + col;
                let z = data[chunk * 16384 + offset] as i128;
                let rem: Vec<i128> = (0..limbs)
                    .map(|k| data[(3 + 3 * k + chunk) * 16384 + offset] as i128)
                    .collect();
                total += z * z;
                for &v in &rem {
                    total += z * v;
                }
                for a in 0..limbs {
                    for b in a..limbs {
                        total += rem[a] * rem[b];
                    }
                }
            }
        }
        expected[row] = i64::try_from(total).map_err(|_| "aggregate does not fit signed host")?;
    }
    let resource = zkie_engine::execution::resources::ExecutionResources::new(16)
        .map_err(|e| format!("{e:?}"))?;
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 14,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    b.set_execution_pool(resource.pool());
    let (plan, slots, root) = plan(limbs);
    let mut values = HashMap::new();
    let mut roots = HashMap::new();
    let mut opens = HashMap::new();
    for (i, slot) in slots.into_iter().enumerate() {
        let table: Vec<_> = data[i * 16384..(i + 1) * 16384]
            .iter()
            .copied()
            .map(zkie_core::protocols::range::signed)
            .collect();
        let (c, d) = b
            .commit(&table, &mut b.context())
            .map_err(|e| format!("{e:?}"))?;
        values.insert(slot, table);
        roots.insert(slot, c);
        opens.insert(slot, d);
    }
    let args: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let tables = plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let out = tables[&root].clone();
    for row in 0..64 {
        for col in 0..256 {
            if out[row * 256 + col] != zkie_core::protocols::range::signed(expected[row]) {
                return Err(format!("row {row} aggregate mismatch"));
            }
        }
    }
    let witness = Witness {
        tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: opens,
    };
    let start = Instant::now();
    let proof = plan
        .prove(&b, &roots, witness, &out, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let p = start.elapsed().as_secs_f64();
    let (verify, _, _) = self::plan(limbs);
    let start = Instant::now();
    verify
        .verify(&b, &roots, &out, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    println!(
        "60 real rows and 4 repeated component rows matched; component prove {p:.3}s verify {:.3}s",
        start.elapsed().as_secs_f64()
    );
    println!("source limbs independently committed; no range-bit binding, no Model acceptance");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}

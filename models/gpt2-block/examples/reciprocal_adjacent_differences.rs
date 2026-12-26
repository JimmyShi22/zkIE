//! Separate borrow-column component checks for the Q19 adjacent bounds.
//! Inputs, borrows and columns are not linked to a Model or to each other.
use std::{collections::HashMap, env, fs, process, time::Instant};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    node::op_node::limb_carry::{self},
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
};
fn plan() -> (Plan, Vec<Slot>, Slot) {
    let mut g = Builder::new();
    let slots: Vec<_> = (0..5).map(|_| g.terminal()).collect();
    let root =
        limb_carry::append_difference(&mut g, 20, slots[0], slots[1], slots[2], slots[3], slots[4])
            .unwrap();
    (g.finish(root, true).unwrap(), slots, root)
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 2 {
        return Err("expected fixture directory".into());
    }
    let resource = zkie_engine::execution::resources::ExecutionResources::new(16)
        .map_err(|e| format!("{e:?}"))?;
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    b.set_execution_pool(resource.pool());
    let start = Instant::now();
    let mut passed = 0;
    for stage in 0..2 {
        for col in 0..12 {
            let raw = fs::read(format!("{}/stage-{stage}-column-{col:02}.i64le", args[1]))
                .map_err(|e| e.to_string())?;
            if raw.len() != 5 * 256 * 8 {
                return Err(format!("stage {stage} col {col}: shape"));
            }
            let data: Vec<i64> = raw
                .chunks_exact(8)
                .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
                .collect();
            let (plan, slots, root) = plan();
            let mut values = HashMap::new();
            let mut roots = HashMap::new();
            let mut openings = HashMap::new();
            for (idx, slot) in slots.into_iter().enumerate() {
                let table: Vec<_> = data[idx * 256..(idx + 1) * 256]
                    .iter()
                    .copied()
                    .map(zkie_core::protocols::range::signed)
                    .collect();
                let (c, d) = b
                    .commit(&table, &mut b.context())
                    .map_err(|e| format!("{e:?}"))?;
                values.insert(slot, table);
                roots.insert(slot, c);
                openings.insert(slot, d);
            }
            let input: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
            let tables = plan
                .compute_from_terminals(&input, |p, s, phase| {
                    zkie_engine::scheduler::serial::execute_program(p, phase, s)
                        .map_err(|_| "dispatch")
                })
                .map_err(|e| e.to_string())?;
            let out = tables[&root].clone();
            if out.iter().any(|&v| v != Scalar::new(0)) {
                return Err(format!("stage {stage} col {col}: residual"));
            }
            let witness = Witness {
                tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
                openings,
            };
            let proof = plan
                .prove(&b, &roots, witness, &out, |p, s, phase| {
                    zkie_engine::scheduler::serial::execute_program(p, phase, s)
                        .map_err(|_| "dispatch")
                })
                .map_err(|e| e.to_string())?;
            let (verify, _, _) = self::plan();
            verify
                .verify(&b, &roots, &out, &proof, |p, s, phase| {
                    zkie_engine::scheduler::serial::execute_program(p, phase, s)
                        .map_err(|_| "dispatch")
                })
                .map_err(|e| e.to_string())?;
            passed += 1;
        }
    }
    println!(
        "{passed} independent borrow columns verified; 60 real rows, 196 padded lanes; {:.3}s",
        start.elapsed().as_secs_f64()
    );
    println!("input digits and borrows separately committed; no range or cross-column/source binding; not Model acceptance");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}

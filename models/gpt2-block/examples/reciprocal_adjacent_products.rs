//! Separate product-column component checks for the Q19 adjacent bounds.
//! Inputs, carries and columns are not linked to a Model or to each other.
use std::{collections::HashMap, env, fs, process, time::Instant};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    node::op_node::limb_carry::{self, ProductConfig},
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
};
fn plan(terms: usize) -> (Plan, Vec<Slot>, Slot) {
    let mut g = Builder::new();
    let slots: Vec<_> = (0..2 * terms + 3).map(|_| g.terminal()).collect();
    let root = limb_carry::append_product(
        &mut g,
        ProductConfig {
            limb_bits: 20,
            carry_bits: 30,
            terms,
        },
        &slots[..terms],
        &slots[terms..2 * terms],
        slots[2 * terms],
        slots[2 * terms + 1],
        slots[2 * terms + 2],
    )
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
    for (stage, (na, nb)) in [(2usize, 2usize), (2, 2), (4, 8), (4, 8)]
        .into_iter()
        .enumerate()
    {
        for col in 0..na + nb {
            let terms = (0..na).filter(|&i| col >= i && col - i < nb).count().max(1);
            let raw = fs::read(format!("{}/stage-{stage}-column-{col:02}.i64le", args[1]))
                .map_err(|e| e.to_string())?;
            if raw.len() != (2 * terms + 3) * 256 * 8 {
                return Err(format!("stage {stage} col {col}: shape"));
            }
            let data: Vec<i64> = raw
                .chunks_exact(8)
                .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
                .collect();
            let (plan, slots, root) = plan(terms);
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
            let (verify, _, _) = self::plan(terms);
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
        "{passed} independent product columns verified; 60 real rows, 196 padded lanes; {:.3}s",
        start.elapsed().as_secs_f64()
    );
    println!("input digits and carry columns separately committed; no range or cross-column/source binding; not Model acceptance");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}

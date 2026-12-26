//! Real-data limb-column component checks, with separately committed fixtures.
//! This does not authenticate source bits, products, carries or the Model.
use std::{collections::HashMap, env, fs, process};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    node::op_node::limb_carry::{self, Config},
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
};

fn shifts_by_column() -> Vec<Vec<u8>> {
    let mut shifts = vec![116usize];
    shifts.extend((0..3).map(|i| 59 + 20 * i));
    for i in 0..3 {
        for j in 0..3 {
            shifts.push(20 * (i + j));
        }
    }
    let mut cols = vec![Vec::new(); 12];
    for shift in shifts {
        for d in 0..3 {
            let v = shift + 20 * d;
            cols[v / 20].push((v % 20) as u8);
        }
    }
    for c in &mut cols {
        if c.is_empty() {
            c.push(0);
        }
    }
    cols
}
fn plan(shifts: &[u8]) -> (Plan, Vec<Slot>, Slot) {
    let mut g = Builder::new();
    let terms: Vec<_> = shifts.iter().map(|_| g.terminal()).collect();
    let output = g.terminal();
    let cin = g.terminal();
    let cout = g.terminal();
    let root = limb_carry::append(
        &mut g,
        &Config {
            limb_bits: 20,
            carry_bits: 30,
            term_shifts: shifts.to_vec(),
        },
        &terms,
        output,
        cin,
        cout,
    )
    .unwrap();
    let slots = terms.into_iter().chain([output, cin, cout]).collect();
    (g.finish(root, true).unwrap(), slots, root)
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 2 {
        return Err("expected variance fixture directory".into());
    }
    let resources = zkie_engine::execution::resources::ExecutionResources::new(1)
        .map_err(|e| format!("{e:?}"))?;
    let mut backend = Backend::new(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    backend.set_execution_pool(resources.pool());
    for (col, shifts) in shifts_by_column().iter().enumerate() {
        let raw =
            fs::read(format!("{}/column-{col:02}.i64le", args[1])).map_err(|e| e.to_string())?;
        if raw.len() != (shifts.len() + 3) * 256 * 8 {
            return Err(format!("column {col}: shape"));
        }
        let data: Vec<i64> = raw
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let (plan, slots, root) = plan(shifts);
        let mut values = HashMap::new();
        let mut roots = HashMap::new();
        let mut openings = HashMap::new();
        for (idx, slot) in slots.into_iter().enumerate() {
            let table: Vec<_> = data[idx * 256..(idx + 1) * 256]
                .iter()
                .copied()
                .map(zkie_core::protocols::range::signed)
                .collect();
            let (c, d) = backend
                .commit(&table, &mut backend.context())
                .map_err(|e| format!("{e:?}"))?;
            values.insert(slot, table);
            roots.insert(slot, c);
            openings.insert(slot, d);
        }
        let input: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
        let tables = plan
            .compute_from_terminals(&input, |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            })
            .map_err(|e| e.to_string())?;
        let out = tables[&root].clone();
        if out.iter().any(|&x| x != Scalar::new(0)) {
            return Err(format!("column {col}: residual"));
        }
        let witness = Witness {
            tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
            openings,
        };
        let proof = plan
            .prove(&backend, &roots, witness, &out, |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            })
            .map_err(|e| e.to_string())?;
        let (verify, _, _) = self::plan(shifts);
        verify
            .verify(&backend, &roots, &out, &proof, |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            })
            .map_err(|e| e.to_string())?;
        println!("column {col}: component verified for 60 rows, 196 padded lanes");
    }
    println!(
        "component only: source claims, ranges, products, adjacent carries and Model not bound"
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}

//! Real-data mean column component check; no link to source or range proofs.
use std::{collections::HashMap, env, fs, process};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    node::op_node::layer_norm::reciprocal_mean::{self, Config},
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
};

fn plan(col: usize) -> (Plan, Vec<(usize, Slot)>, Slot) {
    let mut g = Builder::new();
    let a = g.terminal();
    let q = if col == 2 { Some(g.terminal()) } else { None };
    let rhs = g.terminal();
    let cin = g.terminal();
    let cout = g.terminal();
    let root = reciprocal_mean::append(
        &mut g,
        Config {
            features: 768,
            limb_bits: 20,
            quotient_bits: 18,
            carry_bits: 30,
            quotient_shift_in_column: if col == 2 { Some(18) } else { None },
        },
        a,
        q,
        rhs,
        cin,
        cout,
    )
    .unwrap();
    let mut slots = vec![(0, a), (2, rhs), (3, cin), (4, cout)];
    if let Some(q) = q {
        slots.push((1, q));
    }
    (g.finish(root, true).unwrap(), slots, root)
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 2 {
        return Err("expected Q19 mean-column fixture path".into());
    }
    let raw = fs::read(&args[1]).map_err(|e| e.to_string())?;
    if raw.len() != 3 * 5 * 256 * 8 {
        return Err("fixture shape".into());
    }
    let data: Vec<i64> = raw
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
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
    for col in 0..3 {
        let (plan, slots, root) = plan(col);
        let mut values = HashMap::new();
        let mut roots = HashMap::new();
        let mut openings = HashMap::new();
        for (idx, slot) in slots {
            let offset = (col * 5 + idx) * 256;
            let table: Vec<_> = data[offset..offset + 256]
                .iter()
                .copied()
                .map(zkie_core::protocols::range::signed)
                .collect();
            let (commitment, pdata) = backend
                .commit(&table, &mut backend.context())
                .map_err(|e| format!("{e:?}"))?;
            values.insert(slot, table);
            roots.insert(slot, commitment);
            openings.insert(slot, pdata);
        }
        let args: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
        let tables = plan
            .compute_from_terminals(&args, |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            })
            .map_err(|e| e.to_string())?;
        let out = tables[&root].clone();
        if out.iter().any(|&v| v != Scalar::new(0)) {
            return Err(format!("column {col} residual"));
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
        let (verify, _, _) = self::plan(col);
        verify
            .verify(&backend, &roots, &out, &proof, |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            })
            .map_err(|e| e.to_string())?;
        println!("column {col}: component proof verified for 60 rows and 196 zero padded lanes");
    }
    println!("component only: input claims, ranges, adjacent carries and Model are not bound");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}

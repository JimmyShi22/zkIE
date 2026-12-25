#[path = "common/legacy_graph.rs"]
mod legacy_graph;
use legacy_graph::{build, GraphKind};
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::plan::runtime::Witness;
#[test]
fn small_variance_uses_lmin_and_proves() {
    let b = build(GraphKind::Scale).unwrap();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let mut vals = HashMap::new();
    for (name, slot) in &b.slots {
        let v: Vec<_> = match *name {
            "mask0" => (0..256).map(|i| Scalar::new(u64::from(i < 128))).collect(),
            "mask1" => (0..256).map(|i| Scalar::new(u64::from(i >= 128))).collect(),
            "b0" | "b1" => vec![Scalar::new(1816186 / 64); 256],
            "epsilon" => vec![Scalar::new(503); 256],
            "one" => vec![Scalar::new(1); 256],
            "lmin" => vec![Scalar::new(64); 256],
            "target" => vec![Scalar::new(1816186); 256],
            _ => vec![Scalar::new(0); 256],
        };
        vals.insert(*slot, v);
    }
    let inputs: Vec<_> = vals.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let tables = b
        .plan
        .compute_from_terminals(&inputs, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let output = tables[&b.root].clone();
    assert!(output.iter().all(|x| *x == Scalar::new(0)));
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (slot, table) in inputs {
        let (r, d) = backend.commit(table, &mut backend.context()).unwrap();
        roots.insert(slot, r);
        openings.insert(slot, d);
    }
    let witness = Witness {
        tables: tables.iter().map(|(k, v)| (*k, v.as_slice())).collect(),
        openings,
    };
    let proof = b
        .plan
        .prove(&backend, &roots, witness, &output, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    build(GraphKind::Scale)
        .unwrap()
        .plan
        .verify(&backend, &roots, &output, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
}

mod support;

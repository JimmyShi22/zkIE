mod support;
use std::collections::HashMap;
use zkie_core::pcs::whir::{Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    node::op_node::limb_carry::{self, Config},
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
};
fn plan() -> (Plan, [Slot; 5], Slot) {
    let mut g = Builder::new();
    let slots = [
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
    ];
    let cfg = Config {
        limb_bits: 20,
        carry_bits: 30,
        term_shifts: vec![4, 2],
    };
    let root = limb_carry::append(&mut g, &cfg, &slots[..2], slots[2], slots[3], slots[4]).unwrap();
    (g.finish(root, true).unwrap(), slots, root)
}
#[test]
fn signed_column_proof_and_negative_output() {
    let (plan, slots, root) = plan();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let rows = [10i64, -3, 148, 0, 0];
    let mut values = HashMap::new();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (&slot, &value) in slots.iter().zip(&rows) {
        let table = vec![zkie_core::protocols::range::signed(value); 256];
        let (c, d) = backend.commit(&table, &mut backend.context()).unwrap();
        values.insert(slot, table);
        roots.insert(slot, c);
        openings.insert(slot, d);
    }
    let args: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let tables = plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let output = tables[&root].clone();
    assert!(output.iter().all(|&v| v == Scalar::new(0)));
    let w = Witness {
        tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings,
    };
    let proof = plan
        .prove(&backend, &roots, w, &output, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let (verify, _, _) = self::plan();
    verify
        .verify(&backend, &roots, &output, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let mut bad = output.clone();
    bad[0] = Scalar::new(1);
    let (verify, _, _) = self::plan();
    assert!(verify
        .verify(&backend, &roots, &bad, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

fn product_plan() -> (Plan, [Slot; 7], Slot) {
    let mut g = Builder::new();
    let slots = [
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
    ];
    let cfg = limb_carry::ProductConfig {
        limb_bits: 4,
        carry_bits: 6,
        terms: 2,
    };
    let root = limb_carry::append_product(
        &mut g,
        cfg,
        &slots[..2],
        &slots[2..4],
        slots[4],
        slots[5],
        slots[6],
    )
    .unwrap();
    (g.finish(root, true).unwrap(), slots, root)
}
#[test]
fn limb_convolution_column_proof_and_negative() {
    let (plan, slots, root) = product_plan();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    // 3*5 + 2*4 + 0 = 7 + 16*1.
    let input = [3u64, 2, 5, 4, 7, 0, 1];
    let mut values = HashMap::new();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (&slot, &v) in slots.iter().zip(&input) {
        let table = vec![Scalar::new(v); 256];
        let (c, d) = backend.commit(&table, &mut backend.context()).unwrap();
        values.insert(slot, table);
        roots.insert(slot, c);
        openings.insert(slot, d);
    }
    let args: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let tables = plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let output = tables[&root].clone();
    assert!(output.iter().all(|&v| v == Scalar::new(0)));
    let witness = Witness {
        tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings,
    };
    let proof = plan
        .prove(&backend, &roots, witness, &output, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let (verify, _, _) = product_plan();
    verify
        .verify(&backend, &roots, &output, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let mut bad = output.clone();
    bad[0] = Scalar::new(1);
    let (verify, _, _) = product_plan();
    assert!(verify
        .verify(&backend, &roots, &bad, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

fn difference_plan() -> (Plan, [Slot; 5], Slot) {
    let mut g = Builder::new();
    let slots = [
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
    ];
    let root =
        limb_carry::append_difference(&mut g, 4, slots[0], slots[1], slots[2], slots[3], slots[4])
            .unwrap();
    (g.finish(root, true).unwrap(), slots, root)
}
#[test]
fn limb_borrow_column_proof_and_negative() {
    let (plan, slots, root) = difference_plan();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    // 0 + 16*1 = 1 + 0 + 15.
    let input = [0u64, 1, 15, 0, 1];
    let mut values = HashMap::new();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (&slot, &v) in slots.iter().zip(&input) {
        let table = vec![Scalar::new(v); 256];
        let (c, d) = backend.commit(&table, &mut backend.context()).unwrap();
        values.insert(slot, table);
        roots.insert(slot, c);
        openings.insert(slot, d);
    }
    let args: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let tables = plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let out = tables[&root].clone();
    assert!(out.iter().all(|&v| v == Scalar::new(0)));
    let witness = Witness {
        tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings,
    };
    let proof = plan
        .prove(&backend, &roots, witness, &out, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let (verify, _, _) = difference_plan();
    verify
        .verify(&backend, &roots, &out, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let mut bad = out.clone();
    bad[0] = Scalar::new(1);
    let (verify, _, _) = difference_plan();
    assert!(verify
        .verify(&backend, &roots, &bad, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

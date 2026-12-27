mod support;
use std::collections::HashMap;
use zkie_core::pcs::whir::{Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    node::op_node::layer_norm::reciprocal_mean::{self, Config},
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
};

fn plan() -> (Plan, [Slot; 5], Slot) {
    let mut g = Builder::new();
    let inputs = [
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
    ];
    let root = reciprocal_mean::append(
        &mut g,
        Config {
            features: 768,
            limb_bits: 20,
            quotient_bits: 18,
            carry_bits: 30,
            quotient_shift_in_column: Some(18),
        },
        inputs[0],
        Some(inputs[1]),
        inputs[2],
        inputs[3],
        inputs[4],
    )
    .unwrap();
    (g.finish(root, true).unwrap(), inputs, root)
}

#[test]
fn signed_mean_column_component_and_wrong_output() {
    let (plan, slots, root) = plan();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let signed = zkie_core::protocols::range::signed;
    // 7 + (-4)*2^18 - 7 - (-1)*2^20 = 0.
    let rows = [7i64, -4, 7, 0, -1];
    let mut values = HashMap::new();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (&slot, &value) in slots.iter().zip(&rows) {
        let table = vec![signed(value); 256];
        let (commitment, data) = backend.commit(&table, &mut backend.context()).unwrap();
        values.insert(slot, table);
        roots.insert(slot, commitment);
        openings.insert(slot, data);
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
    let (verify, _, _) = self::plan();
    verify
        .verify(&backend, &roots, &output, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let (verify, _, _) = self::plan();
    let mut wrong = output.clone();
    wrong[0] = Scalar::new(1);
    assert!(verify
        .verify(&backend, &roots, &wrong, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
    // The caller must additionally bind/range-check the input claims and carries.
}

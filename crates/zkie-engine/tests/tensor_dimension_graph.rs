use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::{builder::Builder, plan::execution::Slot, plan::runtime::Witness};
fn build() -> (zkie_graph::plan::runtime::Plan, Slot, Slot) {
    let mut g = Builder::new();
    let x = g.terminal();
    let broadcast = g.broadcast(x, 8, false).unwrap();
    let y = g.sum(broadcast, 9).unwrap();
    (g.finish(y, true).unwrap(), x, y)
}
#[test]
fn tensor_axis_bits_above_eight_are_proved() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 10,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let x: Vec<_> = (0..1024).map(|i| Scalar::new((i % 251) as u64)).collect();
    let (plan, input, output) = build();
    let tables = plan
        .compute_from_terminals(&[(input, &x)], |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "compute")
        })
        .unwrap();
    let expected: Vec<_> = (0..1024)
        .map(|i| x[i & !((1 << 8) | (1 << 9))] + x[(i & !(1 << 8)) | (1 << 9)])
        .collect();
    assert_eq!(tables[&output], expected);
    let (root, data) = b.commit(&x, &mut b.context()).unwrap();
    let roots = HashMap::from([(input, root)]);
    let openings = HashMap::from([(input, data)]);
    let witness = Witness {
        tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
        openings,
    };
    let proof = plan
        .prove(&b, &roots, witness, &expected, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "prove")
        })
        .unwrap();
    let bytes = proof.to_bytes().unwrap();
    let proof = zkie_graph::plan::runtime::Proof::from_bytes(&bytes).unwrap();
    let (plan, _, _) = build();
    plan.verify(&b, &roots, &expected, &proof, |p, s, phase| {
        zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "verify")
    })
    .unwrap();
    let mut wrong = expected;
    wrong[0] += Scalar::new(1);
    let (plan, _, _) = build();
    assert!(plan
        .verify(&b, &roots, &wrong, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "verify")
        })
        .is_err());
}

mod support;

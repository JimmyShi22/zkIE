mod support;
use std::collections::HashMap;
use zkie_core::{
    pcs::whir::{Parameters, Scalar},
    protocols::tensor::public,
};
use zkie_graph::{
    builder::Builder,
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
    Claim,
};
fn plan() -> (Plan, [Slot; 2], [Slot; 2]) {
    let mut g = Builder::new();
    let x = g.terminal();
    let y = g.terminal();
    let a = g.add_op(x, y).unwrap();
    let b = g.mul(x, y).unwrap();
    (g.finish_multi(vec![a, b], true).unwrap(), [x, y], [a, b])
}
#[test]
fn all_multi_output_claims_are_required_and_closed() {
    let (plan, slots, output) = plan();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let mut values = HashMap::new();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (k, &slot) in slots.iter().enumerate() {
        let table: Vec<_> = (0..256).map(|i| Scalar::new((i + k + 1) as u64)).collect();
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
    let p1: Vec<_> = (0..8).map(|i| Scalar::new((i + 3) as u64)).collect();
    let p2: Vec<_> = (0..8).map(|i| Scalar::new((i + 13) as u64)).collect();
    let mut claims: Vec<_> = output
        .iter()
        .zip([p1, p2])
        .map(|(&s, p)| {
            (
                s,
                Claim {
                    value: public::evaluate(&p, |i| tables[&s][i]).unwrap(),
                    point: p,
                },
            )
        })
        .collect();
    let p3: Vec<_> = (0..8).map(|i| Scalar::new((i + 23) as u64)).collect();
    claims.push((
        output[0],
        Claim {
            value: public::evaluate(&p3, |i| tables[&output[0]][i]).unwrap(),
            point: p3,
        },
    ));
    let mut conflicting = claims.clone();
    let mut conflict = claims[0].clone();
    conflict.1.value += Scalar::new(1);
    conflicting.push(conflict);
    let witness = Witness {
        tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings,
    };
    let proof = plan
        .prove_multi_claims(&backend, &roots, witness, &claims, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let verify = || self::plan().0;
    verify()
        .verify_multi_claims(&backend, &roots, &claims, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let encoded = proof.to_bytes().unwrap();
    let decoded = zkie_graph::plan::runtime::Proof::from_bytes(&encoded).unwrap();
    verify()
        .verify_multi_claims(&backend, &roots, &claims, &decoded, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    assert!(verify()
        .verify_multi_claims(&backend, &roots, &claims[..1], &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
    assert!(verify()
        .verify_multi_claims(&backend, &roots, &conflicting, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
    let mut wrong = claims.clone();
    wrong[1].1.value += Scalar::new(1);
    assert!(verify()
        .verify_multi_claims(&backend, &roots, &wrong, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
    let mut swapped = claims.clone();
    swapped[1].0 = Slot(9999);
    assert!(verify()
        .verify_multi_claims(&backend, &roots, &swapped, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
    let mut bad_roots = roots.clone();
    bad_roots.insert(slots[0], roots[&slots[1]].clone());
    assert!(verify()
        .verify_multi_claims(&backend, &bad_roots, &claims, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
    assert!(verify()
        .verify_claims(
            &backend,
            &roots,
            &[claims[0].1.clone()],
            &proof,
            |p, s, phase| zkie_engine::scheduler::serial::execute_program(p, phase, s)
                .map_err(|_| "dispatch")
        )
        .is_err());
}

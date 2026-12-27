use std::collections::HashMap;
use zkie_core::pcs::whir::{Parameters, Scalar};
use zkie_graph::{node::op_node::layer_norm::bounded_mean, plan::runtime::Witness};
mod support;
#[test]
fn bounded_quotient_mean_graph_roundtrip() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let plan = bounded_mean::build(3, 8).unwrap();
    let mut tables = HashMap::new();
    let mut roots = HashMap::new();
    let mut opens = HashMap::new();
    for (chunk, (&qslot, &rslot)) in plan.quotients.iter().zip(&plan.remainders).enumerate() {
        let mut q = vec![Scalar::new(0); 256];
        let mut r = q.clone();
        if chunk == 0 {
            q[0] = Scalar::new(0) - Scalar::new(1);
            r[0] = Scalar::new((1u64 << 40) - 1);
            r[1] = Scalar::new(1);
        }
        for (slot, values) in [(qslot, q), (rslot, r)] {
            let (root, data) = b.commit(&values, &mut b.context()).unwrap();
            roots.insert(slot, root);
            opens.insert(slot, data);
            tables.insert(slot, values);
        }
    }
    let d = vec![Scalar::new(1 << 40); 256];
    let (dr, dd) = b.commit(&d, &mut b.context()).unwrap();
    roots.insert(plan.divisor, dr);
    opens.insert(plan.divisor, dd);
    tables.insert(plan.divisor, d);
    let inputs: Vec<_> = tables.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let computed = plan
        .plan
        .compute_from_terminals(&inputs, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let y = computed[&plan.root].clone();
    assert!(y.iter().all(|x| *x == Scalar::new(0)));
    let witness = Witness {
        tables: computed.iter().map(|(k, v)| (*k, v.as_slice())).collect(),
        openings: opens,
    };
    let proof = plan
        .plan
        .prove(&b, &roots, witness, &y, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let bytes = proof.to_bytes().unwrap();
    let proof = zkie_graph::plan::runtime::Proof::from_bytes(&bytes).unwrap();
    bounded_mean::build(3, 8)
        .unwrap()
        .plan
        .verify(&b, &roots, &y, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let mut wrong = y.clone();
    wrong[0] += Scalar::new(1);
    assert!(bounded_mean::build(3, 8)
        .unwrap()
        .plan
        .verify(&b, &roots, &wrong, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

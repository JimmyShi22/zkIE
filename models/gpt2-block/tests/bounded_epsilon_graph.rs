use std::collections::HashMap;
use zkie_core::pcs::whir::{Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    node::op_node::layer_norm::bounded_epsilon,
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
};
mod support;
const C: u64 = 50518489208477310;
fn cfg() -> bounded_epsilon::Config {
    bounded_epsilon::Config {
        features: 768,
        epsilon_numerator: 1,
        epsilon_denominator: 100000,
        divisor_fraction_bits: 39,
        correction_fraction_bits: 20,
        output_fraction_bits: 24,
        divisor_bits: 46,
        correction_bits: 27,
        limb_bits: 24,
        constant: C,
    }
}
fn build() -> (Plan, Slot, Slot, Slot, Slot) {
    let mut g = Builder::new();
    let d = g.terminal();
    let h = g.terminal();
    let terms = bounded_epsilon::append(&mut g, d, h, cfg()).unwrap();
    let mut root = terms.guards[0];
    for &x in &terms.guards[1..] {
        root = g.add_op(root, x).unwrap();
    }
    // Exercise the computed epsilon output in this honest fixture. The test
    // does not claim this combined root enforces the components separately.
    let h_fixture = C / (1u64 << 40);
    let expected = g.public_constant(Scalar::new((h_fixture * h_fixture) >> 16));
    let delta = g.sub(terms.epsilon, expected).unwrap();
    root = g.add_op(root, delta).unwrap();
    (g.finish(root, true).unwrap(), d, h, root, terms.epsilon)
}
#[test]
fn epsilon_guards_are_checked_and_serialized() {
    assert!(cfg().validate().is_ok());
    assert!({
        let mut bad = cfg();
        bad.constant += 1;
        bad.validate().is_err()
    });
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let (plan, d, h, root, eps) = build();
    let divisor = 1u64 << 40;
    let hv = C / divisor;
    let dv = vec![Scalar::new(divisor); 256];
    let hvv = vec![Scalar::new(hv); 256];
    let (dr, dd) = b.commit(&dv, &mut b.context()).unwrap();
    let (hr, hd) = b.commit(&hvv, &mut b.context()).unwrap();
    let roots = HashMap::from([(d, dr), (h, hr)]);
    let computed = plan
        .compute_from_terminals(&[(d, &dv), (h, &hvv)], |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    assert_eq!(computed[&eps][0], Scalar::new((hv * hv) >> 16));
    let y = computed[&root].clone();
    assert!(y.iter().all(|x| *x == Scalar::new(0)));
    let w = Witness {
        tables: computed.iter().map(|(k, v)| (*k, v.as_slice())).collect(),
        openings: HashMap::from([(d, dd), (h, hd)]),
    };
    let proof = plan
        .prove(&b, &roots, w, &y, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let proof = zkie_graph::plan::runtime::Proof::from_bytes(&proof.to_bytes().unwrap()).unwrap();
    build()
        .0
        .verify(&b, &roots, &y, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let bad_h = vec![Scalar::new(hv + 1); 256];
    assert!(build()
        .0
        .compute_from_terminals(&[(d, &dv), (h, &bad_h)], |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

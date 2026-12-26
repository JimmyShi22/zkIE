use std::collections::HashMap;
use zkie_core::pcs::whir::{Parameters, Scalar};
use zkie_graph::{builder::Builder, plan::execution::Slot, plan::runtime::Witness};
fn scalar(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
fn build(upper_decrement: i64) -> (zkie_graph::plan::runtime::Plan, Slot, Slot, Slot) {
    let mut g = Builder::new();
    let n = g.terminal();
    let d = g.terminal();
    let out = g
        .wide_floor_div(
            n,
            d,
            zkie_core::protocols::division::wide_floor::Config {
                numerator_min: -(1 << 58),
                numerator_bits: 59,
                quotient_min: -(1 << 17),
                quotient_bits: 18,
                product_min: -(1 << 59),
                product_bits: 60,
                denominator_min: 1 << 30,
                denominator_max: (3 << 44) - 1 - upper_decrement,
            },
        )
        .unwrap();
    (g.finish(out, true).unwrap(), n, d, out)
}
#[test]
fn wide_floor_graph_roundtrip() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let n: Vec<_> = (0..256)
        .map(|i| scalar((i as i64 - 128) * (1i64 << 40) - 1))
        .collect();
    let d = vec![scalar(1 << 40); 256];
    let (nr, nd) = b.commit(&n, &mut b.context()).unwrap();
    let (dr, dd) = b.commit(&d, &mut b.context()).unwrap();
    let (p, ns, ds, out) = build(0);
    let tables = p
        .compute_from_terminals(&[(ns, &n), (ds, &d)], |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let y = tables[&out].clone();
    assert_eq!(y[127], scalar(-2));
    assert_eq!(y[128], scalar(-1));
    let roots = HashMap::from([(ns, nr), (ds, dr)]);
    let witness = Witness {
        tables: tables.iter().map(|(k, v)| (*k, v.as_slice())).collect(),
        openings: HashMap::from([(ns, nd), (ds, dd)]),
    };
    let proof = p
        .prove(&b, &roots, witness, &y, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let bytes = proof.to_bytes().unwrap();
    eprintln!("wide floor graph bytes={}", bytes.len());
    let proof = zkie_graph::plan::runtime::Proof::from_bytes(&bytes).unwrap();
    build(0)
        .0
        .verify(&b, &roots, &y, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    assert!(build(1)
        .0
        .verify(&b, &roots, &y, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
    let mut wrong = y;
    wrong[127] += Scalar::new(1);
    assert!(build(0)
        .0
        .verify(&b, &roots, &wrong, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

mod support;

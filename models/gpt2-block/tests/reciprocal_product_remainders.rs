mod support;
use std::collections::HashMap;
use zkie_core::{
    pcs::whir::{Parameters, Scalar},
    protocols::division::constant_floor,
};
use zkie_graph::{
    builder::Builder,
    node::op_node::rescale::reciprocal_product::{self, Config},
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
};
fn floor(g: &mut Builder, x: Slot, shift: u8, bits: u8, qbits: u8) -> Slot {
    g.floor_div_const(
        x,
        constant_floor::Config {
            offset: 0,
            shift,
            numerator_min: 0,
            numerator_bits: bits,
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
            quotient_min: 0,
            quotient_bits: qbits,
        },
    )
    .unwrap()
}
fn plan() -> (Plan, [Slot; 5], Slot) {
    let mut g = Builder::new();
    let slots = [
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
        g.terminal(),
    ];
    let parts = reciprocal_product::append(
        &mut g,
        slots[0],
        slots[1],
        Config {
            input_min: -(1i64 << 58),
            input_bits: 59,
            multiplier_max: 165794422,
            input_fraction_bits: 51,
            multiplier_fraction_bits: 19,
            output_fraction_bits: 12,
            split_bits: 32,
            output_bits: 18,
        },
    )
    .unwrap();
    let offset = g.public_constant(Scalar::new(1 << 17));
    let shifted = g.add_op(slots[2], offset).unwrap();
    let qguard = floor(&mut g, shifted, 18, 18, 1);
    let qdiff = g.sub(parts.quotient, slots[2]).unwrap();
    let qerr = g.mul(qdiff, qdiff).unwrap();
    let actual_upper = floor(&mut g, parts.remainder_low, 16, 32, 16);
    let given_upper = floor(&mut g, slots[3], 16, 32, 16);
    let base = g.public_constant(Scalar::new(1 << 16));
    let a_hi = g.mul(actual_upper, base).unwrap();
    let g_hi = g.mul(given_upper, base).unwrap();
    let a_lo = g.sub(parts.remainder_low, a_hi).unwrap();
    let g_lo = g.sub(slots[3], g_hi).unwrap();
    let low_diff = g.sub(a_lo, g_lo).unwrap();
    let low_err = g.mul(low_diff, low_diff).unwrap();
    let upper_diff = g.sub(actual_upper, given_upper).unwrap();
    let upper_err = g.mul(upper_diff, upper_diff).unwrap();
    let hguard = floor(&mut g, slots[4], 26, 26, 1);
    let hdiff = g.sub(parts.remainder_high, slots[4]).unwrap();
    let herr = g.mul(hdiff, hdiff).unwrap();
    let mut root = qerr;
    for value in [
        qguard,
        parts.multiplier_guard,
        low_err,
        upper_err,
        hguard,
        herr,
    ] {
        root = g.add_op(root, value).unwrap();
    }
    (g.finish(root, true).unwrap(), slots, root)
}
#[test]
fn product_quotient_and_both_remainders_bound() {
    let (plan, slots, root) = plan();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let xs: Vec<i64> = (0..256)
        .map(|i| (i as i64 - 128) * (1i64 << 43) + 17)
        .collect();
    let mut input = [xs.clone(), vec![1 << 19; 256], vec![], vec![], vec![]];
    for &x in &xs {
        let product = i128::from(x) * (1i128 << 19);
        let q = product.div_euclid(1i128 << 58);
        let r = product.rem_euclid(1i128 << 58);
        input[2].push(q as i64);
        input[3].push((r & ((1i128 << 32) - 1)) as i64);
        input[4].push((r >> 32) as i64);
    }
    let mut values = HashMap::new();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (&slot, source) in slots.iter().zip(&input) {
        let table: Vec<_> = source
            .iter()
            .copied()
            .map(zkie_core::protocols::range::signed)
            .collect();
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
    let (verify, _, _) = self::plan();
    verify
        .verify(&backend, &roots, &out, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let mut bad_roots = roots.clone();
    bad_roots.insert(slots[3], roots[&slots[4]].clone());
    let (verify, _, _) = self::plan();
    assert!(verify
        .verify(&backend, &bad_roots, &out, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

mod support;
use std::collections::HashMap;
use zkie_core::{
    pcs::whir::{Parameters, Scalar},
    protocols::division::constant_floor,
};
use zkie_graph::{
    builder::Builder,
    node::op_node::rescale::reciprocal_product::{self, Config},
    plan::runtime::Witness,
};
fn config() -> Config {
    Config {
        input_min: -(1i64 << 58),
        input_bits: 59,
        multiplier_max: 165794422,
        input_fraction_bits: 51,
        multiplier_fraction_bits: 19,
        output_fraction_bits: 12,
        split_bits: 32,
        output_bits: 18,
    }
}
#[test]
fn split_product_candidate_component_and_negatives() {
    let cfg = config();
    let params = cfg.validate().unwrap();
    assert_eq!(
        (params.split, params.high_shift, params.multiplier_bits),
        (32, 26, 28)
    );
    let mut g = Builder::new();
    let x = g.terminal();
    let b = g.terminal();
    let expected = g.terminal();
    let parts = reciprocal_product::append(&mut g, x, b, cfg).unwrap();
    let off = g.public_constant(Scalar::new(1 << 17));
    let shifted = g.add_op(expected, off).unwrap();
    let range = g
        .floor_div_const(
            shifted,
            constant_floor::Config {
                range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
                offset: 0,
                shift: 18,
                numerator_min: 0,
                numerator_bits: 18,
                quotient_min: 0,
                quotient_bits: 1,
            },
        )
        .unwrap();
    let diff = g.sub(parts.quotient, expected).unwrap();
    let sq = g.mul(diff, diff).unwrap();
    let temp = g.add_op(sq, range).unwrap();
    let temp = g.add_op(temp, parts.multiplier_guard).unwrap();
    // These tautologies keep the intermediate outputs in this prototype plan.
    // They do not authenticate a downstream remainder claim.
    let lo_zero = g.sub(parts.remainder_low, parts.remainder_low).unwrap();
    let hi_zero = g.sub(parts.remainder_high, parts.remainder_high).unwrap();
    let temp = g.add_op(temp, lo_zero).unwrap();
    let root = g.add_op(temp, hi_zero).unwrap();
    let plan = g.finish(root, true).unwrap();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let signed = zkie_core::protocols::range::signed;
    let xs: Vec<i64> = (0..256)
        .map(|i| ((i as i64) - 128) * (1i64 << 43) + 17)
        .collect();
    let bs = vec![1i64 << 19; 256];
    let zs: Vec<i64> = xs
        .iter()
        .map(|v| ((i128::from(*v) * i128::from(bs[0])).div_euclid(1i128 << 58)) as i64)
        .collect();
    let mut values = HashMap::new();
    let mut roots = HashMap::new();
    let mut opens = HashMap::new();
    for (slot, source) in [(x, &xs), (b, &bs), (expected, &zs)] {
        let table: Vec<_> = source.iter().copied().map(signed).collect();
        let (root, data) = backend.commit(&table, &mut backend.context()).unwrap();
        values.insert(slot, table);
        roots.insert(slot, root);
        opens.insert(slot, data);
    }
    let args: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let tables = plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    assert!(tables[&root].iter().all(|&x| x == Scalar::new(0)));
    for i in 0..256 {
        assert_eq!(tables[&parts.quotient][i], signed(zs[i]));
        let rem = (i128::from(xs[i]) * i128::from(bs[i])).rem_euclid(1i128 << 58);
        assert_eq!(
            tables[&parts.remainder_low][i],
            Scalar::new((rem & ((1i128 << 32) - 1)) as u64)
        );
        assert_eq!(
            tables[&parts.remainder_high][i],
            Scalar::new((rem >> 32) as u64)
        );
    }
    let witness = Witness {
        tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: opens,
    };
    let output = tables[&root].clone();
    let proof = plan
        .prove(&backend, &roots, witness, &output, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    // Construct an identical verifier-owned plan.
    let mut v = Builder::new();
    let vx = v.terminal();
    let vb = v.terminal();
    let ve = v.terminal();
    let pp = reciprocal_product::append(&mut v, vx, vb, cfg).unwrap();
    let off = v.public_constant(Scalar::new(1 << 17));
    let shifted = v.add_op(ve, off).unwrap();
    let range = v
        .floor_div_const(
            shifted,
            constant_floor::Config {
                range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
                offset: 0,
                shift: 18,
                numerator_min: 0,
                numerator_bits: 18,
                quotient_min: 0,
                quotient_bits: 1,
            },
        )
        .unwrap();
    let diff = v.sub(pp.quotient, ve).unwrap();
    let sq = v.mul(diff, diff).unwrap();
    let temp = v.add_op(sq, range).unwrap();
    let temp = v.add_op(temp, pp.multiplier_guard).unwrap();
    let lo_zero = v.sub(pp.remainder_low, pp.remainder_low).unwrap();
    let hi_zero = v.sub(pp.remainder_high, pp.remainder_high).unwrap();
    let temp = v.add_op(temp, lo_zero).unwrap();
    let vr = v.add_op(temp, hi_zero).unwrap();
    let verify = v.finish(vr, true).unwrap();
    verify
        .verify(&backend, &roots, &output, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    assert!(reciprocal_product::Config {
        multiplier_max: 1,
        ..cfg
    }
    .validate()
    .is_err());
    assert!(reciprocal_product::Config {
        split_bits: 58,
        ..cfg
    }
    .validate()
    .is_err());
}

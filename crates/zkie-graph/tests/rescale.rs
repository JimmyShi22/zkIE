use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_core::protocols::division::constant_floor::Config;
use zkie_graph::{
    builder::Builder,
    node::op_node::rescale::Conversion,
    numeric::bounds::Bound,
    plan::{
        execution::{Phase, Program},
        runtime::{ComputeState, State, Witness},
    },
};

fn drive<'a>(
    p: &Program<State<'a>, &'static str>,
    s: &mut State<'a>,
    phase: Phase,
) -> Result<(), &'static str> {
    for &id in p.order() {
        p.run_node(id, phase, s).map_err(|_| "dispatch")?;
    }
    Ok(())
}
fn compute(
    p: &Program<ComputeState, &'static str>,
    s: &mut ComputeState,
    phase: Phase,
) -> Result<(), &'static str> {
    for &id in p.order() {
        p.run_node(id, phase, s).map_err(|_| "dispatch")?;
    }
    Ok(())
}
fn signed(v: i64) -> Scalar {
    if v < 0 {
        Scalar::new(0) - Scalar::new(v.unsigned_abs())
    } else {
        Scalar::new(v as u64)
    }
}
fn check(from: u8, to: u8, conversion: Conversion, source: &[i64], expected: &[i64]) {
    let mut b = Builder::new();
    let x = b.terminal();
    let y = b.rescale(x, from, to, conversion).unwrap();
    assert_eq!(y, b.rescale(x, from, to, conversion).unwrap());
    if from != to {
        assert!(b.rescale(x, from, from, conversion).is_err());
    }
    let plan = b.finish(y, false).unwrap();
    let min = *source.iter().min().unwrap() as i128;
    let max = *source.iter().max().unwrap() as i128;
    let bound = plan
        .infer_numeric_bound(
            y,
            &[Bound {
                lo: min,
                hi: max,
                frac: from,
            }],
        )
        .unwrap();
    assert_eq!(bound.frac, to);
    let input: Vec<_> = (0..256).map(|i| signed(source[i % source.len()])).collect();
    let wanted: Vec<_> = (0..256)
        .map(|i| signed(expected[i % expected.len()]))
        .collect();
    let tables = plan
        .compute_from_terminals(&[(x, &input)], compute)
        .unwrap();
    assert_eq!(tables[&y], wanted);
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let (root, data) = backend.commit(&input, &mut backend.context()).unwrap();
    let roots = HashMap::from([(x, root)]);
    let witness = Witness {
        tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
        openings: HashMap::from([(x, data)]),
    };
    let proof = plan
        .clone()
        .prove(&backend, &roots, witness, &wanted, drive)
        .unwrap();
    plan.clone()
        .verify(&backend, &roots, &wanted, &proof, drive)
        .unwrap();
    let bytes = proof.to_bytes().unwrap();
    let restored = zkie_graph::plan::runtime::Proof::from_bytes(&bytes).unwrap();
    plan.clone()
        .verify(&backend, &roots, &wanted, &restored, drive)
        .unwrap();
    let mut wrong = wanted;
    wrong[0] += Scalar::new(1);
    assert!(plan
        .verify(&backend, &roots, &wrong, &proof, drive)
        .is_err());
}
#[test]
fn euclidean_floor_down_and_exact_up_prove_end_to_end() {
    let c = Config {
        offset: 0,
        shift: 4,
        numerator_min: -1024,
        numerator_bits: 11,
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        quotient_min: -64,
        quotient_bits: 7,
    };
    check(
        12,
        8,
        Conversion::FloorDown(c),
        &[-33, -16, -1, 0, 15, 16, 33],
        &[-3, -1, -1, 0, 0, 1, 2],
    );
    check(
        8,
        12,
        Conversion::ExactUp {
            shift: 4,
            min: -64,
            width: 7,
        },
        &[-33, -1, 0, 1, 33],
        &[-528, -16, 0, 16, 528],
    );
}
#[test]
fn different_source_or_conversion_is_not_reused() {
    let mut b = Builder::new();
    let x = b.terminal();
    let y = b.terminal();
    let c = Config {
        offset: 0,
        shift: 4,
        numerator_min: -1024,
        numerator_bits: 11,
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        quotient_min: -64,
        quotient_bits: 7,
    };
    let a = b.rescale(x, 12, 8, Conversion::FloorDown(c)).unwrap();
    let other_source = b.rescale(y, 12, 8, Conversion::FloorDown(c)).unwrap();
    assert_ne!(a, other_source);
    let mut different = c;
    different.numerator_min = -512;
    different.numerator_bits = 10;
    assert_ne!(
        a,
        b.rescale(x, 12, 8, Conversion::FloorDown(different))
            .unwrap()
    );
}

#[test]
fn rejects_invalid_precision_and_wrap_bounds() {
    let mut b = Builder::new();
    let x = b.terminal();
    assert!(b
        .rescale(
            x,
            8,
            12,
            Conversion::ExactUp {
                shift: 4,
                min: i64::MIN,
                width: 62
            }
        )
        .is_err());
    assert!(b
        .rescale(
            x,
            8,
            12,
            Conversion::ExactUp {
                shift: 3,
                min: -64,
                width: 7
            }
        )
        .is_err());
}

#[test]
fn shared_q12_with_two_q8_consumers_and_q12_branch() {
    let cfg = Config {
        offset: 0,
        shift: 4,
        numerator_min: -1024,
        numerator_bits: 11,
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        quotient_min: -64,
        quotient_bits: 7,
    };
    let mut b = Builder::new();
    let x = b.terminal();
    let shared = b.add_op(x, x).unwrap();
    let q8_a = b
        .rescale(shared, 12, 8, Conversion::FloorDown(cfg))
        .unwrap();
    let q8_b = b
        .rescale(shared, 12, 8, Conversion::FloorDown(cfg))
        .unwrap();
    assert_eq!(q8_a, q8_b);
    let q8_branch = b.add_op(q8_a, q8_b).unwrap();
    let q12_branch = b.add_op(shared, shared).unwrap();
    let q12_to_q8 = b
        .rescale(q12_branch, 12, 8, Conversion::FloorDown(cfg))
        .unwrap();
    let output = b.add_op(q8_branch, q12_to_q8).unwrap();
    let plan = b.finish(output, false).unwrap();
    let source: Vec<_> = (0..256).map(|i| i as i64 - 128).collect();
    let table: Vec<_> = source.iter().copied().map(signed).collect();
    let expected: Vec<_> = source
        .iter()
        .map(|x| signed(2 * (2 * x).div_euclid(16) + (4 * x).div_euclid(16)))
        .collect();
    let tables = plan
        .compute_from_terminals(&[(x, &table)], compute)
        .unwrap();
    assert_eq!(tables[&output], expected);
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let (root, opening) = backend.commit(&table, &mut backend.context()).unwrap();
    let roots = HashMap::from([(x, root)]);
    let witness = Witness {
        tables: tables
            .iter()
            .map(|(slot, values)| (*slot, values.as_slice()))
            .collect(),
        openings: HashMap::from([(x, opening)]),
    };
    let proof = plan
        .clone()
        .prove(&backend, &roots, witness, &expected, drive)
        .unwrap();
    plan.verify(&backend, &roots, &expected, &proof, drive)
        .unwrap();
}

mod support;

#[test]
fn identity_and_nearest_offset_use_the_same_rescale_node() {
    check(
        12,
        12,
        Conversion::ExactUp {
            shift: 0,
            min: -64,
            width: 7,
        },
        &[-33, -1, 0, 1, 33],
        &[-33, -1, 0, 1, 33],
    );
    let c = Conversion::checked_down(
        12,
        8,
        -64,
        7,
        zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
    )
    .unwrap();
    check(12, 8, c, &[-24, -8, 8, 24], &[-1, 0, 1, 2]);
}

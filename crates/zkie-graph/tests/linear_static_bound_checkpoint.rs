//! The uniform generic bound currently rejects this conservative candidate.
use zkie_graph::node::op_node::linear::{Config, Linear, Range};
#[test]
fn uniform_maximum_weight_check_rejects_q51_candidate() {
    let c = Config {
        rows: 64,
        input_features: 768,
        output_features: 768,
        input_fraction_bits: 39,
        weight_fraction_bits: 12,
        output_fraction_bits: 51,
        quality_budget_numerator: 1,
        quality_budget_denominator: 1,
        input: Range {
            min: -4_398_851_817_472,
            max: 4_398_851_817_472,
        },
        weight: Range {
            min: -13_587,
            max: 13_587,
        },
        bias: Range {
            min: -6_044_767_037_161_472,
            max: 6_044_767_037_161_472,
        },
    };
    assert_eq!(Linear::new(c).unwrap_err(), "linear field wrap");
}

#[test]
fn exact_static_columns_tighten_bound_and_reject_changed_parameters() {
    let c = Config {
        rows: 1,
        input_features: 4,
        output_features: 2,
        input_fraction_bits: 39,
        weight_fraction_bits: 12,
        output_fraction_bits: 51,
        quality_budget_numerator: 1,
        quality_budget_denominator: 1,
        input: Range {
            min: -4_000_000_000_000,
            max: 4_000_000_000_000,
        },
        weight: Range {
            min: -1_000_000,
            max: 1_000_000,
        },
        bias: Range { min: -10, max: 10 },
    };
    let weights = [1_000_000, 0, 0, 1_000_000, 0, 0, 0, 0];
    let bias = [1, -1];
    assert_eq!(Linear::new(c).unwrap_err(), "linear field wrap");
    let op = Linear::new_with_static_parameters(c, &weights, &bias).unwrap();
    assert_eq!(op.bounds().accumulator_abs, 4_000_000_000_000_000_000);
    assert_eq!(
        op.compute(&[1, 2, 3, 4], &weights, &bias).unwrap(),
        vec![1_000_001, 1_999_999]
    );
    let mut changed = weights;
    changed[2] = 1;
    assert_eq!(
        op.compute(&[1, 2, 3, 4], &changed, &bias).unwrap_err(),
        "linear static weight mismatch"
    );
    assert_eq!(
        op.compute(&[1, 2, 3, 4], &weights, &[2, -1]).unwrap_err(),
        "linear static bias mismatch"
    );
    assert!(Linear::new_with_static_parameters(c, &weights[..7], &bias).is_err());
    assert!(Linear::new_with_static_parameters(c, &[1_000_000; 8], &bias).is_err());
}

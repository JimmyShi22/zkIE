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

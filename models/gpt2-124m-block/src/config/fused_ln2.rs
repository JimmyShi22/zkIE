//! Explicit experimental fused-LN2 instance configuration. This candidate is
//! not the default and is not a claim of equivalence to the baseline.
use zkie_core::protocols::division::{constant_floor, wide_floor};
use zkie_graph::node::op_node::layer_norm::{bounded_epsilon, fused_relation};
pub fn candidate() -> fused_relation::Config {
    fused_relation::Config {
        chunks: 3,
        feature_bits: 8,
        token_bits: 0,
        division: wide_floor::Config {
            numerator_min: -(1 << 58),
            numerator_bits: 59,
            quotient_min: -(1 << 17),
            quotient_bits: 18,
            product_min: -(1 << 59),
            product_bits: 60,
            denominator_min: 1 << 30,
            denominator_max: (3 << 44) - 1,
        },
        epsilon: bounded_epsilon::Config {
            features: 768,
            epsilon_numerator: 1,
            epsilon_denominator: 100000,
            divisor_fraction_bits: 39,
            correction_fraction_bits: 20,
            output_fraction_bits: 24,
            divisor_bits: 46,
            correction_bits: 27,
            limb_bits: 24,
            constant: 50518489208477310,
        },
        output_floor: constant_floor::Config {
            shift: 12,
            numerator_min: -(1 << 31),
            numerator_bits: 32,
            quotient_min: -(1 << 19),
            quotient_bits: 20,
        },
        input_fraction_bits: 51,
        normalized_fraction_bits: 12,
        weight_fraction_bits: 12,
        weight_bits: 14,
        output_bits: 21,
        mean_bits: 58,
        normalization_tolerance: 1 << 23,
    }
}

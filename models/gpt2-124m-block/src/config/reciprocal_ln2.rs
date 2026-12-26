//! Experimental reciprocal-LayerNorm candidate; not the default model path.
use zkie_graph::node::op_node::layer_norm::{
    reciprocal_instance, PortBudget, PortPrecision, PortPrecisions,
};
pub fn candidate() -> reciprocal_instance::Config {
    let budget = PortBudget {
        reference: "experimental",
        metric: "absolute",
        aggregation: "element",
        domain: "bounded inputs",
        numerator: 1,
        denominator: 1,
        worst_case: false,
    };
    let port = |fraction_bits, total_bits, min, max| PortPrecision {
        fraction_bits,
        total_bits,
        min,
        max,
        zero_point: 0,
        budget,
    };
    let x = port(51, 58, -(1i64 << 57), (1i64 << 57) - 1);
    let affine = port(12, 22, -(1i64 << 20), (1i64 << 20) - 1);
    reciprocal_instance::Config {
        features: 768,
        ports: PortPrecisions {
            x,
            a: x,
            b: port(19, 29, 1, 165794422),
            gamma: affine,
            beta: affine,
            y: affine,
        },
        normalized_fraction_bits: 12,
        normalized_total_bits: 18,
        limb_bits: 20,
        epsilon_numerator: 1,
        epsilon_denominator: 100000,
    }
}

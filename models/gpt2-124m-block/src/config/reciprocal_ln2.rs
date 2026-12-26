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
    let affine = port(12, 14, -(1i64 << 13), (1i64 << 13) - 1);
    let output = port(12, 21, -(1i64 << 20), (1i64 << 20) - 1);
    reciprocal_instance::Config {
        features: 768,
        ports: PortPrecisions {
            x,
            a: x,
            b: port(19, 29, 1, 165794422),
            gamma: affine,
            beta: affine,
            y: output,
        },
        normalized_fraction_bits: 12,
        normalized_total_bits: 18,
        limb_bits: 20,
        epsilon_numerator: 1,
        epsilon_denominator: 100000,
    }
}
/// The same tensor operator instantiated for the original Q12 input.
pub fn ln1_candidate() -> reciprocal_instance::Config {
    let mut c = candidate();
    let x = PortPrecision {
        fraction_bits: 12,
        total_bits: 16,
        min: -(1i64 << 15),
        max: (1i64 << 15) - 1,
        ..c.ports.x
    };
    c.ports.x = x;
    c.ports.a = x;
    c.ports.b = PortPrecision {
        fraction_bits: 12,
        total_bits: 29,
        min: 1,
        max: 1295268,
        ..c.ports.b
    };
    c
}

//! GPT-2 parameter adapter for the reusable LayerNorm relation.
use crate::Config;
pub use zkie_graph::node::op_node::layer_norm::{Built, Kind, Layout};
use zkie_graph::numeric::contract::CompiledSpec;
pub fn op(
    layout: Layout,
    config: Config,
) -> Result<zkie_graph::node::op_node::layer_norm::LayerNorm, &'static str> {
    let floor = crate::config::floor_config(config)?;
    let mean = zkie_core::protocols::division::constant_divisor::Config {
        divisor: 768,
        numerator_min: -(1i64 << 43),
        numerator_bits: 44,
        quotient_min: -(1i64 << 23),
        quotient_bits: 24,
    };
    zkie_graph::node::op_node::layer_norm::LayerNorm::new(
        layout,
        zkie_graph::node::op_node::layer_norm::Config {
            ports: {
                use zkie_graph::node::op_node::layer_norm::{
                    PortBudget, PortPrecision, PortPrecisions,
                };
                let budget = PortBudget {
                    reference: "fixed-point design",
                    metric: "absolute",
                    aggregation: "element",
                    domain: "bounded inputs",
                    numerator: 1,
                    denominator: 1,
                    worst_case: false,
                };
                let w = 4096i64 << (config.fg - 8);
                let input = PortPrecision {
                    fraction_bits: config.fx as u8,
                    total_bits: crate::config::input_width(config),
                    min: crate::config::input_min(config),
                    max: -crate::config::input_min(config) - 1,
                    zero_point: 0,
                    budget,
                };
                let beta = PortPrecision {
                    fraction_bits: config.fy as u8,
                    total_bits: 62,
                    min: -w,
                    max: w,
                    zero_point: 0,
                    budget,
                };
                PortPrecisions {
                    x: input,
                    a: input,
                    b: PortPrecision {
                        fraction_bits: config.fb as u8,
                        total_bits: 62,
                        min: 0,
                        max: (1i64 << crate::config::b_width(config)) - 1,
                        zero_point: 0,
                        budget,
                    },
                    gamma: PortPrecision {
                        fraction_bits: config.fg as u8,
                        ..beta
                    },
                    beta,
                    y: PortPrecision {
                        fraction_bits: config.fy as u8,
                        total_bits: 62,
                        min: -crate::config::output_limit(config),
                        max: crate::config::output_limit(config),
                        zero_point: 0,
                        budget,
                    },
                }
            },
            floor,
            mean,
            epsilon: config.epsilon,
            target: config.target,
            l_min: config.l_min,
        },
    )
}
pub fn build(
    layout: Layout,
    kind: Kind,
    config: Config,
    spec: Option<&CompiledSpec>,
) -> Result<Built, &'static str> {
    op(layout, config)?.plan(kind, spec)
}

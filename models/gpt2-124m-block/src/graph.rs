//! GPT-2 parameter adapter for the reusable tensor LayerNorm relation.
use crate::Config;
pub use zkie_graph::node::op_node::layer_norm::{Built, Kind, Layout};
use zkie_graph::numeric::contract::CompiledSpec;
pub fn op(
    layout: Layout,
    config: Config,
) -> Result<zkie_graph::node::op_node::layer_norm::TensorLayerNorm, &'static str> {
    let floor = crate::config::floor_config(config)?;
    let mean = zkie_core::protocols::constant_divisor::Config {
        divisor: 768,
        numerator_min: -(1i64 << 43),
        numerator_bits: 44,
        quotient_min: -(1i64 << 23),
        quotient_bits: 24,
    };
    zkie_graph::node::op_node::layer_norm::TensorLayerNorm::new(
        layout,
        zkie_graph::node::op_node::layer_norm::Config {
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

//! GPT-2 parameter adapter for the reusable LayerNorm relation.
use crate::Config;
pub use zkie_graph::node::op_node::layer_norm::{Built, Kind, Layout};
use zkie_graph::numeric::contract::CompiledSpec;
pub fn op(
    layout: Layout,
    config: Config,
) -> Result<zkie_graph::node::op_node::layer_norm::LayerNorm, &'static str> {
    let features = layout
        .chunks
        .checked_mul(layout.features_per_chunk)
        .ok_or("feature shape")?;
    crate::config::validate_layer_norm(config, features)?;
    let floor = crate::config::floor_config(config)?;
    let mean = zkie_core::protocols::division::constant_divisor::Config {
        divisor: u32::try_from(features).map_err(|_| "mean divisor")?,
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
            sqrt_bits: config.sqrt_bits,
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
pub(crate) fn op_with_input_mode(
    layout: Layout,
    config: Config,
    virtual_inputs: bool,
) -> Result<zkie_graph::node::op_node::layer_norm::LayerNorm, &'static str> {
    let op = op(layout, config)?;
    Ok(if virtual_inputs {
        op.with_virtual_inputs()
    } else {
        op
    })
}
pub(crate) fn build_with_input_mode(
    layout: Layout,
    kind: Kind,
    config: Config,
    spec: Option<&CompiledSpec>,
    virtual_inputs: bool,
) -> Result<Built, &'static str> {
    op_with_input_mode(layout, config, virtual_inputs)?.plan(kind, spec)
}

/// Named tensor identities in the composed LN and fused projection graph.
pub struct QkvTopology {
    pub graph: zkie_graph::Graph,
    pub output: zkie_graph::NodeId,
    pub linear: zkie_graph::NodeId,
    pub hidden: zkie_graph::NodeId,
    pub ln: zkie_graph::NodeId,
    pub x: zkie_graph::NodeId,
    pub gamma: zkie_graph::NodeId,
    pub beta: zkie_graph::NodeId,
    pub a: zkie_graph::NodeId,
    pub b: zkie_graph::NodeId,
    pub weight: zkie_graph::NodeId,
    pub bias: zkie_graph::NodeId,
}
/// Canonical reverse-claim graph for the composed LN and fused projection.
pub fn qkv_topology() -> Result<QkvTopology, &'static str> {
    use zkie_graph::port::{ComputeRole, NumericBinding};
    use zkie_graph::{Direction, Edge, EdgeKind, Graph, NodeId, NodeKind, Port};
    fn claim(
        g: &mut Graph,
        from: NodeId,
        to: NodeId,
        op: NodeId,
        data: NodeId,
        role: ComputeRole,
    ) -> Result<(), &'static str> {
        let a = g
            .add_port(Port {
                node: from,
                kind: EdgeKind::Claim,
                direction: Direction::Output,
            })
            .map_err(|_| "qkv port")?;
        let b = g
            .add_port(Port {
                node: to,
                kind: EdgeKind::Claim,
                direction: Direction::Input,
            })
            .map_err(|_| "qkv port")?;
        g.add_edge(Edge {
            from: a,
            to: b,
            kind: EdgeKind::Claim,
        })
        .map_err(|_| "qkv edge")?;
        let op_port = if from == op {
            a
        } else if to == op {
            b
        } else {
            return Err("qkv operator");
        };
        g.add_numeric_binding(NumericBinding {
            op_port,
            data,
            role,
        })
        .map_err(|_| "qkv binding")
    }
    let mut g = Graph::default();
    let output = g.add_node(NodeKind::Data);
    let linear = g.add_node(NodeKind::Op);
    let hidden = g.add_node(NodeKind::Data);
    let ln = g.add_node(NodeKind::Op);
    let x = g.add_node(NodeKind::Data);
    let gamma = g.add_node(NodeKind::Data);
    let beta = g.add_node(NodeKind::Data);
    let a = g.add_node(NodeKind::Data);
    let b = g.add_node(NodeKind::Data);
    let weight = g.add_node(NodeKind::Data);
    let bias = g.add_node(NodeKind::Data);
    claim(&mut g, output, linear, linear, output, ComputeRole::Write)?;
    claim(&mut g, linear, hidden, linear, hidden, ComputeRole::Read)?;
    claim(&mut g, hidden, ln, ln, hidden, ComputeRole::Write)?;
    for data in [x, gamma, beta] {
        claim(&mut g, ln, data, ln, data, ComputeRole::Read)?;
    }
    for data in [a, b] {
        claim(&mut g, ln, data, ln, data, ComputeRole::Read)?;
    }
    for data in [weight, bias] {
        claim(&mut g, linear, data, linear, data, ComputeRole::Read)?;
    }
    let source = g
        .add_port(Port {
            node: linear,
            kind: EdgeKind::Transcript,
            direction: Direction::Output,
        })
        .map_err(|_| "qkv transcript")?;
    let target = g
        .add_port(Port {
            node: ln,
            kind: EdgeKind::Transcript,
            direction: Direction::Input,
        })
        .map_err(|_| "qkv transcript")?;
    g.add_edge(Edge {
        from: source,
        to: target,
        kind: EdgeKind::Transcript,
    })
    .map_err(|_| "qkv transcript")?;
    Ok(QkvTopology {
        graph: g,
        output,
        linear,
        hidden,
        ln,
        x,
        gamma,
        beta,
        a,
        b,
        weight,
        bias,
    })
}

pub(crate) mod causal_softmax;

pub mod attention_score;
pub mod layer_norm;
pub(crate) mod ln2;
pub mod qkv;

pub(crate) mod attention_value;

pub(crate) mod output_projection;
pub(crate) mod residual;

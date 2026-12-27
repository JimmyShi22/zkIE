//! Fused QKV graph specification and static bindings.
use crate::config::{BACKEND_VARIABLES, INPUT_CHUNK_BITS};
use crate::{config, graph};
use zkie_core::pcs::whir::Commitment;
use zkie_graph::node::op_node::linear::Linear;
use zkie_graph::numeric::contract::ProofDagId;
#[allow(clippy::too_many_arguments)]
pub(crate) fn compiled_spec(
    linear: &Linear,
    tokens: usize,
    weight_digest: [u8; 32],
    security_bits: usize,
    pow_bits: usize,
    ln_dag: ProofDagId,
    weights: &[Commitment],
    bias: &[Commitment],
) -> Result<zkie_graph::numeric::contract::CompiledSpec, &'static str> {
    use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
    use zkie_graph::numeric::contract::{
        CompiledSpec, Conversion, DataSource, DataSpec, ErrorBudget, NumericPort, Rounding,
    };
    use zkie_graph::port::ComputeRole;
    use zkie_graph::{EdgeKind, NodeId};

    let topology = graph::qkv_topology()?;
    let graph = &topology.graph;
    let cfg = linear.config();
    let ln_cfg = config::q12_config();
    let ln_parameter_limit = 4096i64 << (ln_cfg.fg - 8);
    let b_limit = (1i64 << config::b_width(ln_cfg)) - 1;
    let output_limit =
        i64::try_from(linear.bounds().output_abs).map_err(|_| "linear output range")?;
    let node_shape = |node: NodeId| -> Result<(Vec<u64>, u8, i64, i64), &'static str> {
        let tokens = tokens as u64;
        let value = if node == topology.output {
            (
                vec![tokens, cfg.output_features as u64],
                cfg.output_fraction_bits,
                -output_limit,
                output_limit,
            )
        } else if node == topology.hidden {
            (
                vec![tokens, cfg.input_features as u64],
                cfg.input_fraction_bits,
                cfg.input.min,
                cfg.input.max,
            )
        } else if node == topology.x || node == topology.a {
            (
                vec![tokens, if node == topology.x { 768 } else { 1 }],
                ln_cfg.fx as u8,
                config::input_min(ln_cfg),
                -config::input_min(ln_cfg) - 1,
            )
        } else if node == topology.b {
            (vec![tokens, 1], ln_cfg.fb as u8, 0, b_limit)
        } else if node == topology.gamma {
            (
                vec![768],
                ln_cfg.fg as u8,
                -ln_parameter_limit,
                ln_parameter_limit,
            )
        } else if node == topology.beta {
            (
                vec![768],
                ln_cfg.fy as u8,
                -ln_parameter_limit,
                ln_parameter_limit,
            )
        } else if node == topology.weight {
            (
                vec![cfg.input_features as u64, cfg.output_features as u64],
                cfg.weight_fraction_bits,
                cfg.weight.min,
                cfg.weight.max,
            )
        } else if node == topology.bias {
            (
                vec![cfg.output_features as u64],
                cfg.output_fraction_bits,
                cfg.bias.min,
                cfg.bias.max,
            )
        } else {
            return Err("unknown qkv tensor");
        };
        Ok(value)
    };
    let width = |lo: i64, hi: i64, fraction: u8| -> Result<u8, &'static str> {
        (fraction.saturating_add(1)..=63)
            .find(|bits| {
                let limit = 1i128 << (bits - 1);
                i128::from(lo) >= -limit && i128::from(hi) < limit
            })
            .ok_or("qkv numeric width")
    };
    let mut data_nodes = Vec::new();
    for node in [
        topology.output,
        topology.hidden,
        topology.x,
        topology.gamma,
        topology.beta,
        topology.a,
        topology.b,
        topology.weight,
        topology.bias,
    ] {
        let (shape, fraction_bits, min, max) = node_shape(node)?;
        let source = if node == topology.output || node == topology.hidden {
            let producer_port = graph
                .numeric_bindings()
                .find(|binding| binding.data == node && binding.role == ComputeRole::Write)
                .ok_or("qkv producer")?
                .op_port
                .0 as u64;
            DataSource::Virtual { producer_port }
        } else if [
            topology.gamma,
            topology.beta,
            topology.weight,
            topology.bias,
        ]
        .contains(&node)
        {
            DataSource::Static
        } else {
            DataSource::Dynamic
        };
        data_nodes.push(DataSpec {
            node: node.0 as u64,
            source,
            valid_shape: shape.clone(),
            shape,
            encoding: "row-major-fixed-tensor-v1".into(),
            total_bits: width(min, max, fraction_bits)?,
            fraction_bits,
            zero_point: 0,
            min,
            max,
            rounding: Rounding::Exact,
        });
    }
    let mut ports = Vec::new();
    for edge in graph.edges().filter(|edge| edge.kind == EdgeKind::Claim) {
        let binding = graph
            .numeric_bindings()
            .find(|binding| binding.op_port == edge.from || binding.op_port == edge.to)
            .ok_or("qkv numeric binding")?;
        let data = data_nodes
            .iter()
            .find(|data| data.node == binding.data.0 as u64)
            .ok_or("qkv numeric data")?;
        for id in [edge.from, edge.to] {
            let port = graph.port(id).ok_or("qkv port")?;
            ports.push(NumericPort {
                node: port.node.0 as u64,
                port: id.0 as u64,
                shape: data.shape.clone(),
                valid_shape: data.valid_shape.clone(),
                encoding: data.encoding.clone(),
                min: data.min,
                max: data.max,
                total_bits: data.total_bits,
                fraction_bits: data.fraction_bits,
                zero_point: 0,
                rounding: Rounding::Exact,
                conversion: Conversion::Identity,
                budget: ErrorBudget {
                    reference: "native GPT-2 FP32".into(),
                    metric: "absolute error".into(),
                    aggregation: "element".into(),
                    domain: "instance design target; sample validation is not a universal bound"
                        .into(),
                    numerator: if binding.data == topology.output {
                        cfg.quality_budget_numerator
                    } else {
                        1
                    },
                    denominator: if binding.data == topology.output {
                        cfg.quality_budget_denominator
                    } else {
                        1
                    },
                    worst_case: false,
                },
                evidence: "instance configuration and deterministic relation".into(),
            });
        }
    }
    let parameters = vec![
        ("rows".into(), Parameter::Unsigned(cfg.rows as u64)),
        (
            "inputs".into(),
            Parameter::Unsigned(cfg.input_features as u64),
        ),
        (
            "outputs".into(),
            Parameter::Unsigned(cfg.output_features as u64),
        ),
        (
            "input_fraction".into(),
            Parameter::Unsigned(cfg.input_fraction_bits as u64),
        ),
        (
            "weight_fraction".into(),
            Parameter::Unsigned(cfg.weight_fraction_bits as u64),
        ),
        (
            "output_fraction".into(),
            Parameter::Unsigned(cfg.output_fraction_bits as u64),
        ),
        ("input_min".into(), Parameter::Signed(cfg.input.min)),
        ("input_max".into(), Parameter::Signed(cfg.input.max)),
        ("weight_min".into(), Parameter::Signed(cfg.weight.min)),
        ("weight_max".into(), Parameter::Signed(cfg.weight.max)),
        ("bias_min".into(), Parameter::Signed(cfg.bias.min)),
        ("bias_max".into(), Parameter::Signed(cfg.bias.max)),
        (
            "quality_num".into(),
            Parameter::Unsigned(cfg.quality_budget_numerator),
        ),
        (
            "quality_den".into(),
            Parameter::Unsigned(cfg.quality_budget_denominator),
        ),
        (
            "rescale_shift".into(),
            Parameter::Unsigned(linear.bounds().right_shift as u64),
        ),
        (
            "input_chunk_bits".into(),
            Parameter::Unsigned(INPUT_CHUNK_BITS as u64),
        ),
        (
            "backend_variables".into(),
            Parameter::Unsigned(BACKEND_VARIABLES as u64),
        ),
    ];
    let node_configs = FrozenNodeConfigs::compile(vec![
        NodeConfig {
            instance: topology.ln.0 as u64,
            relation: "layer-norm-q12".into(),
            parameters: vec![("rows".into(), Parameter::Unsigned(tokens as u64))],
        },
        NodeConfig {
            instance: topology.linear.0 as u64,
            relation: "tensor-linear-floor".into(),
            parameters,
        },
    ])
    .map_err(|_| "qkv frozen nodes")?;
    let mut model = b"gpt2-ln-fused-qkv-v3-native-bias".to_vec();
    model.extend(ln_dag.0);
    model.extend(weight_digest);
    model.extend((security_bits as u64).to_le_bytes());
    model.extend((pow_bits as u64).to_le_bytes());
    let mut spec = CompiledSpec {
        shape_authority: None,
        approved_graph: graph.canonical_topology(),
        model,
        relation_versions: b"layernorm-native-v1;linear-matrix-native-bias-v2".to_vec(),
        static_commitments: bincode::serialize(&(weights, bias)).map_err(|_| "qkv roots")?,
        rules: if cfg.output_fraction_bits == 24 {
            b"row-major;qkv-concatenated;weight-rne;bias-rne;natural-output-v1".to_vec()
        } else {
            b"row-major;qkv-concatenated;weight-rne;bias-rne;rescale-floor".to_vec()
        },
        node_configs,
        data_nodes,
        ports,
    };
    graph
        .freeze_data_shapes(&mut spec)
        .map_err(|_| "qkv numeric ports")?;
    Ok(spec)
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

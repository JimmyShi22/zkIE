//! Scaled attention-score graph and frozen specification.
use zkie_graph::node::op_node::batched_matmul::Config as MatConfig;
use zkie_graph::numeric::contract::ProofDagId;

pub(crate) fn score_dag(
    spec: zkie_graph::numeric::contract::CompiledSpec,
    cfg: MatConfig,
) -> Result<ProofDagId, &'static str> {
    let (_, spec, _) = score_graph(spec, cfg)?;
    spec.id().map_err(|_| "score dag")
}
pub(crate) fn score_graph(
    mut spec: zkie_graph::numeric::contract::CompiledSpec,
    cfg: MatConfig,
) -> Result<
    (
        zkie_graph::Graph,
        zkie_graph::numeric::contract::CompiledSpec,
        zkie_graph::NodeId,
    ),
    &'static str,
> {
    use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
    use zkie_graph::numeric::contract::{DataSource, DataSpec, Rounding};
    use zkie_graph::port::{ComputeRole, NumericBinding};
    use zkie_graph::{Direction, Edge, EdgeKind, NodeKind, Port};
    let topology = crate::graph::qkv_topology()?;
    let mut graph = topology.graph;
    let score = graph.add_node(NodeKind::Data);
    let op = graph.add_node(NodeKind::Op);
    let score_data = graph
        .add_port(Port {
            node: score,
            kind: EdgeKind::Claim,
            direction: Direction::Output,
        })
        .map_err(|_| "score port")?;
    let score_op = graph
        .add_port(Port {
            node: op,
            kind: EdgeKind::Claim,
            direction: Direction::Input,
        })
        .map_err(|_| "score port")?;
    graph
        .add_edge(Edge {
            from: score_data,
            to: score_op,
            kind: EdgeKind::Claim,
        })
        .map_err(|_| "score edge")?;
    graph
        .add_numeric_binding(NumericBinding {
            op_port: score_op,
            data: score,
            role: ComputeRole::Write,
        })
        .map_err(|_| "score binding")?;
    let template = spec
        .ports
        .iter()
        .find(|p| p.node == topology.output.0 as u64)
        .ok_or("qkv output port")?
        .clone();
    let accumulator =
        zkie_graph::node::op_node::batched_matmul::BatchedMatMul::new(cfg)?.accumulator_abs();
    let bound = i64::try_from(
        (accumulator as u128)
            .checked_next_power_of_two()
            .ok_or("score bound")?,
    )
    .map_err(|_| "score bound")?;
    let score_bits = (bound as u64).ilog2() as u8 + 2;
    let width = cfg.left_range.min.unsigned_abs().ilog2() as u8 + 1;
    let shape = vec![cfg.batches as u64, cfg.rows as u64, cfg.columns as u64];
    let score_spec = DataSpec {
        node: score.0 as u64,
        source: DataSource::Virtual {
            producer_port: score_op.0 as u64,
        },
        shape: shape.clone(),
        valid_shape: shape.clone(),
        encoding: "head-row-column-q51-v1".into(),
        total_bits: score_bits,
        fraction_bits: 51,
        zero_point: 0,
        min: -bound,
        max: bound,
        rounding: Rounding::Exact,
    };
    spec.data_nodes.push(score_spec);
    for (node, port) in [(score, score_data), (op, score_op)] {
        let mut p = template.clone();
        p.node = node.0 as u64;
        p.port = port.0 as u64;
        p.shape = shape.clone();
        p.valid_shape = shape.clone();
        p.encoding = "head-row-column-q51-v1".into();
        p.total_bits = score_bits;
        p.fraction_bits = 51;
        p.min = -bound;
        p.max = bound;
        p.rounding = Rounding::Exact;
        p.evidence = "authenticated operand ranges and exact matrix relation".into();
        spec.ports.push(p);
    }
    for _ in 0..2 {
        let a = graph
            .add_port(Port {
                node: op,
                kind: EdgeKind::Claim,
                direction: Direction::Output,
            })
            .map_err(|_| "score port")?;
        let b = graph
            .add_port(Port {
                node: topology.output,
                kind: EdgeKind::Claim,
                direction: Direction::Input,
            })
            .map_err(|_| "score port")?;
        graph
            .add_edge(Edge {
                from: a,
                to: b,
                kind: EdgeKind::Claim,
            })
            .map_err(|_| "score edge")?;
        graph
            .add_numeric_binding(NumericBinding {
                op_port: a,
                data: topology.output,
                role: ComputeRole::Read,
            })
            .map_err(|_| "score binding")?;
        for (node, port) in [(op, a), (topology.output, b)] {
            let mut p = template.clone();
            p.node = node.0 as u64;
            p.port = port.0 as u64;
            spec.ports.push(p);
        }
    }
    let a = graph
        .add_port(Port {
            node: op,
            kind: EdgeKind::Transcript,
            direction: Direction::Output,
        })
        .map_err(|_| "score transcript")?;
    let b = graph
        .add_port(Port {
            node: topology.linear,
            kind: EdgeKind::Transcript,
            direction: Direction::Input,
        })
        .map_err(|_| "score transcript")?;
    graph
        .add_edge(Edge {
            from: a,
            to: b,
            kind: EdgeKind::Transcript,
        })
        .map_err(|_| "score transcript")?;
    let mut nodes = spec.node_configs.nodes().to_vec();
    nodes.push(NodeConfig {
        instance: op.0 as u64,
        relation: "tensor-batched-einsum-direct-v2".into(),
        parameters: vec![
            ("heads".into(), Parameter::Unsigned(cfg.batches as u64)),
            (
                "padded_heads".into(),
                Parameter::Unsigned(cfg.batches.next_power_of_two() as u64),
            ),
            (
                "tensor_variables".into(),
                Parameter::Unsigned(
                    (cfg.batches.next_power_of_two() * cfg.rows * cfg.columns).trailing_zeros()
                        as u64,
                ),
            ),
            ("view_source_chunks".into(), Parameter::Unsigned(3)),
            ("rows".into(), Parameter::Unsigned(cfg.rows as u64)),
            ("inner".into(), Parameter::Unsigned(cfg.inner as u64)),
            ("columns".into(), Parameter::Unsigned(cfg.columns as u64)),
            (
                "left_fraction".into(),
                Parameter::Unsigned(cfg.left_fraction_bits as u64),
            ),
            (
                "right_fraction".into(),
                Parameter::Unsigned(cfg.right_fraction_bits as u64),
            ),
            (
                "scale_down_bits".into(),
                Parameter::Unsigned(cfg.scale_down_bits as u64),
            ),
            ("left_min".into(), Parameter::Signed(cfg.left_range.min)),
            ("left_max".into(), Parameter::Signed(cfg.left_range.max)),
            ("right_min".into(), Parameter::Signed(cfg.right_range.min)),
            ("right_max".into(), Parameter::Signed(cfg.right_range.max)),
            ("q_offset".into(), Parameter::Unsigned(0)),
            ("k_offset".into(), Parameter::Unsigned(768)),
            ("fused_width".into(), Parameter::Unsigned(2304)),
            ("output_chunk_columns".into(), Parameter::Unsigned(1024)),
            ("range_width".into(), Parameter::Unsigned(width as u64)),
        ],
    });
    spec.node_configs = FrozenNodeConfigs::compile(nodes).map_err(|_| "score config")?;
    spec.approved_graph = graph.canonical_topology();
    spec.model
        .extend(b";attention-score-tensor-v4-natural-range");
    spec.relation_versions.extend(
        b";tensor-einsum-virtual-score-v3-natural-range;batch-range-virtual-v2;direct-linear-v1;claim-merge-v1",
    );
    spec.rules
        .extend(b";qk-tensor-view;score-q48-scale-q51;direct-qkv");
    graph
        .freeze_data_shapes(&mut spec)
        .map_err(|_| "score numeric ports")?;
    Ok((graph, spec, score))
}

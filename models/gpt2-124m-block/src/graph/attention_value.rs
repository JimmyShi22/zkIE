//! Frozen model composition for the tensor attention-value relation.
use super::builder::{dataspec, link, numerics};
use zkie_core::pcs::whir::Commitment;
use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
use zkie_graph::node::op_node::attention_value::Config;
use zkie_graph::numeric::contract::{CompiledSpec, DataSource, ProofDagId};
use zkie_graph::port::ComputeRole;
use zkie_graph::{Graph, NodeId, NodeKind};

pub(super) fn build(
    graph: Graph,
    spec: CompiledSpec,
    score: NodeId,
    soft: zkie_graph::node::op_node::causal_softmax::Config,
    table: &Commitment,
    security: usize,
    pow: usize,
    cfg: Config,
) -> Result<(Graph, CompiledSpec, NodeId), &'static str> {
    let (mut graph, mut spec, probability) =
        super::causal_softmax::build(graph, spec, score, soft, table, security, pow)?;
    let value_source = super::qkv_topology()?.output;
    let pp = spec
        .ports
        .iter()
        .find(|p| p.node == probability.0 as u64)
        .ok_or("attention probability port")?
        .clone();
    let vp = spec
        .ports
        .iter()
        .find(|p| p.node == value_source.0 as u64)
        .ok_or("attention value port")?
        .clone();
    let op = graph.add_node(NodeKind::Op);
    link(
        &mut graph,
        &mut spec,
        probability,
        op,
        ComputeRole::Read,
        pp.clone(),
    )?;
    link(
        &mut graph,
        &mut spec,
        value_source,
        op,
        ComputeRole::Read,
        vp,
    )?;
    let bound =
        zkie_graph::node::op_node::attention_value::AttentionValue::new(cfg)?.accumulator_abs();
    let bound = i64::try_from(bound).map_err(|_| "attention value range")?;
    let output = graph.add_node(NodeKind::Data);
    let oprec = numerics(
        pp,
        vec![
            cfg.heads as u64,
            cfg.tokens as u64,
            cfg.head_dimension as u64,
        ],
        "attention-value-configured-v2",
        (129 - (bound as u128).leading_zeros()) as u8,
        cfg.probability_fraction_bits
            .checked_add(cfg.value_fraction_bits)
            .ok_or("precision")?,
        -bound,
        bound,
    );
    let writer = link(
        &mut graph,
        &mut spec,
        output,
        op,
        ComputeRole::Write,
        oprec.clone(),
    )?;
    spec.data_nodes.push(dataspec(
        output,
        DataSource::Virtual {
            producer_port: writer,
        },
        &oprec,
    ));
    // Reverse-claim execution must retain both producer dependencies.
    let producer_port = spec
        .data_nodes
        .iter()
        .find(|d| d.node == probability.0 as u64)
        .and_then(|d| match d.source {
            DataSource::Virtual { producer_port } => Some(producer_port),
            _ => None,
        })
        .ok_or("probability producer")?;
    let soft_op = graph
        .port(zkie_graph::port::PortId(producer_port as usize))
        .ok_or("probability producer port")?
        .node;
    for producer in [soft_op] {
        use zkie_graph::{Direction, Edge, EdgeKind, Port};
        let from = graph
            .add_port(Port {
                node: op,
                kind: EdgeKind::Transcript,
                direction: Direction::Output,
            })
            .map_err(|_| "attention value transcript")?;
        let to = graph
            .add_port(Port {
                node: producer,
                kind: EdgeKind::Transcript,
                direction: Direction::Input,
            })
            .map_err(|_| "attention value transcript")?;
        graph
            .add_edge(Edge {
                from,
                to,
                kind: EdgeKind::Transcript,
            })
            .map_err(|_| "attention value transcript")?;
    }
    let mut nodes = spec.node_configs.nodes().to_vec();
    nodes.push(NodeConfig {
        instance: op.0 as u64,
        relation: "tensor-attention-value-public-output-v2".into(),
        parameters: vec![
            ("heads".into(), Parameter::Unsigned(cfg.heads as u64)),
            ("tokens".into(), Parameter::Unsigned(cfg.tokens as u64)),
            (
                "head_dimension".into(),
                Parameter::Unsigned(cfg.head_dimension as u64),
            ),
            (
                "probability_fraction".into(),
                Parameter::Unsigned(cfg.probability_fraction_bits as u64),
            ),
            (
                "value_fraction".into(),
                Parameter::Unsigned(cfg.value_fraction_bits as u64),
            ),
            (
                "probability_min".into(),
                Parameter::Signed(cfg.probability_range.min),
            ),
            (
                "probability_max".into(),
                Parameter::Signed(cfg.probability_range.max),
            ),
            (
                "range_strategy".into(),
                Parameter::Unsigned(cfg.range_strategy as u64),
            ),
            ("value_min".into(), Parameter::Signed(cfg.value_range.min)),
            ("value_max".into(), Parameter::Signed(cfg.value_range.max)),
        ],
    });
    spec.node_configs = FrozenNodeConfigs::compile(nodes).map_err(|_| "attention value config")?;
    spec.approved_graph = graph.canonical_topology();
    spec.model.extend(b";attention-value-configured-v2");
    spec.relation_versions.extend(
        b";attention-value-public-output-v2;value-range-virtual-v2;softmax-virtual-rows-public-mask-v4",
    );
    spec.rules
        .extend(b";value-source-fused-qkv-v1;causal-prefix-from-softmax");
    graph
        .freeze_data_shapes(&mut spec)
        .map_err(|_| "attention value numeric ports")?;
    Ok((graph, spec, output))
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile(
    graph: Graph,
    spec: CompiledSpec,
    score: NodeId,
    soft: zkie_graph::node::op_node::causal_softmax::Config,
    table: &Commitment,
    security: usize,
    pow: usize,
    cfg: Config,
) -> Result<ProofDagId, &'static str> {
    let (_, spec, _) = build(graph, spec, score, soft, table, security, pow, cfg)?;
    spec.id().map_err(|_| "attention value dag")
}

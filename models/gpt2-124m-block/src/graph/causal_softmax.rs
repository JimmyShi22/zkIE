//! Model-specific graph assembly; Softmax mathematics stays in Graph/Core.
use zkie_core::pcs::whir::Commitment;
use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
use zkie_graph::node::op_node::causal_softmax::{Config, SCORE_BOUND};
use zkie_graph::numeric::contract::{
    CompiledSpec, Conversion, DataSource, DataSpec, NumericPort, ProofDagId, Rounding,
};
use zkie_graph::port::{ComputeRole, NumericBinding};
use zkie_graph::{Direction, Edge, EdgeKind, Graph, NodeId, NodeKind, Port};
fn port(
    graph: &mut Graph,
    node: NodeId,
    direction: Direction,
) -> Result<zkie_graph::port::PortId, &'static str> {
    graph
        .add_port(Port {
            node,
            kind: EdgeKind::Claim,
            direction,
        })
        .map_err(|_| "softmax graph port")
}
pub(super) fn link(
    graph: &mut Graph,
    spec: &mut CompiledSpec,
    data: NodeId,
    op: NodeId,
    role: ComputeRole,
    mut template: NumericPort,
) -> Result<u64, &'static str> {
    let (dp, opport) = match role {
        ComputeRole::Read => (
            port(graph, data, Direction::Input)?,
            port(graph, op, Direction::Output)?,
        ),
        ComputeRole::Write => (
            port(graph, data, Direction::Output)?,
            port(graph, op, Direction::Input)?,
        ),
    };
    let (from, to) = match role {
        ComputeRole::Read => (opport, dp),
        ComputeRole::Write => (dp, opport),
    };
    graph
        .add_edge(Edge {
            from,
            to,
            kind: EdgeKind::Claim,
        })
        .map_err(|_| "softmax graph edge")?;
    graph
        .add_numeric_binding(NumericBinding {
            op_port: opport,
            data,
            role,
        })
        .map_err(|_| "softmax numeric binding")?;
    template.node = data.0 as u64;
    template.port = dp.0 as u64;
    spec.ports.push(template.clone());
    template.node = op.0 as u64;
    template.port = opport.0 as u64;
    spec.ports.push(template);
    Ok(opport.0 as u64)
}
pub(super) fn numerics(
    mut p: NumericPort,
    shape: Vec<u64>,
    name: &str,
    bits: u8,
    fraction: u8,
    min: i64,
    max: i64,
) -> NumericPort {
    p.shape = shape.clone();
    p.valid_shape = shape;
    p.encoding = name.into();
    p.total_bits = bits;
    p.fraction_bits = fraction;
    p.min = min;
    p.max = max;
    p.zero_point = 0;
    p.rounding = Rounding::Exact;
    p.conversion = Conversion::Identity;
    p.budget.reference = "declared numerical contract; offline FP32 quality is separate".into();
    p.budget.metric = "absolute error".into();
    p.budget.aggregation = "per element".into();
    p.budget.domain = "fixed integer input bounds".into();
    p.budget.numerator = 1;
    p.budget.denominator = 1;
    p.budget.worst_case = false;
    p.evidence = "integer relation and explicit range obligations".into();
    p
}
pub(super) fn dataspec(node: NodeId, source: DataSource, p: &NumericPort) -> DataSpec {
    DataSpec {
        node: node.0 as u64,
        source,
        shape: p.shape.clone(),
        valid_shape: p.valid_shape.clone(),
        encoding: p.encoding.clone(),
        total_bits: p.total_bits,
        fraction_bits: p.fraction_bits,
        zero_point: p.zero_point,
        min: p.min,
        max: p.max,
        rounding: p.rounding,
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile(
    graph: Graph,
    spec: CompiledSpec,
    score: NodeId,
    cfg: Config,
    output: &Commitment,
    security: usize,
    pow: usize,
) -> Result<ProofDagId, &'static str> {
    let (_, spec, _) = build(graph, spec, score, cfg, output, security, pow)?;
    spec.id().map_err(|_| "softmax dag")
}
#[allow(clippy::too_many_arguments)]
pub(super) fn build(
    mut graph: Graph,
    mut spec: CompiledSpec,
    score: NodeId,
    cfg: Config,
    output: &Commitment,
    security: usize,
    pow: usize,
) -> Result<(Graph, CompiledSpec, NodeId), &'static str> {
    let template = spec
        .ports
        .iter()
        .find(|p| p.node == score.0 as u64)
        .ok_or("softmax score spec")?
        .clone();
    if template.fraction_bits != cfg.score_fraction_bits {
        return Err("softmax score precision mismatch");
    }
    let op = graph.add_node(NodeKind::Op);
    link(
        &mut graph,
        &mut spec,
        score,
        op,
        ComputeRole::Read,
        template.clone(),
    )?;
    let shape = vec![cfg.heads as u64, cfg.tokens as u64, cfg.tokens as u64];
    let cnode = graph.add_node(NodeKind::Data);
    let cp = numerics(
        template.clone(),
        vec![cfg.heads as u64, cfg.tokens as u64, 1],
        "causal-logsumexp-approx-q51-v1",
        62,
        cfg.score_fraction_bits,
        -SCORE_BOUND,
        SCORE_BOUND + ((cfg.exp_clip_magnitude as i64) << cfg.score_fraction_bits),
    );
    link(
        &mut graph,
        &mut spec,
        cnode,
        op,
        ComputeRole::Read,
        cp.clone(),
    )?;
    spec.data_nodes
        .push(dataspec(cnode, DataSource::Dynamic, &cp));
    let output_node = graph.add_node(NodeKind::Data);
    let mut outp = numerics(
        template.clone(),
        shape.clone(),
        "causal-probability-q20-v1",
        cfg.probability_fraction_bits + 2,
        cfg.probability_fraction_bits,
        0,
        1 << cfg.probability_fraction_bits,
    );
    outp.budget.reference = "ideal real softmax; conditional on certified EXP table".into();
    outp.budget.metric = "absolute error".into();
    outp.budget.numerator = u64::from(cfg.probability_error_budget_q20);
    outp.budget.denominator = 1 << cfg.probability_fraction_bits;
    outp.budget.worst_case = true;
    let writer = link(
        &mut graph,
        &mut spec,
        output_node,
        op,
        ComputeRole::Write,
        outp.clone(),
    )?;
    spec.data_nodes.push(dataspec(
        output_node,
        DataSource::Virtual {
            producer_port: writer,
        },
        &outp,
    ));
    let mask_node = graph.add_node(NodeKind::Data);
    let maskp = numerics(
        template.clone(),
        shape,
        "causal-prefix-mask-public-v2",
        2,
        0,
        0,
        1,
    );
    link(
        &mut graph,
        &mut spec,
        mask_node,
        op,
        ComputeRole::Read,
        maskp.clone(),
    )?;
    spec.data_nodes
        .push(dataspec(mask_node, DataSource::Public, &maskp));
    let output_table = graph.add_node(NodeKind::Data);
    let tp = numerics(
        template,
        vec![(u64::from(cfg.exp_clip_magnitude) << cfg.exp_fraction_bits) + 1],
        "exp-index-q20-static-v1",
        cfg.probability_fraction_bits + 2,
        cfg.probability_fraction_bits,
        0,
        1 << cfg.probability_fraction_bits,
    );
    link(
        &mut graph,
        &mut spec,
        output_table,
        op,
        ComputeRole::Read,
        tp.clone(),
    )?;
    spec.data_nodes
        .push(dataspec(output_table, DataSource::Static, &tp));
    let score_producer = spec
        .data_nodes
        .iter()
        .find(|d| d.node == score.0 as u64)
        .and_then(|d| match d.source {
            DataSource::Virtual { producer_port } => Some(producer_port),
            _ => None,
        })
        .ok_or("score producer")?;
    let producer = graph
        .port(zkie_graph::port::PortId(score_producer as usize))
        .ok_or("score producer port")?
        .node;
    let a = graph
        .add_port(Port {
            node: op,
            kind: EdgeKind::Transcript,
            direction: Direction::Output,
        })
        .map_err(|_| "softmax transcript")?;
    let b = graph
        .add_port(Port {
            node: producer,
            kind: EdgeKind::Transcript,
            direction: Direction::Input,
        })
        .map_err(|_| "softmax transcript")?;
    graph
        .add_edge(Edge {
            from: a,
            to: b,
            kind: EdgeKind::Transcript,
        })
        .map_err(|_| "softmax transcript")?;
    let mut params = vec![
        ("heads".into(), Parameter::Unsigned(cfg.heads as u64)),
        ("tokens".into(), Parameter::Unsigned(cfg.tokens as u64)),
        (
            "score_fraction".into(),
            Parameter::Unsigned(cfg.score_fraction_bits as u64),
        ),
        (
            "exp_fraction".into(),
            Parameter::Unsigned(cfg.exp_fraction_bits as u64),
        ),
        (
            "probability_fraction".into(),
            Parameter::Unsigned(cfg.probability_fraction_bits as u64),
        ),
        (
            "table_lower_magnitude".into(),
            Parameter::Unsigned(cfg.exp_clip_magnitude as u64),
        ),
        (
            "normalization_tolerance".into(),
            Parameter::Unsigned(cfg.normalization_tolerance as u64),
        ),
        (
            "probability_error_budget_q20".into(),
            Parameter::Unsigned(cfg.probability_error_budget_q20 as u64),
        ),
        ("security_bits".into(), Parameter::Unsigned(security as u64)),
        ("pow_bits".into(), Parameter::Unsigned(pow as u64)),
    ];
    for (i, chunk) in cfg.output_table_sha256.chunks_exact(8).enumerate() {
        params.push((
            format!("output_hash_{i}"),
            Parameter::Unsigned(u64::from_le_bytes(chunk.try_into().map_err(|_| "hash")?)),
        ));
    }
    let mut nodes = spec.node_configs.nodes().to_vec();
    nodes.push(NodeConfig {
        instance: op.0 as u64,
        relation: "tensor-causal-softmax-normalized-c-prefix-v4-heterogeneous-lookup".into(),
        parameters: params,
    });
    spec.node_configs = FrozenNodeConfigs::compile(nodes).map_err(|_| "softmax node config")?;
    spec.approved_graph = graph.canonical_topology();
    spec.model
        .extend(b";causal-softmax-prefix-v4-heterogeneous-lookup");
    spec.relation_versions
        .extend(b";round-even-v1;indexed-tensor-v1;bounded-normalization-v2;masked-row-sum-v1;public-constant-max-v1;virtual-range-input-v1");
    spec.rules
        .extend(b";shared-c-with-normalization;canonical-inactive-c;causal-prefix-mask-from-length;table-tail-zero;score-q51");
    spec.static_commitments
        .extend(bincode::serialize(output).map_err(|_| "softmax static roots")?);
    graph
        .freeze_data_shapes(&mut spec)
        .map_err(|_| "softmax numeric ports")?;
    Ok((graph, spec, output_node))
}

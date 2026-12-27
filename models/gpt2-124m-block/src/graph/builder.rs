//! Shared GPT-2 graph port and numeric binding helpers.
use zkie_graph::numeric::contract::{
    CompiledSpec, Conversion, DataSource, DataSpec, NumericPort, Rounding,
};
use zkie_graph::port::{ComputeRole, NumericBinding};
use zkie_graph::{Direction, Edge, EdgeKind, Graph, NodeId, Port};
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

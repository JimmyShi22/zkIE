//! Residual graph wiring reuses the original LN1 input DataNode.
use super::causal_softmax::{dataspec, link, numerics};
use zkie_graph::node::config::{NodeConfig, Parameter};
use zkie_graph::node::op_node::linear::Linear;
use zkie_graph::numeric::contract::{CompiledSpec, DataSource, NumericPort};
use zkie_graph::port::ComputeRole;
use zkie_graph::{Graph, NodeId, NodeKind};

pub(super) fn build(
    graph: &mut Graph,
    spec: &mut CompiledSpec,
    projection: NodeId,
    projection_port: &NumericPort,
    linear: &Linear,
    tokens: usize,
) -> Result<(NodeId, NodeId, NumericPort, NodeConfig), &'static str> {
    let input = super::qkv_topology()?.x;
    let xp = spec
        .ports
        .iter()
        .find(|p| p.node == input.0 as u64)
        .ok_or("residual input port")?
        .clone();
    let fraction = linear.config().output_fraction_bits;
    let shift = fraction
        .checked_sub(xp.fraction_bits)
        .ok_or("residual precision")?;
    let scale = 1u64.checked_shl(u32::from(shift)).ok_or("residual scale")?;
    let bound = zkie_graph::node::op_node::add::relation::checked_scaled_bound(
        xp.min,
        xp.max,
        linear.bounds().output_abs,
        scale,
    )?;
    let residual = graph.add_node(NodeKind::Op);
    link(graph, spec, input, residual, ComputeRole::Read, xp.clone())?;
    link(
        graph,
        spec,
        projection,
        residual,
        ComputeRole::Read,
        projection_port.clone(),
    )?;
    if graph
        .numeric_bindings()
        .filter(|b| b.data == input && b.role == ComputeRole::Read)
        .count()
        < 2
    {
        return Err("residual input is not shared");
    }

    let output = graph.add_node(NodeKind::Data);
    let port = numerics(
        projection_port.clone(),
        vec![tokens as u64, 768],
        "residual-output-row-major-v1",
        64,
        fraction,
        -bound,
        bound,
    );
    let writer = link(
        graph,
        spec,
        output,
        residual,
        ComputeRole::Write,
        port.clone(),
    )?;
    spec.data_nodes.push(dataspec(
        output,
        DataSource::Virtual {
            producer_port: writer,
        },
        &port,
    ));
    let config = NodeConfig {
        instance: residual.0 as u64,
        relation: "tensor-scaled-add-shared-public-input-v1".into(),
        parameters: vec![
            (
                "input_fraction".into(),
                Parameter::Unsigned(u64::from(xp.fraction_bits)),
            ),
            (
                "output_fraction".into(),
                Parameter::Unsigned(u64::from(fraction)),
            ),
            ("exact_scale".into(), Parameter::Unsigned(scale)),
            ("input_min".into(), Parameter::Signed(xp.min)),
            ("input_max".into(), Parameter::Signed(xp.max)),
            ("output_bound".into(), Parameter::Signed(bound)),
        ],
    };
    Ok((residual, output, port, config))
}

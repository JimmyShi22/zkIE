//! LN2 graph assembly: configured nearest-even conversion and independent LN instance.
use super::builder::{dataspec, link, numerics};
use crate::config::{self, Config};
use zkie_graph::node::config::{NodeConfig, Parameter};
use zkie_graph::numeric::contract::{CompiledSpec, DataSource, NumericPort, ProofDagId};
use zkie_graph::port::ComputeRole;
use zkie_graph::{Graph, NodeId, NodeKind};

pub(crate) struct Instance<'a> {
    pub config: Config,
    pub dag: ProofDagId,
    pub roots: &'a [u8],
}

pub(super) fn build(
    graph: &mut Graph,
    spec: &mut CompiledSpec,
    residual: NodeId,
    residual_port: &NumericPort,
    config: Config,
    ln_dag: ProofDagId,
    static_roots: &[u8],
    tokens: usize,
) -> Result<(NodeId, NodeId, NodeId, NodeId, Vec<NodeConfig>), &'static str> {
    use zkie_graph::node::op_node::rescale::nearest_even::Config as RneConfig;
    config::validate_layer_norm(config, 768)?;
    let target = u8::try_from(config.fx).map_err(|_| "ln2 precision")?;
    let shift = residual_port
        .fraction_bits
        .checked_sub(target)
        .ok_or("ln2 rescale precision")?;
    let floor = RneConfig::new(
        residual_port.fraction_bits,
        target,
        config::input_width(config)
            .checked_add(shift)
            .ok_or("ln2 rescale width")?,
        config::input_min(config),
        config::input_width(config),
    )?;
    floor.validate_linked_source(residual_port.min, residual_port.max)?;
    let rescale = graph.add_node(NodeKind::Op);
    link(
        graph,
        spec,
        residual,
        rescale,
        ComputeRole::Read,
        residual_port.clone(),
    )?;
    let q = graph.add_node(NodeKind::Data);
    let mut qp = numerics(
        residual_port.clone(),
        vec![tokens as u64, 768],
        "ln2-input-fixed-v2",
        config.input_bits,
        config.fx as u8,
        config::input_min(config),
        -config::input_min(config) - 1,
    );
    qp.rounding = zkie_graph::numeric::contract::Rounding::NearestTiesEven;
    qp.conversion = zkie_graph::numeric::contract::Conversion::Requantize {
        divisor: 1u64 << floor.shift,
    };
    let qw = link(graph, spec, q, rescale, ComputeRole::Write, qp.clone())?;
    spec.data_nodes
        .push(dataspec(q, DataSource::Virtual { producer_port: qw }, &qp));
    let ln = graph.add_node(NodeKind::Op);
    link(graph, spec, q, ln, ComputeRole::Read, qp.clone())?;
    let limit = 4096i64
        .checked_shl(config.fg.checked_sub(8).ok_or("ln2 weight precision")?)
        .ok_or("ln2 weight bound")?;
    for (name, shape, fraction, min, max, source) in [
        (
            "ln2-gamma",
            vec![768],
            config.fg as u8,
            -limit,
            limit,
            DataSource::Static,
        ),
        (
            "ln2-beta",
            vec![768],
            config.fy as u8,
            -limit,
            limit,
            DataSource::Static,
        ),
        (
            "ln2-mean-a",
            vec![tokens as u64, 1],
            config.fx as u8,
            config::input_min(config),
            -config::input_min(config) - 1,
            DataSource::Dynamic,
        ),
        (
            "ln2-scale-b",
            vec![tokens as u64, 1],
            config.fb as u8,
            0,
            (1i64 << config::b_width(config)) - 1,
            DataSource::Dynamic,
        ),
    ] {
        let data = graph.add_node(NodeKind::Data);
        let p = numerics(qp.clone(), shape, name, 62, fraction, min, max);
        link(graph, spec, data, ln, ComputeRole::Read, p.clone())?;
        spec.data_nodes.push(dataspec(data, source, &p));
    }
    let output = graph.add_node(NodeKind::Data);
    let limit = config::output_limit(config);
    let yp = numerics(
        qp.clone(),
        vec![tokens as u64, 768],
        "ln2-output-valid-prefix-v1",
        62,
        config.fy as u8,
        -limit,
        limit,
    );
    let yw = link(graph, spec, output, ln, ComputeRole::Write, yp.clone())?;
    spec.data_nodes.push(dataspec(
        output,
        DataSource::Virtual { producer_port: yw },
        &yp,
    ));
    spec.static_commitments.extend_from_slice(static_roots);
    spec.rules.extend_from_slice(&ln_dag.0);
    spec.relation_versions
        .extend(b";ln2-rescale-nearest-even-v1;ln2-tensor-v1");
    let nodes = vec![
        NodeConfig {
            instance: rescale.0 as u64,
            relation: "rescale-rne-virtual-quotient-v1".into(),
            parameters: vec![
                (
                    "source_fraction".into(),
                    Parameter::Unsigned(u64::from(residual_port.fraction_bits)),
                ),
                (
                    "target_fraction".into(),
                    Parameter::Unsigned(u64::from(config.fx)),
                ),
                ("shift".into(), Parameter::Unsigned(u64::from(floor.shift))),
                (
                    "numerator_min".into(),
                    Parameter::Signed(-(1i64 << floor.input_bits)),
                ),
                (
                    "numerator_bits".into(),
                    Parameter::Unsigned(u64::from(floor.input_bits)),
                ),
                ("quotient_min".into(), Parameter::Signed(floor.quotient_min)),
                (
                    "quotient_bits".into(),
                    Parameter::Unsigned(u64::from(floor.quotient_bits)),
                ),
            ],
        },
        NodeConfig {
            instance: ln.0 as u64,
            relation: "tensor-layer-normalization-v1".into(),
            parameters: vec![
                (
                    "input_bits".into(),
                    Parameter::Unsigned(u64::from(config.input_bits)),
                ),
                (
                    "sqrt_bits".into(),
                    Parameter::Unsigned(u64::from(config.sqrt_bits)),
                ),
                ("fx".into(), Parameter::Unsigned(u64::from(config.fx))),
                ("fg".into(), Parameter::Unsigned(u64::from(config.fg))),
                ("fb".into(), Parameter::Unsigned(u64::from(config.fb))),
                ("fy".into(), Parameter::Unsigned(u64::from(config.fy))),
                ("k".into(), Parameter::Unsigned(u64::from(config.k))),
                (
                    "epsilon".into(),
                    Parameter::Unsigned(u64::try_from(config.epsilon).map_err(|_| "epsilon")?),
                ),
                (
                    "target".into(),
                    Parameter::Unsigned(u64::try_from(config.target).map_err(|_| "target")?),
                ),
                (
                    "l_min".into(),
                    Parameter::Unsigned(u64::try_from(config.l_min).map_err(|_| "lmin")?),
                ),
            ],
        },
    ];
    Ok((rescale, ln, output, q, nodes))
}

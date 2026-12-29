//! Final shared residual wiring and frozen conversion configuration.
use super::builder::{dataspec, link, numerics};
use zkie_graph::{
    node::{
        config::{NodeConfig, Parameter},
        op_node::{linear::Linear, rescale::configured::Config},
    },
    numeric::contract::{CompiledSpec, DataSource, Rounding},
    port::ComputeRole,
    Graph, NodeId, NodeKind,
};
pub(crate) fn build(
    g: &mut Graph,
    s: &mut CompiledSpec,
    x: NodeId,
    m: NodeId,
    linear: &Linear,
    rounding: zkie_core::protocols::division::constant_floor::Rounding,
    range_strategy: zkie_core::protocols::range::strategy::Strategy,
) -> Result<(NodeId, NodeId, NodeId, Vec<NodeConfig>), &'static str> {
    let xp = s
        .ports
        .iter()
        .find(|p| p.node == x.0 as u64)
        .ok_or("shared residual input port")?
        .clone();
    let mp = s
        .ports
        .iter()
        .find(|p| p.node == m.0 as u64)
        .ok_or("MLP output port")?
        .clone();
    let mut c = Config::from_source_bound(
        mp.fraction_bits,
        xp.fraction_bits,
        linear.bounds().output_abs,
        rounding,
    )?;
    c.range_strategy = range_strategy;
    let rescale = g.add_node(NodeKind::Op);
    link(g, s, m, rescale, ComputeRole::Read, mp.clone())?;
    let m12 = g.add_node(NodeKind::Data);
    let mut qp = numerics(
        mp.clone(),
        mp.shape.clone(),
        "block-rescale-output-native-v2",
        c.quotient_bits,
        c.target_fraction_bits,
        c.quotient_min,
        c.quotient_min + (1i64 << c.quotient_bits) - 1,
    );
    qp.rounding = match rounding {
        zkie_core::protocols::division::constant_floor::Rounding::Floor => Rounding::Floor,
        _ => Rounding::NearestTiesPositiveInfinity,
    };
    let qw = link(g, s, m12, rescale, ComputeRole::Write, qp.clone())?;
    s.data_nodes.push(dataspec(
        m12,
        DataSource::Virtual { producer_port: qw },
        &qp,
    ));
    let add = g.add_node(NodeKind::Op);
    link(g, s, x, add, ComputeRole::Read, xp.clone())?;
    link(g, s, m12, add, ComputeRole::Read, qp.clone())?;
    if g.numeric_bindings()
        .filter(|b| b.data == x && b.role == ComputeRole::Read)
        .count()
        != 2
    {
        return Err("shared residual consumers");
    }
    let y = g.add_node(NodeKind::Data);
    let q = (linear.bounds().output_abs + (1i128 << c.shift) - 1) >> c.shift;
    let bound =
        zkie_graph::node::op_node::add::relation::checked_scaled_bound(xp.min, xp.max, q, 1)?;
    let yp = numerics(
        qp.clone(),
        qp.shape.clone(),
        "block-output-Q12-valid-prefix-v1",
        62,
        xp.fraction_bits,
        -bound,
        bound,
    );
    let yw = link(g, s, y, add, ComputeRole::Write, yp.clone())?;
    s.data_nodes
        .push(dataspec(y, DataSource::Virtual { producer_port: yw }, &yp));
    s.relation_versions
        .extend(b";block-residual2-offset-shared-v2");
    Ok((
        rescale,
        add,
        m12,
        vec![
            NodeConfig {
                instance: rescale.0 as u64,
                relation: "rescale-offset-virtual-v2".into(),
                parameters: vec![
                    (
                        "range_strategy".into(),
                        Parameter::Unsigned(range_strategy as u64),
                    ),
                    (
                        "source_fraction".into(),
                        Parameter::Unsigned(c.source_fraction_bits as u64),
                    ),
                    (
                        "target_fraction".into(),
                        Parameter::Unsigned(c.target_fraction_bits as u64),
                    ),
                    ("shift".into(), Parameter::Unsigned(c.shift as u64)),
                    ("offset".into(), Parameter::Signed(c.core()?.offset)),
                    (
                        "numerator_min".into(),
                        Parameter::Signed(c.core()?.numerator_min),
                    ),
                    (
                        "numerator_bits".into(),
                        Parameter::Unsigned(c.core()?.numerator_bits as u64),
                    ),
                    ("quotient_min".into(), Parameter::Signed(c.quotient_min)),
                    (
                        "quotient_bits".into(),
                        Parameter::Unsigned(c.quotient_bits as u64),
                    ),
                ],
            },
            NodeConfig {
                instance: add.0 as u64,
                relation: "tensor-add-shared-Q12-v1".into(),
                parameters: vec![
                    (
                        "fraction".into(),
                        Parameter::Unsigned(xp.fraction_bits as u64),
                    ),
                    ("output_bound".into(), Parameter::Signed(bound)),
                ],
            },
        ],
    ))
}

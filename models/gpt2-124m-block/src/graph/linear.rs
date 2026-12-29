//! Linear graph wiring shared by configured model projections.
use super::builder::{dataspec, link, numerics};
use zkie_core::pcs::whir::Commitment;
use zkie_graph::node::config::{NodeConfig, Parameter};
use zkie_graph::node::op_node::linear::Linear;
use zkie_graph::numeric::contract::{CompiledSpec, DataSource};
use zkie_graph::port::ComputeRole;
use zkie_graph::{Graph, NodeId, NodeKind};
pub(crate) struct Instance<'a> {
    pub output_range_strategy: zkie_core::protocols::range::strategy::Strategy,
    pub output_rounding: zkie_core::protocols::division::constant_floor::Rounding,
    pub projection: Option<(&'a Linear, &'a [Commitment], &'a [Commitment])>,
    pub activation: (
        zkie_graph::node::op_node::gelu::tensor::Config,
        &'a Commitment,
    ),
    pub op: &'a Linear,
    pub weights: &'a [Commitment],
    pub bias: &'a [Commitment],
}
pub(crate) fn build(
    g: &mut Graph,
    s: &mut CompiledSpec,
    input: NodeId,
    i: Instance<'_>,
) -> Result<(NodeId, NodeId, NodeConfig), &'static str> {
    let c = i.op.config();
    let template = s
        .ports
        .iter()
        .find(|p| p.node == input.0 as u64)
        .ok_or("linear input port")?
        .clone();
    if template.fraction_bits != c.input_fraction_bits
        || template.min < c.input.min
        || template.max > c.input.max
    {
        return Err("linear upstream contract");
    }
    let op = g.add_node(NodeKind::Op);
    link(g, s, input, op, ComputeRole::Read, template.clone())?;
    for (shape, label, bits, frac, range) in [
        (
            vec![c.input_features as u64, c.output_features as u64],
            "linear-weight-native",
            64,
            c.weight_fraction_bits,
            c.weight,
        ),
        (
            vec![c.output_features as u64],
            "linear-bias-native",
            64,
            c.output_fraction_bits,
            c.bias,
        ),
    ] {
        let n = g.add_node(NodeKind::Data);
        let port = numerics(
            template.clone(),
            shape,
            label,
            bits,
            frac,
            range.min,
            range.max,
        );
        link(g, s, n, op, ComputeRole::Read, port.clone())?;
        s.data_nodes.push(dataspec(n, DataSource::Static, &port));
    }
    let output = g.add_node(NodeKind::Data);
    let bound = i64::try_from(i.op.bounds().output_abs).map_err(|_| "linear bound")?;
    let mut yp = numerics(
        template,
        vec![c.rows as u64, c.output_features as u64],
        "linear-output-valid-prefix",
        64,
        c.output_fraction_bits,
        -bound,
        bound,
    );
    yp.budget.numerator = c.quality_budget_numerator;
    yp.budget.denominator = c.quality_budget_denominator;
    let writer = link(g, s, output, op, ComputeRole::Write, yp.clone())?;
    s.data_nodes.push(dataspec(
        output,
        DataSource::Virtual {
            producer_port: writer,
        },
        &yp,
    ));
    s.static_commitments
        .extend(bincode::serialize(&(i.weights, i.bias)).map_err(|_| "linear roots")?);
    let (w, b) =
        i.op.static_parameter_digests()
            .ok_or("linear static digests")?;
    s.rules.extend(w);
    s.rules.extend(b);
    s.relation_versions
        .extend(b";linear-direct-claim-valid-prefix-v1");
    Ok((
        op,
        output,
        NodeConfig {
            instance: op.0 as u64,
            relation: "linear-direct-claim-static-column-bound-v2".into(),
            parameters: vec![
                ("rows".into(), Parameter::Unsigned(c.rows as u64)),
                (
                    "inputs".into(),
                    Parameter::Unsigned(c.input_features as u64),
                ),
                (
                    "outputs".into(),
                    Parameter::Unsigned(c.output_features as u64),
                ),
                (
                    "input_fraction".into(),
                    Parameter::Unsigned(c.input_fraction_bits as u64),
                ),
                (
                    "weight_fraction".into(),
                    Parameter::Unsigned(c.weight_fraction_bits as u64),
                ),
                (
                    "output_fraction".into(),
                    Parameter::Unsigned(c.output_fraction_bits as u64),
                ),
                ("input_bound".into(), Parameter::Signed(c.input.max)),
                ("output_bound".into(), Parameter::Signed(bound)),
                (
                    "quality_numerator".into(),
                    Parameter::Unsigned(c.quality_budget_numerator),
                ),
                (
                    "quality_denominator".into(),
                    Parameter::Unsigned(c.quality_budget_denominator),
                ),
            ],
        },
    ))
}

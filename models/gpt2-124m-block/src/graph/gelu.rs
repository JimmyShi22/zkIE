//! Bind a configured Tensor GELU instance and its native table to the model graph.
use super::builder::{dataspec, link, numerics};
use zkie_core::pcs::whir::Commitment;
use zkie_graph::{
    node::{
        config::{NodeConfig, Parameter},
        op_node::gelu::tensor::Config,
    },
    numeric::contract::{CompiledSpec, DataSource},
    port::ComputeRole,
    Graph, NodeId, NodeKind,
};
pub(crate) fn build(
    g: &mut Graph,
    s: &mut CompiledSpec,
    input: NodeId,
    c: Config,
    root: &Commitment,
) -> Result<(NodeId, NodeConfig), &'static str> {
    c.validate()?;
    let p = s
        .ports
        .iter()
        .find(|p| p.node == input.0 as u64)
        .ok_or("GELU input port")?
        .clone();
    if p.fraction_bits != c.source_fraction_bits
        || p.min < -c.input_abs_bound
        || p.max > c.input_abs_bound
    {
        return Err("GELU upstream contract");
    }
    let op = g.add_node(NodeKind::Op);
    link(g, s, input, op, ComputeRole::Read, p.clone())?;
    let t = g.add_node(NodeKind::Data);
    let tp = numerics(
        p.clone(),
        vec![c.entries() as u64],
        "gelu-native-even-correction-table",
        32,
        c.output_fraction_bits,
        -(1 << c.output_fraction_bits),
        (i64::from(c.cutoff) + 1) << c.output_fraction_bits,
    );
    link(g, s, t, op, ComputeRole::Read, tp.clone())?;
    s.data_nodes.push(dataspec(t, DataSource::Static, &tp));
    let y = g.add_node(NodeKind::Data);
    let bound = (c.input_abs_bound as i128)
        .checked_mul(1i128 << c.output_fraction_bits)
        .ok_or("GELU capacity")?
        / (1i128 << c.source_fraction_bits)
        + (1i128 << c.output_fraction_bits);
    let bound = i64::try_from(bound).map_err(|_| "GELU capacity")?;
    let yp = numerics(
        p.clone(),
        p.shape.clone(),
        "gelu-valid-prefix",
        64,
        c.output_fraction_bits,
        -bound,
        bound,
    );
    let writer = link(g, s, y, op, ComputeRole::Write, yp.clone())?;
    s.data_nodes.push(dataspec(
        y,
        DataSource::Virtual {
            producer_port: writer,
        },
        &yp,
    ));
    s.static_commitments
        .extend(bincode::serialize(root).map_err(|_| "GELU table root")?);
    s.rules
        .extend(bincode::serialize(&c).map_err(|_| "GELU config")?);
    s.relation_versions
        .extend(b";gelu-new-signed-rne-piecewise-v1");
    Ok((
        op,
        NodeConfig {
            instance: op.0 as u64,
            relation: "gelu-tensor-lookup-v1".into(),
            parameters: vec![
                (
                    "source_fraction".into(),
                    Parameter::Unsigned(c.source_fraction_bits.into()),
                ),
                (
                    "input_fraction".into(),
                    Parameter::Unsigned(c.input_fraction_bits.into()),
                ),
                (
                    "output_fraction".into(),
                    Parameter::Unsigned(c.output_fraction_bits.into()),
                ),
                ("cutoff".into(), Parameter::Unsigned(c.cutoff.into())),
                ("input_bound".into(), Parameter::Signed(c.input_abs_bound)),
            ],
        },
    ))
}

//! Model graph wiring for Context rescale, head view and Linear projection.
use super::builder::{dataspec, link, numerics};
use zkie_core::pcs::whir::Commitment;
use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
use zkie_graph::node::op_node::{attention_value, causal_softmax, linear::Linear};
use zkie_graph::numeric::contract::{CompiledSpec, DataSource, ProofDagId};
use zkie_graph::port::ComputeRole;
use zkie_graph::{Direction, Edge, EdgeKind, Graph, NodeId, NodeKind, Port};

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile(
    graph: Graph,
    spec: CompiledSpec,
    score: NodeId,
    soft: causal_softmax::Config,
    table: &Commitment,
    security: usize,
    pow: usize,
    av: attention_value::Config,
    op: &Linear,
    precision: crate::config::precision::OutputProjectionPrecision,
    weight_roots: &[Commitment],
    bias_roots: &[Commitment],
    ln2_instance: super::ln2::Instance<'_>,
    mlp_instance: super::linear::Instance<'_>,
) -> Result<(ProofDagId, NodeId, NodeId, NodeId, NodeId), &'static str> {
    let output_rounding = mlp_instance.output_rounding;
    let output_range_strategy = mlp_instance.output_range_strategy;
    let (mut graph, mut spec, context) =
        super::attention_value::build(graph, spec, score, soft, table, security, pow, av)?;
    let template = spec
        .ports
        .iter()
        .find(|p| p.node == context.0 as u64)
        .ok_or("context port")?
        .clone();
    let context_producer = spec
        .data_nodes
        .iter()
        .find(|d| d.node == context.0 as u64)
        .and_then(|d| match d.source {
            DataSource::Virtual { producer_port } => Some(producer_port),
            _ => None,
        })
        .ok_or("context producer")?;
    let upstream = graph
        .port(zkie_graph::port::PortId(context_producer as usize))
        .ok_or("context producer port")?
        .node;
    let c = op.config();
    let (quotient, qp, rescale) = if precision.rescale_shift == 0 {
        (context, template.clone(), None)
    } else {
        let rescale = graph.add_node(NodeKind::Op);
        link(
            &mut graph,
            &mut spec,
            context,
            rescale,
            ComputeRole::Read,
            template.clone(),
        )?;
        let quotient = graph.add_node(NodeKind::Data);
        let qp = numerics(
            template.clone(),
            vec![12, av.tokens as u64, 64],
            "context-rescaled-head-major-v2",
            precision.quotient_bits,
            c.input_fraction_bits,
            c.input.min,
            c.input.max,
        );
        let qw = link(
            &mut graph,
            &mut spec,
            quotient,
            rescale,
            ComputeRole::Write,
            qp.clone(),
        )?;
        spec.data_nodes.push(dataspec(
            quotient,
            DataSource::Virtual { producer_port: qw },
            &qp,
        ));
        (quotient, qp, Some(rescale))
    };
    let view = graph.add_node(NodeKind::Op);
    link(
        &mut graph,
        &mut spec,
        quotient,
        view,
        ComputeRole::Read,
        qp.clone(),
    )?;
    let concat = graph.add_node(NodeKind::Data);
    let cp = numerics(
        template.clone(),
        vec![av.tokens as u64, 768],
        "context-row-major-v2",
        precision.quotient_bits,
        c.input_fraction_bits,
        c.input.min,
        c.input.max,
    );
    let cpw = link(
        &mut graph,
        &mut spec,
        concat,
        view,
        ComputeRole::Write,
        cp.clone(),
    )?;
    spec.data_nodes.push(dataspec(
        concat,
        DataSource::Virtual { producer_port: cpw },
        &cp,
    ));
    let linear = graph.add_node(NodeKind::Op);
    link(&mut graph, &mut spec, concat, linear, ComputeRole::Read, cp)?;
    let weights = graph.add_node(NodeKind::Data);
    let wp = numerics(
        template.clone(),
        vec![768, 768],
        "projection-weight-v2",
        32,
        c.weight_fraction_bits,
        c.weight.min,
        c.weight.max,
    );
    link(
        &mut graph,
        &mut spec,
        weights,
        linear,
        ComputeRole::Read,
        wp.clone(),
    )?;
    spec.data_nodes
        .push(dataspec(weights, DataSource::Static, &wp));
    let bias = graph.add_node(NodeKind::Data);
    let bp = numerics(
        template.clone(),
        vec![768],
        "projection-bias-configured-v2",
        64,
        c.output_fraction_bits,
        c.bias.min,
        c.bias.max,
    );
    link(
        &mut graph,
        &mut spec,
        bias,
        linear,
        ComputeRole::Read,
        bp.clone(),
    )?;
    spec.data_nodes
        .push(dataspec(bias, DataSource::Static, &bp));
    let output = graph.add_node(NodeKind::Data);
    let bound = i64::try_from(op.bounds().output_abs).map_err(|_| "projection range")?;
    let mut yp = numerics(
        template,
        vec![av.tokens as u64, 768],
        "projection-output-configured-valid-prefix-v2",
        64,
        c.output_fraction_bits,
        -bound,
        bound,
    );
    yp.budget.numerator = c.quality_budget_numerator;
    yp.budget.denominator = c.quality_budget_denominator;
    let writer = link(
        &mut graph,
        &mut spec,
        output,
        linear,
        ComputeRole::Write,
        yp.clone(),
    )?;
    spec.data_nodes.push(dataspec(
        output,
        DataSource::Virtual {
            producer_port: writer,
        },
        &yp,
    ));
    let (residual, residual_output, residual_port, residual_config) =
        super::residual::build(&mut graph, &mut spec, output, &yp, op, av.tokens)?;
    let (ln2_rescale, ln2, ln2_output, shared_input, ln2_nodes) = super::ln2::build(
        &mut graph,
        &mut spec,
        residual_output,
        &residual_port,
        ln2_instance.config,
        ln2_instance.rounding,
        ln2_instance.dag,
        ln2_instance.roots,
        av.tokens,
    )?;
    let activation = mlp_instance.activation;
    let proj = mlp_instance
        .projection
        .ok_or("missing MLP output instance")?;
    let (mlp, mlp_output, mlp_config) =
        super::linear::build(&mut graph, &mut spec, ln2_output, mlp_instance)?;
    let (gelu, gelu_output, gelu_config) = super::gelu::build(
        &mut graph,
        &mut spec,
        mlp_output,
        activation.0,
        activation.1,
    )?;
    let (mlp_proj, mlp_proj_output, mlp_proj_config) = super::linear::build(
        &mut graph,
        &mut spec,
        gelu_output,
        super::linear::Instance {
            output_rounding,
            output_range_strategy,
            op: proj.0,
            weights: proj.1,
            bias: proj.2,
            activation,
            projection: None,
        },
    )?;
    let (last_rescale, add2, rounded_node, last_nodes) = super::block_output::build(
        &mut graph,
        &mut spec,
        shared_input,
        mlp_proj_output,
        proj.0,
        output_rounding,
        output_range_strategy,
    )?;
    let mut dependencies = vec![
        (add2, last_rescale),
        (add2, ln2_rescale),
        (last_rescale, mlp_proj),
        (mlp_proj, gelu),
        (gelu, mlp),
        (mlp, ln2),
        (linear, view),
        (residual, linear),
        (ln2_rescale, residual),
        (ln2, ln2_rescale),
    ];
    if let Some(rescale) = rescale {
        dependencies.extend([(view, rescale), (rescale, upstream)]);
    } else {
        dependencies.push((view, upstream));
    }
    let mut outputs = std::collections::HashMap::new();
    let mut inputs = std::collections::HashMap::new();
    for (consumer, producer) in dependencies {
        let from = if let Some(&p) = outputs.get(&consumer) {
            p
        } else {
            let p = graph
                .add_port(Port {
                    node: consumer,
                    kind: EdgeKind::Transcript,
                    direction: Direction::Output,
                })
                .map_err(|_| "projection transcript output")?;
            outputs.insert(consumer, p);
            p
        };
        let to = if let Some(&p) = inputs.get(&producer) {
            p
        } else {
            let p = graph
                .add_port(Port {
                    node: producer,
                    kind: EdgeKind::Transcript,
                    direction: Direction::Input,
                })
                .map_err(|_| "projection transcript input")?;
            inputs.insert(producer, p);
            p
        };
        graph
            .add_edge(Edge {
                from,
                to,
                kind: EdgeKind::Transcript,
            })
            .map_err(|_| "projection transcript edge")?;
    }
    let mut nodes = spec.node_configs.nodes().to_vec();
    if let Some(rescale) = rescale {
        nodes.push(NodeConfig {
            instance: rescale.0 as u64,
            relation: "context-floor-rescale-virtual-quotient-v2".into(),
            parameters: vec![
                (
                    "shift".into(),
                    Parameter::Unsigned(u64::from(precision.rescale_shift)),
                ),
                (
                    "numerator_bits".into(),
                    Parameter::Unsigned(u64::from(precision.numerator_bits)),
                ),
                (
                    "quotient_bits".into(),
                    Parameter::Unsigned(u64::from(precision.quotient_bits)),
                ),
            ],
        });
    }
    nodes.push(NodeConfig {
        instance: view.0 as u64,
        relation: "head-concat-blocked-view-v1".into(),
        parameters: vec![
            ("heads".into(), Parameter::Unsigned(12)),
            ("head_dimension".into(), Parameter::Unsigned(64)),
            ("tokens".into(), Parameter::Unsigned(av.tokens as u64)),
        ],
    });
    nodes.push(residual_config);
    nodes.extend(ln2_nodes);
    nodes.push(mlp_config);
    nodes.push(gelu_config);
    nodes.push(mlp_proj_config);
    nodes.extend(last_nodes);
    nodes.push(NodeConfig {
        instance: linear.0 as u64,
        relation: "linear-direct-claim-static-column-bound-v2".into(),
        parameters: vec![
            (
                "input_fraction".into(),
                Parameter::Unsigned(u64::from(c.input_fraction_bits)),
            ),
            (
                "weight_fraction".into(),
                Parameter::Unsigned(u64::from(c.weight_fraction_bits)),
            ),
            (
                "output_fraction".into(),
                Parameter::Unsigned(u64::from(c.output_fraction_bits)),
            ),
            (
                "quality_numerator".into(),
                Parameter::Unsigned(c.quality_budget_numerator),
            ),
            (
                "quality_denominator".into(),
                Parameter::Unsigned(c.quality_budget_denominator),
            ),
            ("input_bound".into(), Parameter::Signed(c.input.max)),
            ("output_bound".into(), Parameter::Signed(bound)),
        ],
    });
    spec.node_configs = FrozenNodeConfigs::compile(nodes).map_err(|_| "projection node config")?;
    spec.static_commitments
        .extend(bincode::serialize(&(weight_roots, bias_roots)).map_err(|_| "projection roots")?);
    let (wd, bd) = op
        .static_parameter_digests()
        .ok_or("projection static digest")?;
    spec.rules.extend(wd);
    spec.rules.extend(bd);
    if rescale.is_some() {
        spec.relation_versions
            .extend(b";context-floor-virtual-quotient-v2");
    } else {
        spec.relation_versions.extend(b";context-direct-view-v1");
    }
    spec.relation_versions
        .extend(b";blocked-head-view-v1;projection-configured-valid-prefix-direct-v3;residual-scaled-shared-input-v1");
    spec.approved_graph = graph.canonical_topology();
    graph
        .freeze_data_shapes(&mut spec)
        .map_err(|_| "projection graph shapes")?;
    Ok((
        spec.id().map_err(|_| "projection dag")?,
        residual_output,
        gelu_output,
        shared_input,
        rounded_node,
    ))
}

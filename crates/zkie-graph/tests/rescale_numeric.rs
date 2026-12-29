use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_core::protocols::division::constant_floor::Config;
use zkie_graph::{
    builder::Builder,
    node::{
        config::{FrozenNodeConfigs, NodeConfig, Parameter},
        op_node::rescale::Conversion,
    },
    numeric::{
        bounds::Bound,
        contract::{
            CompiledSpec, Conversion as PortConversion, ErrorBudget, NumericPort, Rounding,
        },
    },
    plan::{
        execution::{Phase, Program, Slot},
        runtime::{ComputeState, Plan, State, Witness},
    },
};
fn construct(spec: Option<&CompiledSpec>) -> (Plan, Slot, Slot) {
    let mut b = Builder::new();
    let x = b.terminal();
    let source = b.add_op(x, x).unwrap();
    let cfg = Config {
        offset: 0,
        shift: 4,
        numerator_min: -1024,
        numerator_bits: 11,
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        quotient_min: -64,
        quotient_bits: 7,
    };
    let down = b
        .rescale(source, 12, 8, Conversion::FloorDown(cfg))
        .unwrap();
    assert_eq!(
        down,
        b.rescale(source, 12, 8, Conversion::FloorDown(cfg))
            .unwrap()
    );
    let branch = b.add_op(source, source).unwrap();
    let branch = b
        .rescale(branch, 12, 8, Conversion::FloorDown(cfg))
        .unwrap();
    let pair = b.add_op(down, down).unwrap();
    let out = b.add_op(pair, branch).unwrap();
    let p = match spec {
        Some(spec) => b.finish_numeric(out, spec).unwrap(),
        None => b.finish(out, true).unwrap(),
    };
    (p, x, out)
}
fn fixture_spec(plan: &Plan, x: Slot) -> CompiledSpec {
    let mut bounds = HashMap::from([(
        x,
        Bound {
            lo: -128,
            hi: 127,
            frac: 12,
        },
    )]);
    let nodes = plan.numeric_nodes().unwrap();
    for (out, inputs, _) in &nodes {
        if inputs.is_empty() {
            continue;
        }
        let values: Vec<_> = inputs.iter().map(|i| bounds[i]).collect();
        bounds.insert(*out, plan.infer_numeric_bound(*out, &values).unwrap());
    }
    let fixed = |b: Bound| Parameter::Fixed {
        total_bits: 62,
        fraction_bits: b.frac,
        min: b.lo as i64,
        max: b.hi as i64,
        rounding: Rounding::Exact,
    };
    let configs = nodes
        .iter()
        .map(|(out, inputs, version)| {
            let mut params = vec![("output".into(), fixed(bounds[out]))];
            params.extend(
                inputs
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (format!("input-{i}"), fixed(bounds[s]))),
            );
            NodeConfig {
                instance: out.0 as u64,
                relation: String::from_utf8(version.to_vec()).unwrap(),
                parameters: params,
            }
        })
        .collect();
    let ports: Vec<_> = plan
        .numeric_port_slots()
        .unwrap()
        .into_iter()
        .map(|(node, port, slot)| {
            let b = bounds[&slot];
            NumericPort {
                node,
                port,
                shape: vec![256],
                valid_shape: vec![256],
                encoding: "mle-little-endian".into(),
                min: b.lo as i64,
                max: b.hi as i64,
                total_bits: 62,
                fraction_bits: b.frac,
                zero_point: 0,
                rounding: Rounding::Exact,
                conversion: PortConversion::Identity,
                budget: ErrorBudget {
                    reference: "integer".into(),
                    metric: "exact".into(),
                    aggregation: "element".into(),
                    domain: "bounded input".into(),
                    numerator: 0,
                    denominator: 1,
                    worst_case: true,
                },
                evidence: "test inputs".into(),
            }
        })
        .collect();
    CompiledSpec {
        shape_authority: None,
        approved_graph: plan.topology_bytes().unwrap(),
        model: b"numeric-rescale-test".to_vec(),
        relation_versions: plan.relation_versions().unwrap(),
        static_commitments: b"test".to_vec(),
        rules: b"euclidean-floor".to_vec(),
        node_configs: FrozenNodeConfigs::compile(configs).unwrap(),
        data_nodes: plan.data_specs(&ports).unwrap(),
        ports,
    }
}
fn compute(
    p: &Program<ComputeState, &'static str>,
    s: &mut ComputeState,
    phase: Phase,
) -> Result<(), &'static str> {
    for &id in p.order() {
        p.run_node(id, phase, s).map_err(|_| "compute")?;
    }
    Ok(())
}
fn drive<'a>(
    p: &Program<State<'a>, &'static str>,
    s: &mut State<'a>,
    phase: Phase,
) -> Result<(), &'static str> {
    for &id in p.order() {
        p.run_node(id, phase, s).map_err(|_| "proof")?;
    }
    Ok(())
}
fn signed(x: i64) -> Scalar {
    if x < 0 {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    } else {
        Scalar::new(x as u64)
    }
}
#[test]
fn frozen_mixed_precision_branch_proves_and_binds_configuration() {
    let (template, x, _) = construct(None);
    let spec = fixture_spec(&template, x);
    let (plan, x, out) = construct(Some(&spec));
    let source: Vec<_> = (0..256).map(|i| i as i64 - 128).collect();
    let values: Vec<_> = source.iter().copied().map(signed).collect();
    let expected: Vec<_> = source
        .iter()
        .map(|x| signed(2 * (2 * x).div_euclid(16) + (4 * x).div_euclid(16)))
        .collect();
    let tables = plan
        .compute_from_terminals(&[(x, &values)], compute)
        .unwrap();
    assert_eq!(tables[&out], expected);
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let (root, opening) = backend.commit(&values, &mut backend.context()).unwrap();
    let roots = HashMap::from([(x, root)]);
    let witness = Witness {
        tables: tables.iter().map(|(s, v)| (*s, v.as_slice())).collect(),
        openings: HashMap::from([(x, opening)]),
    };
    let proof = plan
        .clone()
        .prove(&backend, &roots, witness, &expected, drive)
        .unwrap();
    plan.clone()
        .verify(&backend, &roots, &expected, &proof, drive)
        .unwrap();
    let mut wrong = expected.clone();
    wrong[0] += Scalar::new(1);
    assert!(plan
        .clone()
        .verify(&backend, &roots, &wrong, &proof, drive)
        .is_err());
    let other: Vec<_> = values.iter().map(|v| *v + Scalar::new(1)).collect();
    let (wrong_root, _) = backend.commit(&other, &mut backend.context()).unwrap();
    assert!(plan
        .clone()
        .verify(
            &backend,
            &HashMap::from([(x, wrong_root)]),
            &expected,
            &proof,
            drive
        )
        .is_err());
    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    {
        let bytes = proof.to_bytes().unwrap();
        let mut omitted = zkie_graph::plan::runtime::Proof::from_bytes(&bytes).unwrap();
        omitted.research_omit_item(0).unwrap();
        assert!(plan
            .clone()
            .verify(&backend, &roots, &expected, &omitted, drive)
            .is_err());
        let mut replaced = zkie_graph::plan::runtime::Proof::from_bytes(&bytes).unwrap();
        replaced.research_replace_item(0, 1).unwrap();
        assert!(plan
            .clone()
            .verify(&backend, &roots, &expected, &replaced, drive)
            .is_err());
    }
    let mut changed = spec.clone();
    changed.model.push(0);
    assert_ne!(spec.id().unwrap(), changed.id().unwrap());
    assert!(construct(Some(&changed))
        .0
        .verify(&backend, &roots, &expected, &proof, drive)
        .is_err());
}

mod support;

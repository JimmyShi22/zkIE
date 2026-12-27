use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
use zkie_graph::numeric::contract::{
    CompiledSpec, Conversion, DataSource, DataSpec, ErrorBudget, NumericPort, Rounding,
};
use zkie_graph::port::{ComputeRole, NumericBinding};
use zkie_graph::{Direction, Edge, EdgeKind, Graph, NodeKind, Port};

fn fixture() -> (Graph, CompiledSpec) {
    let mut graph = Graph::default();
    let data = graph.add_node(NodeKind::Data);
    let a = graph.add_node(NodeKind::Op);
    let b = graph.add_node(NodeKind::Op);
    let mut ports = Vec::new();
    for op in [a, b] {
        let use_port = graph
            .add_port(Port {
                node: op,
                kind: EdgeKind::Claim,
                direction: Direction::Output,
            })
            .unwrap();
        let data_port = graph
            .add_port(Port {
                node: data,
                kind: EdgeKind::Claim,
                direction: Direction::Input,
            })
            .unwrap();
        graph
            .add_edge(Edge {
                from: use_port,
                to: data_port,
                kind: EdgeKind::Claim,
            })
            .unwrap();
        graph
            .add_numeric_binding(NumericBinding {
                op_port: use_port,
                data,
                role: ComputeRole::Read,
            })
            .unwrap();
        for (node, port, min, max) in [(op, use_port, -110, 110), (data, data_port, -100, 100)] {
            ports.push(NumericPort {
                node: node.0 as u64,
                port: port.0 as u64,
                shape: vec![4, 64],
                valid_shape: vec![4, 64],
                encoding: "mle-little-endian".into(),
                min,
                max,
                total_bits: 16,
                fraction_bits: 12,
                zero_point: 0,
                rounding: Rounding::Exact,
                conversion: Conversion::Identity,
                budget: ErrorBudget {
                    reference: "fixture".into(),
                    metric: "exact".into(),
                    aggregation: "item".into(),
                    domain: "test".into(),
                    numerator: 0,
                    denominator: 1,
                    worst_case: true,
                },
                evidence: "fixture".into(),
            });
        }
    }
    let node_configs = FrozenNodeConfigs::compile(vec![NodeConfig {
        instance: 0,
        relation: "fixture".into(),
        parameters: vec![("value".into(), Parameter::Unsigned(1))],
    }])
    .unwrap();
    let spec = CompiledSpec {
        shape_authority: None,
        approved_graph: graph.canonical_topology(),
        model: vec![1],
        relation_versions: vec![1],
        static_commitments: vec![1],
        rules: vec![1],
        node_configs,
        data_nodes: vec![DataSpec {
            node: data.0 as u64,
            source: DataSource::Dynamic,
            shape: vec![4, 64],
            valid_shape: vec![4, 64],
            encoding: "mle-little-endian".into(),
            total_bits: 16,
            fraction_bits: 12,
            zero_point: 0,
            min: -100,
            max: 100,
            rounding: Rounding::Exact,
        }],
        ports,
    };
    (graph, spec)
}
#[test]
fn shared_data_accepts_compatible_port_contracts_and_rejects_different_representations() {
    let (graph, spec) = fixture();
    assert!(graph.validate().is_ok());
    assert!(graph.validate_numeric_ports(&spec).is_ok());
    let original = spec.id().unwrap();
    let mut bad = spec.clone();
    bad.ports[2].shape = vec![8, 32];
    bad.ports[2].valid_shape = vec![8, 32];
    assert!(graph.validate_numeric_ports(&bad).is_err());
    assert_ne!(original, bad.id().unwrap());
    let mut bad = spec.clone();
    bad.ports[2].valid_shape = vec![4, 1];
    assert!(graph.validate_numeric_ports(&bad).is_err());
    let mut bad = spec.clone();
    bad.ports[2].fraction_bits = 8;
    assert!(graph.validate_numeric_ports(&bad).is_err());
    let mut bad = spec.clone();
    bad.ports[2].min = -99;
    assert!(graph.validate_numeric_ports(&bad).is_err());
    let mut allowed = spec.clone();
    allowed.ports[2].budget.numerator = 1;
    assert!(graph.validate_numeric_ports(&allowed).is_ok());
}
#[test]
fn bad_or_duplicate_data_bindings_are_rejected() {
    let (mut graph, _) = fixture();
    let binding = graph.numeric_bindings().next().unwrap();
    assert!(graph.add_numeric_binding(binding).is_err());
    let wrong = graph.add_node(NodeKind::Data);
    let port = graph
        .add_port(Port {
            node: zkie_graph::NodeId(1),
            kind: EdgeKind::Claim,
            direction: Direction::Output,
        })
        .unwrap();
    graph
        .add_numeric_binding(NumericBinding {
            op_port: port,
            data: wrong,
            role: ComputeRole::Read,
        })
        .unwrap();
    assert!(graph.validate().is_err());
}

#[test]
fn v15_data_node_owns_shape_and_ports_are_derived() {
    let (graph, mut spec) = fixture();
    graph.freeze_data_shapes(&mut spec).unwrap();
    let id = spec.id().unwrap();
    let mut bad = spec.clone();
    bad.ports[0].shape = vec![8, 32];
    bad.ports[0].valid_shape = vec![8, 32];
    assert!(bad.id().is_err());
    assert!(graph.validate_numeric_ports(&bad).is_err());
    let mut bad = spec.clone();
    bad.shape_authority.as_mut().unwrap()[0].1 = 999;
    assert!(bad.id().is_err());
    let mut changed = spec.clone();
    changed.data_nodes[0].shape = vec![8, 32];
    changed.data_nodes[0].valid_shape = vec![8, 32];
    for p in &mut changed.ports {
        p.shape = vec![8, 32];
        p.valid_shape = vec![8, 32];
    }
    assert!(graph.validate_numeric_ports(&changed).is_ok());
    assert_ne!(id, changed.id().unwrap());
    let mut reordered = spec.clone();
    reordered.shape_authority.as_mut().unwrap().reverse();
    assert_eq!(id, reordered.id().unwrap());
}

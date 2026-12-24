use zkie_graph::{Direction, Edge, EdgeKind, Graph, NodeKind, Port};
#[test]
fn committed_claims_flow_from_operators_to_authenticating_data() {
    let mut g = Graph::default();
    let input = g.add_node(NodeKind::Data);
    let op = g.add_node(NodeKind::Op);
    let result = g.add_node(NodeKind::Data);
    let transcript = g.add_node(NodeKind::Data);
    let mut edge = |a, b, kind| {
        let from = g
            .add_port(Port {
                node: a,
                kind,
                direction: Direction::Output,
            })
            .unwrap();
        let to = g
            .add_port(Port {
                node: b,
                kind,
                direction: Direction::Input,
            })
            .unwrap();
        g.add_edge(Edge { from, to, kind }).unwrap();
        (from, to)
    };
    let (a, b) = edge(input, op, EdgeKind::Claim);
    let (c, d) = edge(op, result, EdgeKind::Claim);
    edge(transcript, op, EdgeKind::Transcript);
    let (proof, map, order) = g.committed_claim_orientation().unwrap();
    proof.validate_verifier_order(&order).unwrap();
    assert!(proof.edges().any(|e| e.from == map[&b] && e.to == map[&a]));
    assert!(proof.edges().any(|e| e.from == map[&c] && e.to == map[&d]));
    for e in proof.edges().filter(|e| e.kind == EdgeKind::Claim) {
        assert_eq!(
            proof.node_kind(proof.port(e.from).unwrap().node),
            Some(NodeKind::Op)
        );
        assert_eq!(
            proof.node_kind(proof.port(e.to).unwrap().node),
            Some(NodeKind::Data)
        );
    }
    assert_ne!(g.canonical_topology(), proof.canonical_topology());
}
#[test]
fn ambiguous_data_to_data_claim_is_rejected() {
    let mut g = Graph::default();
    let a = g.add_node(NodeKind::Data);
    let b = g.add_node(NodeKind::Data);
    let x = g
        .add_port(Port {
            node: a,
            kind: EdgeKind::Claim,
            direction: Direction::Output,
        })
        .unwrap();
    let y = g
        .add_port(Port {
            node: b,
            kind: EdgeKind::Claim,
            direction: Direction::Input,
        })
        .unwrap();
    assert!(g
        .add_edge(Edge {
            from: x,
            to: y,
            kind: EdgeKind::Claim
        })
        .is_err());
}

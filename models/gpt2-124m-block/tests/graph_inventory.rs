//! Structural inventory for the real 64-token Q12 fixture.
use zkie_gpt2_124m_block::{
    config::q12_config,
    graph::{build, Kind, Layout},
};
use zkie_graph::EdgeKind;

#[test]
fn tensor_internal_graph_inventory() {
    let layout = Layout::new(64, 768).unwrap();
    let mut kinds = vec![Kind::Mean, Kind::Scale];
    kinds.extend((0..layout.chunks).map(Kind::Output));
    let (mut nodes, mut claim_edges, mut transcript_edges, mut numeric_ports, mut bindings) =
        (0, 0, 0, 0, 0);
    for kind in kinds {
        let built = build(layout, kind, q12_config(), None).unwrap();
        let graph = built.plan.proof_graph_layout().unwrap();
        let n = built.plan.numeric_nodes().unwrap().len();
        let c = graph.edges().filter(|e| e.kind == EdgeKind::Claim).count();
        let t = graph
            .edges()
            .filter(|e| e.kind == EdgeKind::Transcript)
            .count();
        let p = built.plan.numeric_port_slots().unwrap().len();
        let b = graph.numeric_bindings().count();
        assert_eq!(p, 2 * c);
        assert_eq!(b, c);
        println!(
            "{kind:?}: nodes={n} claim_edges={c} transcript_edges={t} claim_ports={p} bindings={b}"
        );
        nodes += n;
        claim_edges += c;
        transcript_edges += t;
        numeric_ports += p;
        bindings += b;
    }
    println!("total: nodes={nodes} claim_edges={claim_edges} transcript_edges={transcript_edges} claim_ports={numeric_ports} bindings={bindings}");
}

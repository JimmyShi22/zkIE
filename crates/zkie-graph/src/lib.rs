//! Structural validation only. Validation does not establish proof soundness.
use std::collections::{HashSet, VecDeque};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct NodeId(pub usize);
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PortId(pub usize);
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NodeKind { Data, Op }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DataKind { Static, Dynamic, Virtual }
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EdgeKind { Claim, Transcript }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Direction { Input, Output }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Port { pub node: NodeId, pub kind: EdgeKind, pub direction: Direction }
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Edge { pub from: PortId, pub to: PortId, pub kind: EdgeKind }
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GraphError { InvalidNode, InvalidPort, DirectionMismatch, KindMismatch, InvalidClaimEndpoints, InvalidTranscriptTarget, DuplicateTranscriptPort, DuplicateEdge, Cycle }
#[derive(Default)]
pub struct Graph { nodes: Vec<NodeKind>, ports: Vec<Port>, edges: Vec<Edge> }
impl Graph {
    /// Node IDs are local to this graph; this query does not authenticate data.
    pub fn node_kind(&self, id: NodeId) -> Option<NodeKind> {
        self.nodes.get(id.0).copied()
    }
    pub fn add_node(&mut self, kind: NodeKind) -> NodeId {
        let id = NodeId(self.nodes.len()); self.nodes.push(kind); id
    }
    pub fn add_port(&mut self, port: Port) -> Result<PortId, GraphError> {
        if port.node.0 >= self.nodes.len() { return Err(GraphError::InvalidNode); }
        if self.nodes[port.node.0] == NodeKind::Op && port.kind == EdgeKind::Transcript
            && self.ports.iter().any(|p| p.node == port.node && p.kind == port.kind && p.direction == port.direction)
        { return Err(GraphError::DuplicateTranscriptPort); }
        let id = PortId(self.ports.len()); self.ports.push(port); Ok(id)
    }
    pub fn add_edge(&mut self, edge: Edge) -> Result<(), GraphError> {
        self.check_edge(edge)?;
        if self.edges.contains(&edge) { return Err(GraphError::DuplicateEdge); }
        self.edges.push(edge); Ok(())
    }
    fn check_edge(&self, edge: Edge) -> Result<(), GraphError> {
        let a = self.ports.get(edge.from.0).ok_or(GraphError::InvalidPort)?;
        let b = self.ports.get(edge.to.0).ok_or(GraphError::InvalidPort)?;
        if a.direction != Direction::Output || b.direction != Direction::Input { return Err(GraphError::DirectionMismatch); }
        if a.kind != edge.kind || b.kind != edge.kind { return Err(GraphError::KindMismatch); }
        if edge.kind == EdgeKind::Claim && self.nodes[a.node.0] == self.nodes[b.node.0] { return Err(GraphError::InvalidClaimEndpoints); }
        if edge.kind == EdgeKind::Transcript && self.nodes[b.node.0] != NodeKind::Op { return Err(GraphError::InvalidTranscriptTarget); }
        Ok(())
    }
    /// Check endpoints and acyclicity over the union of both dependency types.
    /// This cannot validate protocol security, claims, or terminal bindings.
    pub fn validate(&self) -> Result<(), GraphError> {
        let mut seen = HashSet::new();
        let mut degree = vec![0usize; self.nodes.len()];
        let mut next = vec![Vec::new(); self.nodes.len()];
        for &edge in &self.edges {
            self.check_edge(edge)?;
            if !seen.insert(edge) { return Err(GraphError::DuplicateEdge); }
            let a = self.ports[edge.from.0].node.0; let b = self.ports[edge.to.0].node.0;
            degree[b] += 1; next[a].push(b);
        }
        let mut queue: VecDeque<_> = degree.iter().enumerate().filter_map(|(i, d)| (*d == 0).then_some(i)).collect();
        let mut visited = 0;
        while let Some(i) = queue.pop_front() {
            visited += 1;
            for &j in &next[i] { degree[j] -= 1; if degree[j] == 0 { queue.push_back(j); } }
        }
        if visited == self.nodes.len() { Ok(()) } else { Err(GraphError::Cycle) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn port(g: &mut Graph, n: NodeId, kind: EdgeKind, direction: Direction) -> PortId {
        g.add_port(Port { node: n, kind, direction }).unwrap()
    }
    #[test] fn accepts_acyclic_claim_and_transcript_dependencies() {
        let mut g = Graph::default(); let d = g.add_node(NodeKind::Data); let o = g.add_node(NodeKind::Op);
        let a = port(&mut g,d,EdgeKind::Claim,Direction::Output); let b = port(&mut g,o,EdgeKind::Claim,Direction::Input);
        let c = port(&mut g,d,EdgeKind::Transcript,Direction::Output); let e = port(&mut g,o,EdgeKind::Transcript,Direction::Input);
        g.add_edge(Edge { from:a,to:b,kind:EdgeKind::Claim }).unwrap(); g.add_edge(Edge { from:c,to:e,kind:EdgeKind::Transcript }).unwrap();
        assert_eq!(g.validate(),Ok(()));
    }
    #[test] fn rejects_joint_cycle() {
        let mut g=Graph::default(); let d=g.add_node(NodeKind::Data); let o=g.add_node(NodeKind::Op);
        let a=port(&mut g,d,EdgeKind::Transcript,Direction::Output); let b=port(&mut g,o,EdgeKind::Transcript,Direction::Input);
        let c=port(&mut g,o,EdgeKind::Claim,Direction::Output); let e=port(&mut g,d,EdgeKind::Claim,Direction::Input);
        g.add_edge(Edge {from:a,to:b,kind:EdgeKind::Transcript}).unwrap(); g.add_edge(Edge {from:c,to:e,kind:EdgeKind::Claim}).unwrap();
        assert_eq!(g.validate(),Err(GraphError::Cycle));
    }
    #[test] fn rejects_bad_endpoints_and_duplicate() {
        let mut g=Graph::default(); let d=g.add_node(NodeKind::Data); let o=g.add_node(NodeKind::Op);
        assert_eq!(g.add_port(Port {node:NodeId(99),kind:EdgeKind::Claim,direction:Direction::Input}),Err(GraphError::InvalidNode));
        let a=port(&mut g,d,EdgeKind::Claim,Direction::Output); let b=port(&mut g,o,EdgeKind::Claim,Direction::Input);
        assert_eq!(g.add_edge(Edge {from:PortId(99),to:b,kind:EdgeKind::Claim}),Err(GraphError::InvalidPort));
        assert_eq!(g.add_edge(Edge {from:b,to:a,kind:EdgeKind::Claim}),Err(GraphError::DirectionMismatch));
        assert_eq!(g.add_edge(Edge {from:a,to:b,kind:EdgeKind::Transcript}),Err(GraphError::KindMismatch));
        let e=Edge {from:a,to:b,kind:EdgeKind::Claim};g.add_edge(e).unwrap();assert_eq!(g.add_edge(e),Err(GraphError::DuplicateEdge));
    }
    #[test] fn rejects_transcript_to_data_and_claim_between_ops() {
        let mut g=Graph::default();let d=g.add_node(NodeKind::Data);let a=g.add_node(NodeKind::Op);let b=g.add_node(NodeKind::Op);
        let x=port(&mut g,a,EdgeKind::Transcript,Direction::Output);let y=port(&mut g,d,EdgeKind::Transcript,Direction::Input);
        assert_eq!(g.add_edge(Edge {from:x,to:y,kind:EdgeKind::Transcript}),Err(GraphError::InvalidTranscriptTarget));
        let x=port(&mut g,a,EdgeKind::Claim,Direction::Output);let y=port(&mut g,b,EdgeKind::Claim,Direction::Input);
        assert_eq!(g.add_edge(Edge {from:x,to:y,kind:EdgeKind::Claim}),Err(GraphError::InvalidClaimEndpoints));
    }
    #[test] fn op_transcript_ports_are_unique_but_allow_fan_in_and_out() {
        let mut g = Graph::default();
        let a = g.add_node(NodeKind::Data); let b = g.add_node(NodeKind::Data);
        let op = g.add_node(NodeKind::Op); let downstream = g.add_node(NodeKind::Op);
        let out_a = port(&mut g, a, EdgeKind::Transcript, Direction::Output);
        let out_b = port(&mut g, b, EdgeKind::Transcript, Direction::Output);
        let input = port(&mut g, op, EdgeKind::Transcript, Direction::Input);
        let output = port(&mut g, op, EdgeKind::Transcript, Direction::Output);
        let dst = port(&mut g, downstream, EdgeKind::Transcript, Direction::Input);
        for from in [out_a, out_b] {
            g.add_edge(Edge { from, to: input, kind: EdgeKind::Transcript }).unwrap();
        }
        g.add_edge(Edge { from: output, to: dst, kind: EdgeKind::Transcript }).unwrap();
        let another = g.add_node(NodeKind::Op);
        let dst2 = port(&mut g, another, EdgeKind::Transcript, Direction::Input);
        g.add_edge(Edge { from: output, to: dst2, kind: EdgeKind::Transcript }).unwrap();
        for direction in [Direction::Input, Direction::Output] {
            assert_eq!(g.add_port(Port { node: op, kind: EdgeKind::Transcript, direction }),
                       Err(GraphError::DuplicateTranscriptPort));
        }
        assert_eq!(g.validate(), Ok(()));
    }

}

/// A claim is only a statement about an evaluation; it is not authenticated.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Claim<P, V> {
    pub point: P,
    pub value: V,
}

/// Evaluates verifier-owned public data at the claim point. This is a terminal
/// consistency check, not a proof of the preceding computation relation.
pub fn check_public_terminal<P, V: PartialEq, E>(
    claim: &Claim<P, V>,
    evaluate_trusted_data: impl FnOnce(&P) -> Result<V, E>,
) -> Result<bool, E> {
    Ok(evaluate_trusted_data(&claim.point)? == claim.value)
}

#[cfg(test)]
mod public_terminal_tests {
    use super::*;

    // The coefficients belong to the verifier, never to the supplied claim.
    #[test]
    fn terminal_checks_claim_against_caller_owned_public_data() {
        let coefficients = [2_i64, 3, 1];
        let eval = |x: &i64| -> Result<i64, ()> {
            Ok(coefficients.iter().rev().fold(0, |acc, c| acc * x + c))
        };
        assert_eq!(check_public_terminal(&Claim { point: 2, value: 12 }, eval), Ok(true));
        assert_eq!(check_public_terminal(&Claim { point: 2, value: 13 }, eval), Ok(false));
        assert_eq!(check_public_terminal(&Claim { point: 3, value: 12 }, eval), Ok(false));
        assert_eq!(check_public_terminal(&Claim { point: 2, value: 12 }, |_| Err::<i64, _>("bad data")), Err("bad data"));
    }
}

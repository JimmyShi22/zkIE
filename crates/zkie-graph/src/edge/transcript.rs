//! Deterministic routing of already-bound public transcript material.
//! Callers remain responsible for publishing protocol outputs only after the
//! corresponding node has executed and for choosing an approved graph.
use crate::{numeric::contract::ProofDagId, Direction, EdgeKind, Graph, NodeKind, PortId};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

pub struct Router<'a> {
    graph: &'a Graph,
    dag: ProofDagId,
    values: HashMap<PortId, Vec<u8>>,
}
impl<'a> Router<'a> {
    pub fn new(graph: &'a Graph, dag: ProofDagId) -> Result<Self, &'static str> {
        graph.validate().map_err(|_| "invalid graph")?;
        Ok(Self {
            graph,
            dag,
            values: HashMap::new(),
        })
    }
    pub fn publish(&mut self, port: PortId, value: &[u8]) -> Result<(), &'static str> {
        let p = self.graph.port(port).ok_or("unknown port")?;
        if p.kind != EdgeKind::Transcript || p.direction != Direction::Output || value.is_empty() {
            return Err("invalid output");
        }
        if self.values.contains_key(&port) {
            return Err("duplicate output");
        }
        self.values.insert(port, value.to_vec());
        Ok(())
    }
    pub fn input(&self, port: PortId) -> Result<Vec<u8>, &'static str> {
        let p = self.graph.port(port).ok_or("unknown port")?;
        if p.kind != EdgeKind::Transcript
            || p.direction != Direction::Input
            || self.graph.node_kind(p.node) != Some(NodeKind::Op)
        {
            return Err("invalid input");
        }
        let mut edges: Vec<_> = self
            .graph
            .edges()
            .filter(|e| e.kind == EdgeKind::Transcript && e.to == port)
            .collect();
        edges.sort_by_key(|e| (e.from.0, e.to.0));
        if edges.is_empty() {
            return Err("unconnected input");
        }
        let mut h = Sha256::new();
        h.update(b"zkie-transcript-route-v1");
        h.update(self.dag.0);
        h.update((p.node.0 as u64).to_le_bytes());
        h.update((port.0 as u64).to_le_bytes());
        h.update((edges.len() as u64).to_le_bytes());
        for e in edges {
            let bytes = self.values.get(&e.from).ok_or("missing upstream")?;
            h.update((e.from.0 as u64).to_le_bytes());
            h.update((e.to.0 as u64).to_le_bytes());
            h.update((bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        }
        Ok(h.finalize().to_vec())
    }
}
/// Route one previously bound source to every directly connected Op input.
/// The caller must include all required statement and commitment material in
/// the source bytes before any receiving node samples challenges.
pub fn fanout(
    graph: &Graph,
    dag: ProofDagId,
    source: crate::NodeId,
    material: &[u8],
) -> Result<HashMap<crate::NodeId, Vec<u8>>, &'static str> {
    let mut router = Router::new(graph, dag)?;
    let edges: Vec<_> = graph
        .edges()
        .filter(|e| {
            e.kind == EdgeKind::Transcript && graph.port(e.from).is_some_and(|p| p.node == source)
        })
        .collect();
    if edges.is_empty() {
        return Err("no transcript outputs");
    }
    let mut published = std::collections::HashSet::new();
    for e in &edges {
        if published.insert(e.from) {
            router.publish(e.from, material)?;
        }
    }
    let mut inputs = HashMap::new();
    for e in edges {
        let n = graph.port(e.to).ok_or("port")?.node;
        let value = router.input(e.to)?;
        if inputs.insert(n, value).is_some() {
            return Err("duplicate target");
        }
    }
    Ok(inputs)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Edge, NodeKind, Port};
    #[test]
    fn inputs_are_deterministic_and_require_each_source() {
        let mut g = Graph::default();
        let a = g.add_node(NodeKind::Data);
        let b = g.add_node(NodeKind::Data);
        let op = g.add_node(NodeKind::Op);
        let x = g
            .add_port(Port {
                node: a,
                kind: EdgeKind::Transcript,
                direction: Direction::Output,
            })
            .unwrap();
        let y = g
            .add_port(Port {
                node: b,
                kind: EdgeKind::Transcript,
                direction: Direction::Output,
            })
            .unwrap();
        let z = g
            .add_port(Port {
                node: op,
                kind: EdgeKind::Transcript,
                direction: Direction::Input,
            })
            .unwrap();
        for p in [x, y] {
            g.add_edge(Edge {
                from: p,
                to: z,
                kind: EdgeKind::Transcript,
            })
            .unwrap();
        }
        let mut r = Router::new(&g, ProofDagId([1; 32])).unwrap();
        r.publish(x, b"one").unwrap();
        assert!(r.input(z).is_err());
        r.publish(y, b"two").unwrap();
        let first = r.input(z).unwrap();
        assert_eq!(first, r.input(z).unwrap());
        assert!(r.publish(x, b"changed").is_err());
        assert_eq!(first, r.input(z).unwrap());
        let mut other = Router::new(&g, ProofDagId([2; 32])).unwrap();
        other.publish(x, b"one").unwrap();
        other.publish(y, b"two").unwrap();
        assert_ne!(first, other.input(z).unwrap());
    }
}

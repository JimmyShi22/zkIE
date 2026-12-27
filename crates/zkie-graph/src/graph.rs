//! Structural validation only. Validation does not establish proof soundness.
use crate::numeric;
use std::collections::{HashSet, VecDeque};

use crate::{Direction, Edge, EdgeKind, NodeId, NodeKind, Port, PortId};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GraphError {
    InvalidNode,
    InvalidPort,
    DirectionMismatch,
    KindMismatch,
    InvalidClaimEndpoints,
    InvalidTranscriptTarget,
    DuplicateTranscriptPort,
    DuplicateEdge,
    Cycle,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OrderError {
    Graph(GraphError),
    EmptyGraph,
    WrongLength,
    UnknownNode,
    DuplicateNode,
    DependencyViolation,
}
#[derive(Clone, Default)]
pub struct Graph {
    nodes: Vec<NodeKind>,
    ports: Vec<Port>,
    edges: Vec<Edge>,
    bindings: Vec<crate::port::NumericBinding>,
}
impl Graph {
    /// Node IDs are local to this graph; this query does not authenticate data.
    /// Read an immutable port from a verifier-owned graph.
    pub fn port(&self, id: PortId) -> Option<Port> {
        self.ports.get(id.0).copied()
    }
    pub fn node_kind(&self, id: NodeId) -> Option<NodeKind> {
        self.nodes.get(id.0).copied()
    }
    /// Returns fixed graph edges, not runtime claims or proof authentication.
    pub fn edges(&self) -> impl Iterator<Item = Edge> + '_ {
        self.edges.iter().copied()
    }
    /// Explicit compute uses; independent of proof-edge orientation.
    pub fn numeric_bindings(&self) -> impl Iterator<Item = crate::port::NumericBinding> + '_ {
        self.bindings.iter().copied()
    }
    pub fn add_numeric_binding(
        &mut self,
        binding: crate::port::NumericBinding,
    ) -> Result<(), GraphError> {
        let port = self.port(binding.op_port).ok_or(GraphError::InvalidPort)?;
        if port.kind != EdgeKind::Claim
            || self.node_kind(port.node) != Some(NodeKind::Op)
            || self.node_kind(binding.data) != Some(NodeKind::Data)
        {
            return Err(GraphError::InvalidClaimEndpoints);
        }
        if self.bindings.iter().any(|b| b.op_port == binding.op_port) {
            return Err(GraphError::DuplicateEdge);
        }
        self.bindings.push(binding);
        Ok(())
    }
    /// Versioned, deterministic encoding of this exact graph structure.
    pub fn canonical_topology(&self) -> Vec<u8> {
        let mut b = b"zkie-graph-topology-v2-port-bindings".to_vec();
        b.extend((self.nodes.len() as u64).to_le_bytes());
        for n in &self.nodes {
            b.push(match n {
                NodeKind::Data => 0,
                NodeKind::Op => 1,
            });
        }
        b.extend((self.ports.len() as u64).to_le_bytes());
        for p in &self.ports {
            b.extend((p.node.0 as u64).to_le_bytes());
            b.push(match p.kind {
                EdgeKind::Claim => 0,
                EdgeKind::Transcript => 1,
            });
            b.push(match p.direction {
                Direction::Input => 0,
                Direction::Output => 1,
            });
        }
        b.extend((self.edges.len() as u64).to_le_bytes());
        for e in &self.edges {
            b.extend((e.from.0 as u64).to_le_bytes());
            b.extend((e.to.0 as u64).to_le_bytes());
            b.push(match e.kind {
                EdgeKind::Claim => 0,
                EdgeKind::Transcript => 1,
            });
        }
        b.extend((self.bindings.len() as u64).to_le_bytes());
        for binding in &self.bindings {
            b.extend((binding.op_port.0 as u64).to_le_bytes());
            b.extend((binding.data.0 as u64).to_le_bytes());
            b.push(match binding.role {
                crate::port::ComputeRole::Read => 0,
                crate::port::ComputeRole::Write => 1,
            });
        }
        b
    }
    /// Freeze a v1.5 shape reference for every Claim port using the graph's
    /// existing bindings. Legacy per-port copies are checked, not authoritative.
    pub fn freeze_data_shapes(
        &self,
        spec: &mut numeric::contract::CompiledSpec,
    ) -> Result<(), numeric::contract::Error> {
        use numeric::contract::Error;
        let mut authority = Vec::with_capacity(spec.ports.len());
        for p in &spec.ports {
            let port = self
                .port(PortId(
                    usize::try_from(p.port).map_err(|_| Error::PortCoverage)?,
                ))
                .ok_or(Error::PortCoverage)?;
            if port.node.0 as u64 != p.node || port.kind != EdgeKind::Claim {
                return Err(Error::PortCoverage);
            }
            let data = match self.node_kind(port.node) {
                Some(NodeKind::Data) => port.node,
                Some(NodeKind::Op) => {
                    self.bindings
                        .iter()
                        .find(|b| b.op_port.0 as u64 == p.port)
                        .ok_or(Error::PortCoverage)?
                        .data
                }
                _ => return Err(Error::PortCoverage),
            };
            authority.push((p.port, data.0 as u64));
        }
        spec.shape_authority = Some(authority);
        self.validate_numeric_ports(spec)
    }
    /// Require one declared contract per Claim port, with matching node IDs.
    /// This checks coverage only; constraints must authenticate values.
    pub fn validate_numeric_ports(
        &self,
        spec: &numeric::contract::CompiledSpec,
    ) -> Result<(), numeric::contract::Error> {
        spec.id()?;
        if spec.approved_graph != self.canonical_topology() {
            return Err(numeric::contract::Error::Topology);
        }
        let expected: Vec<_> = self
            .ports
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == EdgeKind::Claim)
            .map(|(i, p)| (p.node.0 as u64, i as u64))
            .collect();
        if expected.len() != spec.ports.len()
            || expected
                .iter()
                .any(|id| !spec.ports.iter().any(|p| (p.node, p.port) == *id))
        {
            return Err(numeric::contract::Error::PortCoverage);
        }
        let mut data_specs =
            std::collections::HashMap::<NodeId, &numeric::contract::NumericPort>::new();
        for edge in self.edges.iter().filter(|e| e.kind == EdgeKind::Claim) {
            let a = spec
                .ports
                .iter()
                .find(|p| p.port == edge.from.0 as u64)
                .ok_or(numeric::contract::Error::PortCoverage)?;
            let b = spec
                .ports
                .iter()
                .find(|p| p.port == edge.to.0 as u64)
                .ok_or(numeric::contract::Error::PortCoverage)?;
            let from = self
                .port(edge.from)
                .ok_or(numeric::contract::Error::PortCoverage)?;
            let to = self
                .port(edge.to)
                .ok_or(numeric::contract::Error::PortCoverage)?;
            let (op_id, op, data_id, data) =
                match (self.node_kind(from.node), self.node_kind(to.node)) {
                    (Some(NodeKind::Op), Some(NodeKind::Data)) => (edge.from, a, to.node, b),
                    (Some(NodeKind::Data), Some(NodeKind::Op)) => (edge.to, b, from.node, a),
                    _ => return Err(numeric::contract::Error::PortCoverage),
                };
            let binding = self
                .bindings
                .iter()
                .find(|x| x.op_port == op_id && x.data == data_id)
                .ok_or(numeric::contract::Error::PortCoverage)?;
            if op.conversion != numeric::contract::Conversion::Identity
                || data.conversion != numeric::contract::Conversion::Identity
                || op.shape != data.shape
                || op.valid_shape != data.valid_shape
                || op.encoding != data.encoding
                || op.fraction_bits != data.fraction_bits
                || op.zero_point != data.zero_point
                || op.total_bits != data.total_bits
                || op.rounding != data.rounding
            {
                return Err(numeric::contract::Error::InvalidConversion);
            }
            let compatible_range = match binding.role {
                crate::port::ComputeRole::Read => op.min <= data.min && op.max >= data.max,
                crate::port::ComputeRole::Write => data.min <= op.min && data.max >= op.max,
            };
            if !compatible_range {
                return Err(numeric::contract::Error::InvalidRange);
            }
            if let Some(previous) = data_specs.insert(data_id, data) {
                if previous.shape != data.shape
                    || previous.valid_shape != data.valid_shape
                    || previous.encoding != data.encoding
                    || previous.total_bits != data.total_bits
                    || previous.fraction_bits != data.fraction_bits
                    || previous.zero_point != data.zero_point
                    || previous.rounding != data.rounding
                    || previous.min != data.min
                    || previous.max != data.max
                {
                    return Err(numeric::contract::Error::InvalidConversion);
                }
            }
        }
        if data_specs.len() != spec.data_nodes.len() {
            return Err(numeric::contract::Error::PortCoverage);
        }
        for (node, port) in data_specs {
            use numeric::contract::DataSource;
            let data = spec
                .data_nodes
                .iter()
                .find(|d| d.node == node.0 as u64)
                .ok_or(numeric::contract::Error::PortCoverage)?;
            if data.shape != port.shape
                || data.valid_shape != port.valid_shape
                || data.encoding != port.encoding
                || data.total_bits != port.total_bits
                || data.fraction_bits != port.fraction_bits
                || data.zero_point != port.zero_point
                || data.min != port.min
                || data.max != port.max
                || data.rounding != port.rounding
            {
                return Err(numeric::contract::Error::InvalidConversion);
            }
            let writers: Vec<_> = self
                .bindings
                .iter()
                .filter(|b| b.data == node && b.role == crate::port::ComputeRole::Write)
                .collect();
            match data.source {
                DataSource::Static
                | DataSource::Dynamic
                | DataSource::Public
                | DataSource::Deferred
                    if writers.is_empty() => {}
                DataSource::Virtual { producer_port }
                    if writers.len() == 1 && writers[0].op_port.0 as u64 == producer_port => {}
                _ => return Err(numeric::contract::Error::PortCoverage),
            }
        }
        Ok(())
    }
    /// Build a committed-boundary proof graph: every Claim flows from its
    /// operator to the Static or Dynamic data node authenticating it.
    /// This orients the graph only; nodes must still generate and close every
    /// actual Claim. The returned map preserves port identity for contracts.
    pub fn committed_claim_orientation(
        &self,
    ) -> Result<
        (
            Graph,
            std::collections::HashMap<PortId, PortId>,
            Vec<NodeId>,
        ),
        GraphError,
    > {
        self.validate()?;
        let mut out = Graph::default();
        for &n in &self.nodes {
            out.add_node(n);
        }
        let mut map = std::collections::HashMap::new();
        for e in &self.edges {
            let a = self.ports[e.from.0];
            let b = self.ports[e.to.0];
            let (from, to) = if e.kind == EdgeKind::Claim {
                match (self.nodes[a.node.0], self.nodes[b.node.0]) {
                    (NodeKind::Op, NodeKind::Data) => (e.from, e.to),
                    (NodeKind::Data, NodeKind::Op) => (e.to, e.from),
                    _ => return Err(GraphError::InvalidClaimEndpoints),
                }
            } else {
                (e.from, e.to)
            };
            let mut convert = |old: PortId, direction: Direction| -> Result<PortId, GraphError> {
                if let Some(&id) = map.get(&old) {
                    if out.port(id).ok_or(GraphError::InvalidPort)?.direction != direction {
                        return Err(GraphError::DirectionMismatch);
                    }
                    return Ok(id);
                }
                let p = self.ports[old.0];
                let id = out.add_port(Port {
                    node: p.node,
                    kind: p.kind,
                    direction,
                })?;
                map.insert(old, id);
                Ok(id)
            };
            let x = convert(from, Direction::Output)?;
            let y = convert(to, Direction::Input)?;
            out.add_edge(Edge {
                from: x,
                to: y,
                kind: e.kind,
            })?;
        }
        for (i, p) in self.ports.iter().enumerate() {
            let old = PortId(i);
            if !map.contains_key(&old) {
                let id = out.add_port(*p)?;
                map.insert(old, id);
            }
        }
        for binding in &self.bindings {
            out.add_numeric_binding(crate::port::NumericBinding {
                op_port: *map.get(&binding.op_port).ok_or(GraphError::InvalidPort)?,
                data: binding.data,
                role: binding.role,
            })?;
        }
        out.validate()?;
        let mut degree = vec![0usize; out.nodes.len()];
        let mut next = vec![Vec::new(); out.nodes.len()];
        for edge in &out.edges {
            let a = out.ports[edge.from.0].node.0;
            let b = out.ports[edge.to.0].node.0;
            degree[b] += 1;
            next[a].push(b);
        }
        let mut queue: VecDeque<_> = degree
            .iter()
            .enumerate()
            .filter_map(|(i, d)| (*d == 0).then_some(i))
            .collect();
        let mut order = Vec::new();
        while let Some(i) = queue.pop_front() {
            order.push(NodeId(i));
            for &j in &next[i] {
                degree[j] -= 1;
                if degree[j] == 0 {
                    queue.push_back(j);
                }
            }
        }
        out.validate_verifier_order(&order)
            .map_err(|_| GraphError::Cycle)?;
        Ok((out, map, order))
    }
    /// Validate a verifier-selected fixed order against both edge types.
    /// This does not establish that transcript wiring is cryptographically sound.
    pub fn validate_verifier_order(&self, order: &[NodeId]) -> Result<(), OrderError> {
        self.validate().map_err(OrderError::Graph)?;
        if self.nodes.is_empty() {
            return Err(OrderError::EmptyGraph);
        }
        if order.len() != self.nodes.len() {
            return Err(OrderError::WrongLength);
        }
        let mut position = vec![None; self.nodes.len()];
        for (index, id) in order.iter().enumerate() {
            let slot = position.get_mut(id.0).ok_or(OrderError::UnknownNode)?;
            if slot.replace(index).is_some() {
                return Err(OrderError::DuplicateNode);
            }
        }
        for edge in &self.edges {
            let from = self.ports[edge.from.0].node.0;
            let to = self.ports[edge.to.0].node.0;
            if position[from] >= position[to] {
                return Err(OrderError::DependencyViolation);
            }
        }
        Ok(())
    }
    pub fn add_node(&mut self, kind: NodeKind) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(kind);
        id
    }
    pub fn add_port(&mut self, port: Port) -> Result<PortId, GraphError> {
        if port.node.0 >= self.nodes.len() {
            return Err(GraphError::InvalidNode);
        }
        if self.nodes[port.node.0] == NodeKind::Op
            && port.kind == EdgeKind::Transcript
            && self.ports.iter().any(|p| {
                p.node == port.node && p.kind == port.kind && p.direction == port.direction
            })
        {
            return Err(GraphError::DuplicateTranscriptPort);
        }
        let id = PortId(self.ports.len());
        self.ports.push(port);
        Ok(id)
    }
    pub fn add_edge(&mut self, edge: Edge) -> Result<(), GraphError> {
        self.check_edge(edge)?;
        if self.edges.contains(&edge) {
            return Err(GraphError::DuplicateEdge);
        }
        self.edges.push(edge);
        Ok(())
    }
    fn check_edge(&self, edge: Edge) -> Result<(), GraphError> {
        let a = self.ports.get(edge.from.0).ok_or(GraphError::InvalidPort)?;
        let b = self.ports.get(edge.to.0).ok_or(GraphError::InvalidPort)?;
        if a.direction != Direction::Output || b.direction != Direction::Input {
            return Err(GraphError::DirectionMismatch);
        }
        if a.kind != edge.kind || b.kind != edge.kind {
            return Err(GraphError::KindMismatch);
        }
        if edge.kind == EdgeKind::Claim && self.nodes[a.node.0] == self.nodes[b.node.0] {
            return Err(GraphError::InvalidClaimEndpoints);
        }
        if edge.kind == EdgeKind::Transcript && self.nodes[b.node.0] != NodeKind::Op {
            return Err(GraphError::InvalidTranscriptTarget);
        }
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
            if !seen.insert(edge) {
                return Err(GraphError::DuplicateEdge);
            }
            let a = self.ports[edge.from.0].node.0;
            let b = self.ports[edge.to.0].node.0;
            degree[b] += 1;
            next[a].push(b);
        }
        for binding in &self.bindings {
            let linked = self
                .edges
                .iter()
                .filter(|e| e.kind == EdgeKind::Claim)
                .any(|e| {
                    if e.from == binding.op_port {
                        self.port(e.to).is_some_and(|p| p.node == binding.data)
                    } else if e.to == binding.op_port {
                        self.port(e.from).is_some_and(|p| p.node == binding.data)
                    } else {
                        false
                    }
                });
            if !linked {
                return Err(GraphError::InvalidClaimEndpoints);
            }
        }
        let mut queue: VecDeque<_> = degree
            .iter()
            .enumerate()
            .filter_map(|(i, d)| (*d == 0).then_some(i))
            .collect();
        let mut visited = 0;
        while let Some(i) = queue.pop_front() {
            visited += 1;
            for &j in &next[i] {
                degree[j] -= 1;
                if degree[j] == 0 {
                    queue.push_back(j);
                }
            }
        }
        if visited == self.nodes.len() {
            Ok(())
        } else {
            Err(GraphError::Cycle)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn port(g: &mut Graph, n: NodeId, kind: EdgeKind, direction: Direction) -> PortId {
        g.add_port(Port {
            node: n,
            kind,
            direction,
        })
        .unwrap()
    }
    #[test]
    fn accepts_acyclic_claim_and_transcript_dependencies() {
        let mut g = Graph::default();
        let d = g.add_node(NodeKind::Data);
        let o = g.add_node(NodeKind::Op);
        let a = port(&mut g, d, EdgeKind::Claim, Direction::Output);
        let b = port(&mut g, o, EdgeKind::Claim, Direction::Input);
        let c = port(&mut g, d, EdgeKind::Transcript, Direction::Output);
        let e = port(&mut g, o, EdgeKind::Transcript, Direction::Input);
        g.add_edge(Edge {
            from: a,
            to: b,
            kind: EdgeKind::Claim,
        })
        .unwrap();
        g.add_edge(Edge {
            from: c,
            to: e,
            kind: EdgeKind::Transcript,
        })
        .unwrap();
        assert_eq!(g.validate(), Ok(()));
    }
    #[test]
    fn rejects_joint_cycle() {
        let mut g = Graph::default();
        let d = g.add_node(NodeKind::Data);
        let o = g.add_node(NodeKind::Op);
        let a = port(&mut g, d, EdgeKind::Transcript, Direction::Output);
        let b = port(&mut g, o, EdgeKind::Transcript, Direction::Input);
        let c = port(&mut g, o, EdgeKind::Claim, Direction::Output);
        let e = port(&mut g, d, EdgeKind::Claim, Direction::Input);
        g.add_edge(Edge {
            from: a,
            to: b,
            kind: EdgeKind::Transcript,
        })
        .unwrap();
        g.add_edge(Edge {
            from: c,
            to: e,
            kind: EdgeKind::Claim,
        })
        .unwrap();
        assert_eq!(g.validate(), Err(GraphError::Cycle));
    }
    #[test]
    fn rejects_bad_endpoints_and_duplicate() {
        let mut g = Graph::default();
        let d = g.add_node(NodeKind::Data);
        let o = g.add_node(NodeKind::Op);
        assert_eq!(
            g.add_port(Port {
                node: NodeId(99),
                kind: EdgeKind::Claim,
                direction: Direction::Input
            }),
            Err(GraphError::InvalidNode)
        );
        let a = port(&mut g, d, EdgeKind::Claim, Direction::Output);
        let b = port(&mut g, o, EdgeKind::Claim, Direction::Input);
        assert_eq!(
            g.add_edge(Edge {
                from: PortId(99),
                to: b,
                kind: EdgeKind::Claim
            }),
            Err(GraphError::InvalidPort)
        );
        assert_eq!(
            g.add_edge(Edge {
                from: b,
                to: a,
                kind: EdgeKind::Claim
            }),
            Err(GraphError::DirectionMismatch)
        );
        assert_eq!(
            g.add_edge(Edge {
                from: a,
                to: b,
                kind: EdgeKind::Transcript
            }),
            Err(GraphError::KindMismatch)
        );
        let e = Edge {
            from: a,
            to: b,
            kind: EdgeKind::Claim,
        };
        g.add_edge(e).unwrap();
        assert_eq!(g.add_edge(e), Err(GraphError::DuplicateEdge));
    }
    #[test]
    fn rejects_transcript_to_data_and_claim_between_ops() {
        let mut g = Graph::default();
        let d = g.add_node(NodeKind::Data);
        let a = g.add_node(NodeKind::Op);
        let b = g.add_node(NodeKind::Op);
        let x = port(&mut g, a, EdgeKind::Transcript, Direction::Output);
        let y = port(&mut g, d, EdgeKind::Transcript, Direction::Input);
        assert_eq!(
            g.add_edge(Edge {
                from: x,
                to: y,
                kind: EdgeKind::Transcript
            }),
            Err(GraphError::InvalidTranscriptTarget)
        );
        let x = port(&mut g, a, EdgeKind::Claim, Direction::Output);
        let y = port(&mut g, b, EdgeKind::Claim, Direction::Input);
        assert_eq!(
            g.add_edge(Edge {
                from: x,
                to: y,
                kind: EdgeKind::Claim
            }),
            Err(GraphError::InvalidClaimEndpoints)
        );
    }
    #[test]
    fn op_transcript_ports_are_unique_but_allow_fan_in_and_out() {
        let mut g = Graph::default();
        let a = g.add_node(NodeKind::Data);
        let b = g.add_node(NodeKind::Data);
        let op = g.add_node(NodeKind::Op);
        let downstream = g.add_node(NodeKind::Op);
        let out_a = port(&mut g, a, EdgeKind::Transcript, Direction::Output);
        let out_b = port(&mut g, b, EdgeKind::Transcript, Direction::Output);
        let input = port(&mut g, op, EdgeKind::Transcript, Direction::Input);
        let output = port(&mut g, op, EdgeKind::Transcript, Direction::Output);
        let dst = port(&mut g, downstream, EdgeKind::Transcript, Direction::Input);
        for from in [out_a, out_b] {
            g.add_edge(Edge {
                from,
                to: input,
                kind: EdgeKind::Transcript,
            })
            .unwrap();
        }
        g.add_edge(Edge {
            from: output,
            to: dst,
            kind: EdgeKind::Transcript,
        })
        .unwrap();
        let another = g.add_node(NodeKind::Op);
        let dst2 = port(&mut g, another, EdgeKind::Transcript, Direction::Input);
        g.add_edge(Edge {
            from: output,
            to: dst2,
            kind: EdgeKind::Transcript,
        })
        .unwrap();
        for direction in [Direction::Input, Direction::Output] {
            assert_eq!(
                g.add_port(Port {
                    node: op,
                    kind: EdgeKind::Transcript,
                    direction
                }),
                Err(GraphError::DuplicateTranscriptPort)
            );
        }
        assert_eq!(g.validate(), Ok(()));
    }
}

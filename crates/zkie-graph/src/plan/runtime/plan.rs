use super::*;
/// Constructs a reviewed, explicitly ordered proof DAG. Claims are reduced
/// independently by default; optional operator-level multi-point merging is
/// transcript-bound. Optional inactive edges require a reviewed relation that
/// verifies their condition; arbitrary conditional routing is not implemented.
#[derive(Clone)]
pub struct Plan {
    nodes: Vec<Rc<dyn Relation>>,
    root: Slot,
    roots: Vec<Slot>,
    links: Vec<(Slot, Slot)>,
    numeric_id: Option<crate::numeric::contract::ProofDagId>,
    numeric_spec: Option<crate::numeric::contract::CompiledSpec>,
    merge: bool,
    terminal_merge: bool,
    inactive: bool,
    compute_program: std::cell::OnceCell<Rc<Program<ComputeState, &'static str>>>,
    proof_layout: std::cell::OnceCell<Rc<Graph>>,
}
impl Plan {
    /// Opt in to experimental batching of claims at operator outputs. This
    /// changes the transcript; an already compiled numeric plan is rejected.
    pub fn with_claim_merging(mut self) -> Result<Self, &'static str> {
        if self.numeric_id.is_some() {
            return Err("compile numeric plan with merging");
        }
        self.merge = true;
        Ok(self)
    }
    /// Merge compatible full-domain terminal claims before the committed opening.
    /// This changes the transcript and must be frozen into the plan identity.
    pub fn with_terminal_claim_merging(mut self) -> Result<Self, &'static str> {
        if self.numeric_id.is_some() || !self.merge {
            return Err("terminal claim merge requires an unfrozen merging plan");
        }
        self.terminal_merge = true;
        Ok(self)
    }
    /// Opt in to verified per-edge inactivation in reviewed relations.
    pub fn with_runtime_inactive(mut self) -> Result<Self, &'static str> {
        if self.numeric_id.is_some() {
            return Err("compile numeric plan with inactive edges");
        }
        self.inactive = true;
        Ok(self)
    }
    /// Compute from committed terminal inputs only. Intermediate outputs cannot
    /// be supplied by the caller. This still computes field elements; it does
    /// not establish signed integer ranges or fixed-point semantics.
    pub fn compute_from_terminals(
        &self,
        inputs: &[(Slot, &[Scalar])],
        drive: impl FnOnce(
            &Program<ComputeState, &'static str>,
            &mut ComputeState,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<HashMap<Slot, Vec<Scalar>>, &'static str> {
        self.compute_traced(inputs, drive).map(|trace| trace.tables)
    }
    pub fn compute_traced(
        &self,
        inputs: &[(Slot, &[Scalar])],
        drive: impl FnOnce(
            &Program<ComputeState, &'static str>,
            &mut ComputeState,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<ComputedTrace, &'static str> {
        for &(slot, _) in inputs {
            let node = self
                .nodes
                .iter()
                .find(|n| n.output() == slot)
                .ok_or("unknown input")?;
            if node.as_ref().type_id() != std::any::TypeId::of::<Terminal>()
                && node.as_ref().type_id() != std::any::TypeId::of::<StaticTerminal>()
                && node.as_ref().type_id() != std::any::TypeId::of::<NativeTerminal>()
                && node.as_ref().type_id() != std::any::TypeId::of::<DeferredTerminal>()
            {
                return Err("input is not a terminal");
            }
        }
        self.compute_impl(inputs, drive)
    }
    /// Compile and validate the reusable Compute program once for this plan.
    pub fn prepare_compute(&self) -> Result<(), &'static str> {
        let _ = self.compute_program()?;
        Ok(())
    }
    fn compute_program(&self) -> Result<Rc<Program<ComputeState, &'static str>>, &'static str> {
        if let Some(p) = self.compute_program.get() {
            return Ok(p.clone());
        }
        // Compute reverses claim-edge direction, but derives every endpoint
        // from the same frozen proof layout used by compile/prove/verify.
        let layout = self.proof_graph_layout()?;
        let mut graph = Graph::default();
        let ids: Vec<_> = self
            .nodes
            .iter()
            .map(|n| graph.add_node(n.kind()))
            .collect();
        let mut ports = vec![Vec::new(); ids.len()];
        let mut edges = layout.edges().filter(|e| e.kind == EdgeKind::Claim);
        for (i, n) in self.nodes.iter().enumerate() {
            for child in n.inputs() {
                let edge = edges.next().ok_or("missing edge")?;
                let from = layout.port(edge.from).ok_or("port")?;
                let to = layout.port(edge.to).ok_or("port")?;
                let j = to.node.0;
                if from.node != ids[i] || self.nodes.get(j).map(|x| x.output()) != Some(child) {
                    return Err("compute layout");
                }
                let a = graph
                    .add_port(Port {
                        node: ids[j],
                        kind: EdgeKind::Claim,
                        direction: Direction::Output,
                    })
                    .map_err(|_| "port")?;
                let b = graph
                    .add_port(Port {
                        node: ids[i],
                        kind: EdgeKind::Claim,
                        direction: Direction::Input,
                    })
                    .map_err(|_| "port")?;
                graph
                    .add_edge(Edge {
                        from: a,
                        to: b,
                        kind: EdgeKind::Claim,
                    })
                    .map_err(|_| "edge")?;
                ports[j].push((a, child));
                ports[i].push((b, child));
            }
        }
        if edges.next().is_some() {
            return Err("extra edge");
        }
        let order: Vec<_> = ids.iter().rev().copied().collect();
        let entries = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                (
                    ids[i],
                    Box::new(ComputeNode {
                        index: ids.len() - 1 - i,
                        rel: n.clone(),
                        ports: ports[i].clone(),
                    })
                        as Box<dyn ExecutableNode<ComputeState, Error = &'static str>>,
                )
            })
            .collect();
        let p = Rc::new(Program::new(graph, order, entries).map_err(|_| "compute program")?);
        self.compute_program
            .set(p.clone())
            .map_err(|_| "compute program already prepared")?;
        Ok(p)
    }
    fn compute_impl(
        &self,
        inputs: &[(Slot, &[Scalar])],
        drive: impl FnOnce(
            &Program<ComputeState, &'static str>,
            &mut ComputeState,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<ComputedTrace, &'static str> {
        let p = self.compute_program()?;
        let mut lanes = inputs
            .iter()
            .map(|(_, table)| table.len())
            .max()
            .ok_or("missing terminals")?;
        for node in &self.nodes {
            if let Some(broadcast) = (node.as_ref() as &dyn Any)
                .downcast_ref::<crate::node::op_node::broadcast::Broadcast>()
            {
                let n = 1usize
                    .checked_shl(broadcast.map.tensor_variables() as u32)
                    .ok_or("broadcast shape")?;
                lanes = lanes.max(n);
            }
        }
        if zkie_core::protocols::shape::Shape::from_lanes(lanes).is_err() {
            return Err("unsupported shape");
        }
        self.validate_execution_shapes(lanes)?;
        let mut state = ComputeState {
            tables: HashMap::new(),
            prepared: std::collections::BTreeMap::new(),
            active: None,
            cursor: 0,
            bad: false,
            lanes,
        };
        for &(slot, table) in inputs {
            let node = self
                .nodes
                .iter()
                .find(|n| n.output() == slot)
                .ok_or("unknown input")?;
            let expected = if let Some(native) =
                (node.as_ref() as &dyn Any).downcast_ref::<NativeTerminal>()
            {
                1usize
                    .checked_shl(native.map.source_variables() as u32)
                    .ok_or("native shape")?
            } else {
                lanes
            };
            if table.len() != expected || state.tables.insert(slot, table.to_vec()).is_some() {
                return Err("invalid terminal");
            }
        }
        drive(&p, &mut state, Phase::Compute)?;
        if state.bad
            || state.cursor != p.order().len()
            || self
                .nodes
                .iter()
                .any(|n| !state.tables.contains_key(&n.output()))
        {
            return Err("incomplete compute");
        }
        Ok(ComputedTrace {
            tables: state.tables,
            prepared: state.prepared,
            identity: self.numeric_id,
        })
    }
    fn validate_execution_shapes(&self, lanes: usize) -> Result<(), &'static str> {
        if let Some(spec) = &self.numeric_spec {
            for (node, port, slot) in self.numeric_port_slots()? {
                let p = spec
                    .ports
                    .iter()
                    .find(|p| p.node == node && p.port == port)
                    .ok_or("numeric port")?;
                let source = self
                    .nodes
                    .iter()
                    .find(|n| n.output() == slot)
                    .ok_or("numeric source")?;
                let expected = if let Some(native) =
                    (source.as_ref() as &dyn Any).downcast_ref::<NativeTerminal>()
                {
                    1usize
                        .checked_shl(native.map.source_variables() as u32)
                        .ok_or("native shape")?
                } else {
                    lanes
                };
                let actual = p.shape.iter().try_fold(1usize, |a, &x| {
                    usize::try_from(x).ok().and_then(|v| a.checked_mul(v))
                });
                if actual != Some(expected) {
                    return Err("numeric shape");
                }
            }
        }
        Ok(())
    }
    /// Caller supplies the exact operator transcript chain. There is no transcript
    /// aggregation or forking, and an omitted/extra/reordered edge is rejected.
    pub fn new(
        nodes: Vec<Box<dyn Relation>>,
        root: Slot,
        links: Vec<(Slot, Slot)>,
    ) -> Result<Self, &'static str> {
        Self::new_multi(nodes, vec![root], links)
    }

    /// Each configured output must have at least one verifier-owned claim.
    pub fn new_multi(
        nodes: Vec<Box<dyn Relation>>,
        roots: Vec<Slot>,
        links: Vec<(Slot, Slot)>,
    ) -> Result<Self, &'static str> {
        if roots.is_empty() {
            return Err("missing roots");
        }
        let root = roots[0];
        let mut available = HashMap::new();
        for &slot in &roots {
            if available.insert(slot, 1usize).is_some() {
                return Err("duplicate root");
            }
        }
        let mut seen = HashSet::new();
        for n in &nodes {
            if !seen.insert(n.output()) {
                return Err("duplicate node output");
            }
            let count = available.remove(&n.output()).ok_or("missing output")?;
            if count == 0 {
                return Err("empty claims");
            }
            if n.inputs().is_empty()
                && !(&**n as &dyn Any).is::<Terminal>()
                && !(&**n as &dyn Any).is::<StaticTerminal>()
                && !(&**n as &dyn Any).is::<NativeTerminal>()
                && !(&**n as &dyn Any).is::<DeferredTerminal>()
                && !(&**n as &dyn Any).is::<PublicConstant>()
            {
                return Err("untrusted terminal");
            }
            for slot in n.inputs() {
                *available.entry(slot).or_insert(0) += count;
            }
        }
        if !available.is_empty() || nodes.is_empty() {
            return Err("unclosed claims");
        }
        let ops: Vec<_> = nodes
            .iter()
            .filter(|n| n.kind() == NodeKind::Op)
            .map(|n| n.output())
            .collect();
        let expected: Vec<_> = ops.windows(2).map(|w| (w[0], w[1])).collect();
        if ops.is_empty() || links != expected {
            return Err("transcript chain");
        }
        Ok(Self {
            nodes: nodes.into_iter().map(Rc::from).collect(),
            root,
            roots,
            links,
            numeric_id: None,
            numeric_spec: None,
            merge: false,
            terminal_merge: false,
            inactive: false,
            compute_program: std::cell::OnceCell::new(),
            proof_layout: std::cell::OnceCell::new(),
        })
    }
    /// Canonical structural descriptor; relation implementation identifiers
    /// remain separately verifier-reviewed and transcript-bound by each relation.
    pub fn proof_graph_layout(&self) -> Result<Graph, &'static str> {
        if let Some(graph) = self.proof_layout.get() {
            return Ok((**graph).clone());
        }
        let mut graph = Graph::default();
        let ids: Vec<_> = self
            .nodes
            .iter()
            .map(|n| graph.add_node(n.kind()))
            .collect();
        for (i, n) in self.nodes.iter().enumerate() {
            for child in n.inputs() {
                let j = self
                    .nodes
                    .iter()
                    .position(|x| x.output() == child)
                    .ok_or("child")?;
                let a = graph
                    .add_port(Port {
                        node: ids[i],
                        kind: EdgeKind::Claim,
                        direction: Direction::Output,
                    })
                    .map_err(|_| "port")?;
                let b = graph
                    .add_port(Port {
                        node: ids[j],
                        kind: EdgeKind::Claim,
                        direction: Direction::Input,
                    })
                    .map_err(|_| "port")?;
                graph
                    .add_edge(Edge {
                        from: a,
                        to: b,
                        kind: EdgeKind::Claim,
                    })
                    .map_err(|_| "edge")?;
                use crate::port::{ComputeRole, NumericBinding};
                let binding = match (n.kind(), self.nodes[j].kind()) {
                    (NodeKind::Op, NodeKind::Data) => NumericBinding {
                        op_port: a,
                        data: ids[j],
                        role: ComputeRole::Read,
                    },
                    (NodeKind::Data, NodeKind::Op) => NumericBinding {
                        op_port: b,
                        data: ids[i],
                        role: ComputeRole::Write,
                    },
                    _ => return Err("numeric binding endpoint"),
                };
                graph
                    .add_numeric_binding(binding)
                    .map_err(|_| "numeric binding")?;
            }
        }
        for &(from, to) in &self.links {
            let i = self
                .nodes
                .iter()
                .position(|n| n.output() == from)
                .ok_or("source")?;
            let j = self
                .nodes
                .iter()
                .position(|n| n.output() == to)
                .ok_or("target")?;
            let a = graph
                .add_port(Port {
                    node: ids[i],
                    kind: EdgeKind::Transcript,
                    direction: Direction::Output,
                })
                .map_err(|_| "port")?;
            let b = graph
                .add_port(Port {
                    node: ids[j],
                    kind: EdgeKind::Transcript,
                    direction: Direction::Input,
                })
                .map_err(|_| "port")?;
            graph
                .add_edge(Edge {
                    from: a,
                    to: b,
                    kind: EdgeKind::Transcript,
                })
                .map_err(|_| "edge")?;
        }
        self.proof_layout
            .set(Rc::new(graph.clone()))
            .map_err(|_| "proof layout already frozen")?;
        Ok(graph)
    }
    /// Verifier-owned slot dependencies in forward compute order.
    pub fn numeric_nodes(&self) -> Result<Vec<(Slot, Vec<Slot>, &'static [u8])>, &'static str> {
        self.nodes
            .iter()
            .rev()
            .map(|n| {
                Ok((
                    n.output(),
                    n.inputs(),
                    n.numeric_version().ok_or("missing numeric version")?,
                ))
            })
            .collect()
    }
    /// Dispatch range propagation to the actual relation instance.
    pub fn infer_numeric_bound(
        &self,
        output: Slot,
        inputs: &[crate::numeric::bounds::Bound],
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        let relation = self
            .nodes
            .iter()
            .find(|n| n.output() == output)
            .ok_or("unknown numeric node")?;
        let slots = relation.inputs();
        if slots.len() != inputs.len() {
            return Err("numeric input count");
        }
        let same_input = slots.len() > 1 && slots[0] == slots[1];
        relation.infer_numeric_bounds(inputs, same_input)
    }
    /// Resolve the exact operand position, including repeated use of one slot.
    fn numeric_port_positions(&self) -> Result<Vec<(u64, u64, Slot, String)>, &'static str> {
        let graph = self.proof_graph_layout()?;
        let mut edges = graph.edges().filter(|e| e.kind == EdgeKind::Claim);
        let mut out = Vec::new();
        for n in &self.nodes {
            for (position, child) in n.inputs().into_iter().enumerate() {
                let e = edges.next().ok_or("missing edge")?;
                let consumer = graph.port(e.from).ok_or("missing port")?;
                let producer = graph.port(e.to).ok_or("missing port")?;
                out.push((
                    consumer.node.0 as u64,
                    e.from.0 as u64,
                    child,
                    format!("input-{position}"),
                ));
                out.push((
                    producer.node.0 as u64,
                    e.to.0 as u64,
                    child,
                    "output".to_string(),
                ));
            }
        }
        if edges.next().is_some() {
            return Err("extra edge");
        }
        Ok(out)
    }
    /// Every Claim-edge endpoint and its shared value slot.
    pub fn numeric_port_slots(&self) -> Result<Vec<(u64, u64, Slot)>, &'static str> {
        Ok(self
            .numeric_port_positions()?
            .into_iter()
            .map(|(n, p, s, _)| (n, p, s))
            .collect())
    }
    /// Freeze each DataNode's origin and encoded representation from the
    /// verifier-owned relation graph and its port contracts.
    pub fn data_specs(
        &self,
        ports: &[crate::numeric::contract::NumericPort],
    ) -> Result<Vec<crate::numeric::contract::DataSpec>, &'static str> {
        use crate::numeric::contract::{DataSource, DataSpec};
        use crate::port::ComputeRole;
        let graph = self.proof_graph_layout()?;
        let mut result = Vec::new();
        for (index, relation) in self.nodes.iter().enumerate() {
            if relation.kind() != NodeKind::Data {
                continue;
            }
            let p = ports
                .iter()
                .find(|p| p.node == index as u64)
                .ok_or("data port")?;
            let writers: Vec<_> = graph
                .numeric_bindings()
                .filter(|b| b.data.0 == index && b.role == ComputeRole::Write)
                .collect();
            let source = if relation.as_ref().type_id() == std::any::TypeId::of::<Terminal>() {
                if !writers.is_empty() {
                    return Err("dynamic source");
                }
                DataSource::Dynamic
            } else if relation.as_ref().type_id() == std::any::TypeId::of::<DeferredTerminal>() {
                if !writers.is_empty() {
                    return Err("deferred source");
                }
                DataSource::Deferred
            } else if relation.as_ref().type_id() == std::any::TypeId::of::<StaticTerminal>() {
                if !writers.is_empty() {
                    return Err("static source");
                }
                DataSource::Static
            } else if (relation.as_ref() as &dyn Any).is::<PublicConstant>() {
                if !writers.is_empty() {
                    return Err("public source");
                }
                DataSource::Public
            } else if let Some(native) =
                (relation.as_ref() as &dyn Any).downcast_ref::<NativeTerminal>()
            {
                if !writers.is_empty() {
                    return Err("native source");
                }
                if native.is_static {
                    DataSource::Static
                } else {
                    DataSource::Dynamic
                }
            } else if relation.as_ref().type_id() == std::any::TypeId::of::<crate::node::Virtual>()
            {
                if writers.len() != 1 {
                    return Err("virtual source");
                }
                DataSource::Virtual {
                    producer_port: writers[0].op_port.0 as u64,
                }
            } else {
                return Err("unsupported data source");
            };
            result.push(DataSpec {
                node: index as u64,
                source,
                shape: p.shape.clone(),
                valid_shape: p.valid_shape.clone(),
                encoding: p.encoding.clone(),
                total_bits: p.total_bits,
                fraction_bits: p.fraction_bits,
                zero_point: p.zero_point,
                min: p.min,
                max: p.max,
                rounding: p.rounding,
            });
        }
        Ok(result)
    }
    pub fn topology_bytes(&self) -> Result<Vec<u8>, &'static str> {
        Ok(self.proof_graph_layout()?.canonical_topology())
    }
    /// Explicit implementation and slot ordering for the fixed graph identity.
    pub fn relation_versions(&self) -> Result<Vec<u8>, &'static str> {
        let mut b = b"zkie-relations-v2".to_vec();
        if self.merge {
            b.extend(b"-claim-merge-v1");
        }
        if self.terminal_merge {
            b.extend(b"-terminal-claim-merge-v1");
        }
        if self.inactive {
            b.extend(b"-inactive-v1");
        }
        b.extend((self.nodes.len() as u64).to_le_bytes());
        for n in &self.nodes {
            let version = n
                .numeric_version()
                .ok_or("missing numeric relation version")?;
            b.extend((version.len() as u64).to_le_bytes());
            b.extend(version);
            b.extend((n.output().0 as u64).to_le_bytes());
            let inputs = n.inputs();
            b.extend((inputs.len() as u64).to_le_bytes());
            for i in inputs {
                b.extend((i.0 as u64).to_le_bytes());
            }
            let cfg = n.numeric_configuration();
            b.extend((cfg.len() as u64).to_le_bytes());
            b.extend(cfg);
        }
        Ok(b)
    }
    /// Enforce coverage, relation versions and every numeric graph endpoint.
    fn validate_instance_configs(
        &self,
        spec: &crate::numeric::contract::CompiledSpec,
    ) -> Result<(), &'static str> {
        use crate::node::config::Parameter;
        use crate::numeric::contract::Conversion;
        let relations = self.numeric_nodes()?;
        let identities: Vec<_> = relations
            .iter()
            .map(|(slot, _, version)| (slot.0 as u64, *version))
            .collect();
        spec.node_configs
            .require_relations(&identities)
            .map_err(|_| "node configurations")?;
        for (slot, inputs, _) in &relations {
            let cfg = spec
                .node_configs
                .nodes()
                .iter()
                .find(|n| n.instance == slot.0 as u64)
                .ok_or("node configuration")?;
            self.nodes
                .iter()
                .find(|n| n.output() == *slot)
                .ok_or("node configuration")?
                .validate_numeric_instance(cfg)?;
            for name in std::iter::once("output".to_string())
                .chain((0..inputs.len()).map(|i| format!("input-{i}")))
            {
                if !cfg
                    .parameters
                    .iter()
                    .any(|(key, value)| key == &name && matches!(value, Parameter::Fixed { .. }))
                {
                    return Err("missing numeric parameter");
                }
            }
        }
        for (node, port, _child, name) in self.numeric_port_positions()? {
            let relation = self.nodes.get(node as usize).ok_or("node")?;
            let cfg = spec
                .node_configs
                .nodes()
                .iter()
                .find(|n| n.instance == relation.output().0 as u64)
                .ok_or("node configuration")?;
            let port = spec
                .ports
                .iter()
                .find(|p| p.node == node && p.port == port)
                .ok_or("port configuration")?;
            if port.zero_point != 0 || port.conversion != Conversion::Identity {
                return Err("unsupported numeric conversion");
            }
            let value = cfg
                .parameters
                .iter()
                .find(|(key, _)| key == &name)
                .map(|(_, v)| v)
                .ok_or("numeric parameter")?;
            match value {
                Parameter::Fixed {
                    total_bits,
                    fraction_bits,
                    min,
                    max,
                    rounding,
                } if *total_bits == port.total_bits
                    && *fraction_bits == port.fraction_bits
                    && *min == port.min
                    && *max == port.max
                    && *rounding == port.rounding => {}
                _ => return Err("numeric port mismatch"),
            }
        }
        Ok(())
    }
    /// EXPERIMENTAL FIELD PROOF ONLY. Binds reviewed metadata but does not
    /// enforce numeric ranges or establish any signed integer relation.
    pub fn new_numeric_experimental(
        nodes: Vec<Box<dyn Relation>>,
        root: Slot,
        links: Vec<(Slot, Slot)>,
        spec: &crate::numeric::contract::CompiledSpec,
    ) -> Result<Self, &'static str> {
        let id = spec.id().map_err(|_| "numeric spec")?;
        let mut plan = Self::new(nodes, root, links)?;
        plan.proof_graph_layout()?
            .validate_numeric_ports(spec)
            .map_err(|_| "numeric port coverage")?;
        if spec.relation_versions != plan.relation_versions()? {
            return Err("numeric relation versions");
        }
        plan.validate_instance_configs(spec)?;
        if plan.data_specs(&spec.ports)? != spec.data_nodes {
            return Err("data definitions");
        }
        plan.numeric_id = Some(id);
        plan.numeric_spec = Some(spec.clone());
        Ok(plan)
    }
    /// Construct a numeric experimental plan with merging bound to its
    /// verifier-reviewed relation descriptor and static proof DAG identity.
    pub fn new_numeric_experimental_with_merging(
        nodes: Vec<Box<dyn Relation>>,
        root: Slot,
        links: Vec<(Slot, Slot)>,
        spec: &crate::numeric::contract::CompiledSpec,
    ) -> Result<Self, &'static str> {
        Self::new_numeric_experimental_with_options(nodes, root, links, spec, true, false)
    }
    /// Both runtime policies are part of the verifier-approved numeric identity.
    pub fn new_numeric_experimental_with_options(
        nodes: Vec<Box<dyn Relation>>,
        root: Slot,
        links: Vec<(Slot, Slot)>,
        spec: &crate::numeric::contract::CompiledSpec,
        merge: bool,
        inactive: bool,
    ) -> Result<Self, &'static str> {
        let id = spec.id().map_err(|_| "numeric spec")?;
        let mut plan = Self::new(nodes, root, links)?;
        if merge {
            plan = plan.with_claim_merging()?;
        }
        if inactive {
            plan = plan.with_runtime_inactive()?;
        }
        plan.proof_graph_layout()?
            .validate_numeric_ports(spec)
            .map_err(|_| "numeric port coverage")?;
        if spec.relation_versions != plan.relation_versions()? {
            return Err("numeric relation versions");
        }
        plan.validate_instance_configs(spec)?;
        if plan.data_specs(&spec.ports)? != spec.data_nodes {
            return Err("data definitions");
        }
        plan.numeric_id = Some(id);
        plan.numeric_spec = Some(spec.clone());
        Ok(plan)
    }
    pub fn prove<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        witness: Witness<'a>,
        output: &[Scalar],
        drive: impl FnOnce(
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<Proof, &'static str> {
        let (program, mut s) = self.start(backend, roots, output, Some(witness), None, None)?;
        drive(&program, &mut s, Phase::Prove)?;
        if s.bad
            || s.cursor != program.order().len()
            || !s.no_pending_claims()
            || !s.trace.complete()
            || s.target.is_some()
            || s.handoff.is_none()
        {
            return Err("incomplete");
        }
        Ok(Proof { items: s.proof })
    }
    pub fn verify<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        output: &[Scalar],
        proof: &Proof,
        drive: impl FnOnce(
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let (program, mut s) = self.start(backend, roots, output, None, None, None)?;
        s.proof = proof.items.clone();
        if s.proof.len() != program.order().len() {
            return Err("proof length");
        }
        drive(&program, &mut s, Phase::Verify)?;
        if s.bad
            || s.cursor != program.order().len()
            || !s.no_pending_claims()
            || !s.trace.complete()
            || s.proof.iter().any(Option::is_some)
            || s.target.is_some()
            || s.handoff.is_none()
        {
            return Err("incomplete");
        }
        Ok(())
    }
    /// Close verifier-owned root claims supplied by an authenticated consumer.
    /// The caller must bind and validate the source of every claim.
    pub fn prove_claims<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        witness: Witness<'a>,
        claims: &[Claim<Vec<Scalar>, Scalar>],
        drive: impl FnOnce(
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<Proof, &'static str> {
        let (program, mut state) =
            self.start(backend, roots, &[], Some(witness), Some(claims), None)?;
        drive(&program, &mut state, Phase::Prove)?;
        if state.bad
            || state.cursor != program.order().len()
            || !state.no_pending_claims()
            || !state.trace.complete()
            || state.target.is_some()
            || state.handoff.is_none()
        {
            return Err("incomplete");
        }
        Ok(Proof { items: state.proof })
    }

    /// Verify and close all claims supplied by an authenticated consumer.
    pub fn verify_claims<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        claims: &[Claim<Vec<Scalar>, Scalar>],
        proof: &Proof,
        drive: impl FnOnce(
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let (program, mut state) = self.start(backend, roots, &[], None, Some(claims), None)?;
        state.proof = proof.items.clone();
        if state.proof.len() != program.order().len() {
            return Err("proof length");
        }
        drive(&program, &mut state, Phase::Verify)?;
        if state.bad
            || state.cursor != program.order().len()
            || !state.no_pending_claims()
            || !state.trace.complete()
            || state.proof.iter().any(Option::is_some)
            || state.target.is_some()
            || state.handoff.is_none()
        {
            return Err("incomplete");
        }
        Ok(())
    }
    /// All configured roots must be present and every leaf is closed.
    pub fn prove_multi_claims<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        witness: Witness<'a>,
        claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)],
        drive: impl FnOnce(
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<Proof, &'static str> {
        let (program, mut state) =
            self.start(backend, roots, &[], Some(witness), None, Some(claims))?;
        drive(&program, &mut state, Phase::Prove)?;
        if state.bad
            || state.cursor != program.order().len()
            || !state.no_pending_claims()
            || !state.trace.complete()
            || state.target.is_some()
            || state.handoff.is_none()
        {
            return Err("incomplete");
        }
        Ok(Proof { items: state.proof })
    }
    pub fn verify_multi_claims<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)],
        proof: &Proof,
        drive: impl FnOnce(
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let (program, mut state) = self.start(backend, roots, &[], None, None, Some(claims))?;
        state.proof = proof.items.clone();
        if state.proof.len() != program.order().len() {
            return Err("proof length");
        }
        drive(&program, &mut state, Phase::Verify)?;
        if state.bad
            || state.cursor != program.order().len()
            || !state.no_pending_claims()
            || !state.trace.complete()
            || state.proof.iter().any(Option::is_some)
            || state.target.is_some()
            || state.handoff.is_none()
        {
            return Err("incomplete");
        }
        Ok(())
    }
    /// As prove_multi_claims, also returning authenticated terminal evaluations.
    /// The caller must close any evaluation routed to a separate producer.
    pub fn prove_multi_claims_with_closed<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        witness: Witness<'a>,
        claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)],
        drive: impl FnOnce(
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<(Proof, HashMap<Slot, Vec<Claim<Vec<Scalar>, Scalar>>>), &'static str> {
        let (program, mut state) =
            self.start(backend, roots, &[], Some(witness), None, Some(claims))?;
        drive(&program, &mut state, Phase::Prove)?;
        if state.bad
            || state.cursor != program.order().len()
            || !state.no_pending_claims()
            || !state.trace.complete()
            || state.target.is_some()
            || state.handoff.is_none()
        {
            return Err("incomplete");
        }
        let closed = state.trace.closed_claims()?;
        Ok((Proof { items: state.proof }, closed))
    }

    /// Verify every relation and return the same authenticated terminal evaluations.
    pub fn verify_multi_claims_with_closed<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)],
        proof: &Proof,
        drive: impl FnOnce(
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<HashMap<Slot, Vec<Claim<Vec<Scalar>, Scalar>>>, &'static str> {
        let (program, mut state) = self.start(backend, roots, &[], None, None, Some(claims))?;
        state.proof = proof.items.clone();
        if state.proof.len() != program.order().len() {
            return Err("proof length");
        }
        drive(&program, &mut state, Phase::Verify)?;
        if state.bad
            || state.cursor != program.order().len()
            || !state.no_pending_claims()
            || !state.trace.complete()
            || state.proof.iter().any(Option::is_some)
            || state.target.is_some()
            || state.handoff.is_none()
        {
            return Err("incomplete");
        }
        state.trace.closed_claims()
    }

    /// Return unresolved terminal claims as explicit obligations for an enclosing graph.
    pub fn prove_multi_claims_deferred<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        witness: Witness<'a>,
        claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)],
        drive: impl FnOnce(
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<(Proof, HashMap<Slot, Vec<Claim<Vec<Scalar>, Scalar>>>), &'static str> {
        let (program, mut state) =
            self.start(backend, roots, &[], Some(witness), None, Some(claims))?;
        drive(&program, &mut state, Phase::Prove)?;
        if state.bad
            || state.cursor != program.order().len()
            || !state.no_pending_claims()
            || !state.trace.complete_with_deferred()
            || state.target.is_some()
            || state.handoff.is_none()
        {
            return Err("incomplete");
        }
        let pending = state.trace.deferred_claims()?;
        if pending.is_empty() {
            return Err("no deferred claims");
        }
        Ok((Proof { items: state.proof }, pending))
    }
    /// A successful result is not a complete proof: every returned claim must
    /// be authenticated by the enclosing verifier against the same producer.
    pub fn verify_multi_claims_deferred<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)],
        proof: &Proof,
        drive: impl FnOnce(
            &Program<State<'a>, &'static str>,
            &mut State<'a>,
            Phase,
        ) -> Result<(), &'static str>,
    ) -> Result<HashMap<Slot, Vec<Claim<Vec<Scalar>, Scalar>>>, &'static str> {
        let (program, mut state) = self.start(backend, roots, &[], None, None, Some(claims))?;
        state.proof = proof.items.clone();
        if state.proof.len() != program.order().len() {
            return Err("proof length");
        }
        drive(&program, &mut state, Phase::Verify)?;
        if state.bad
            || state.cursor != program.order().len()
            || !state.no_pending_claims()
            || !state.trace.complete_with_deferred()
            || state.proof.iter().any(Option::is_some)
            || state.target.is_some()
            || state.handoff.is_none()
        {
            return Err("incomplete");
        }
        let pending = state.trace.deferred_claims()?;
        if pending.is_empty() {
            return Err("no deferred claims");
        }
        Ok(pending)
    }

    fn start<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        output: &[Scalar],
        witness: Option<Witness<'a>>,
        external: Option<&[Claim<Vec<Scalar>, Scalar>]>,
        multi: Option<&[(Slot, Claim<Vec<Scalar>, Scalar>)]>,
    ) -> Result<(Program<State<'a>, &'static str>, State<'a>), &'static str> {
        if multi.is_none() && self.roots.len() != 1 {
            return Err("multi-root API required");
        }
        if let Some(claims) = multi {
            if external.is_some()
                || claims.is_empty()
                || claims.iter().any(|(s, c)| {
                    !self.roots.contains(s) || c.point.len() != backend.num_variables()
                })
                || self
                    .roots
                    .iter()
                    .any(|s| !claims.iter().any(|(q, _)| q == s))
            {
                return Err("multi-root claims");
            }
        }
        if external.is_none()
            && multi.is_none()
            && zkie_core::protocols::shape::Shape::new(backend.num_variables()).map(|s| s.lanes())
                != Ok(output.len())
        {
            return Err("shape");
        }
        if external.is_some_and(|claims| {
            claims.is_empty()
                || claims
                    .iter()
                    .any(|c| c.point.len() != backend.num_variables())
        }) {
            return Err("external claim shape");
        }
        let mut ctx = backend.context();
        ctx.append(b"composable-tree-v2", b"");
        if let Some(id) = self.numeric_id {
            ctx.append(b"numeric-proofdag-id-v1", &id.0);
        }
        if self.merge {
            ctx.append(b"claim-merging", b"v1");
        }
        if self.terminal_merge {
            ctx.append(b"terminal-claim-merging", b"v1");
        }
        if self.inactive {
            ctx.append(b"runtime-inactive", b"v1");
        }
        let mut expected_roots = HashSet::new();
        let graph = self.proof_graph_layout()?;
        let ids: Vec<_> = (0..self.nodes.len()).map(crate::NodeId).collect();
        let mut ports = vec![Vec::new(); ids.len()];
        let mut claim_edges = graph.edges().filter(|e| e.kind == EdgeKind::Claim);
        for (i, n) in self.nodes.iter().enumerate() {
            n.bind(&mut ctx);
            bind_slot(&mut ctx, b"node-output", n.output());
            ctx.append(
                b"node-input-count",
                &(n.inputs().len() as u64).to_le_bytes(),
            );
            for child in n.inputs() {
                bind_slot(&mut ctx, b"node-input", child);
                let j = self
                    .nodes
                    .iter()
                    .position(|x| x.output() == child)
                    .ok_or("child")?;
                if j <= i {
                    return Err("order");
                }
                let edge = claim_edges.next().ok_or("missing edge")?;
                if graph.port(edge.from).map(|p| p.node) != Some(ids[i])
                    || graph.port(edge.to).map(|p| p.node) != Some(ids[j])
                {
                    return Err("claim layout");
                }
                ports[i].push((edge.from, child));
                ports[j].push((edge.to, child));
            }
            if n.inputs().is_empty()
                && !(n.as_ref() as &dyn Any).is::<PublicConstant>()
                && !(n.as_ref() as &dyn Any).is::<DeferredTerminal>()
            {
                expected_roots.insert(n.output());
            }
        }
        if claim_edges.next().is_some() {
            return Err("extra edge");
        }
        drop(claim_edges);
        for &(from, to) in &self.links {
            bind_slot(&mut ctx, b"transcript-source", from);
            bind_slot(&mut ctx, b"transcript-target", to);
        }
        if let Some(spec) = &self.numeric_spec {
            let lanes = 1usize
                .checked_shl(backend.num_variables() as u32)
                .ok_or("numeric shape")?;
            self.validate_execution_shapes(lanes)?;
            graph
                .validate_numeric_ports(spec)
                .map_err(|_| "numeric port coverage")?;
        }
        if expected_roots.len() != roots.len()
            || !expected_roots.iter().all(|s| roots.contains_key(s))
        {
            return Err("roots");
        }
        for n in &self.nodes {
            if n.inputs().is_empty()
                && !(n.as_ref() as &dyn Any).is::<PublicConstant>()
                && !(n.as_ref() as &dyn Any).is::<DeferredTerminal>()
            {
                let slot = n.output();
                bind_slot(&mut ctx, b"root-slot", slot);
                backend
                    .bind_commitment(&roots[&slot], &mut ctx)
                    .map_err(|_| "bind root")?;
            }
        }
        let claims = if let Some(multi) = multi {
            ctx.append(
                b"external-multi-root-claims-v1",
                &(multi.len() as u64).to_le_bytes(),
            );
            for (slot, claim) in multi {
                bind_slot(&mut ctx, b"multi-root-slot", *slot);
                ctx.append(
                    b"claim-point-length",
                    &(claim.point.len() as u64).to_le_bytes(),
                );
                for coordinate in &claim.point {
                    ctx.append(b"claim-point", &F::encode(coordinate));
                }
                ctx.append(b"claim-value", &F::encode(&claim.value));
            }
            multi.to_vec()
        } else if let Some(external) = external {
            ctx.append(
                b"external-output-claims-v1",
                &(external.len() as u64).to_le_bytes(),
            );
            for claim in external {
                ctx.append(
                    b"claim-point-length",
                    &(claim.point.len() as u64).to_le_bytes(),
                );
                for coordinate in &claim.point {
                    ctx.append(b"claim-point", &F::encode(coordinate));
                }
                ctx.append(b"claim-value", &F::encode(&claim.value));
            }
            external.iter().cloned().map(|c| (self.root, c)).collect()
        } else {
            ctx.append(b"output-length", &(output.len() as u64).to_le_bytes());
            for v in output {
                ctx.append(b"output-value", &F::encode(v));
            }
            let point: Vec<_> = (0..backend.num_variables())
                .map(|_| ctx.challenge(b"output-point"))
                .collect();
            vec![(
                self.root,
                C {
                    value: eval(output, &point)?,
                    point,
                },
            )]
        };
        let trace = super::state::ClaimTrace::multi_roots(&claims)?;
        let mut data = super::state::data_states(roots, witness);
        for (slot, claim) in claims {
            data.entry(slot).or_default().claims.push(claim);
        }
        // All operator relations first, then a fixed sequential PCS-opening tail.
        // Virtual nodes do not touch the transcript.
        let mut schedule: Vec<usize> = (0..self.nodes.len())
            .filter(|&i| !self.nodes[i].inputs().is_empty())
            .collect();
        schedule.extend((0..self.nodes.len()).filter(|&i| self.nodes[i].inputs().is_empty()));
        let mut positions = vec![0; ids.len()];
        for (i, &n) in schedule.iter().enumerate() {
            positions[n] = i;
        }
        let order: Vec<_> = schedule.iter().map(|&i| ids[i]).collect();
        let op_nodes: Vec<usize> = schedule
            .iter()
            .copied()
            .filter(|&i| self.nodes[i].kind() == NodeKind::Op)
            .collect();
        let tail: Vec<usize> = schedule
            .iter()
            .copied()
            .filter(|&i| self.nodes[i].inputs().is_empty())
            .collect();
        let first = positions[*op_nodes.first().ok_or("no transcript owner")?];
        let mut next_by_slot = HashMap::new();
        for &(from, to) in &self.links {
            if next_by_slot.insert(from, to).is_some() {
                return Err("duplicate transcript edge");
            }
        }
        let mut next_by_index = vec![None; self.nodes.len()];
        for &i in &op_nodes {
            next_by_index[i] = if let Some(target) = next_by_slot.get(&self.nodes[i].output()) {
                let j = self
                    .nodes
                    .iter()
                    .position(|n| n.output() == *target)
                    .ok_or("transcript target")?;
                Some(positions[j])
            } else {
                tail.first().map(|&j| positions[j])
            };
        }
        for (i, &node) in tail.iter().enumerate() {
            next_by_index[node] = tail.get(i + 1).map(|&j| positions[j]);
        }
        let entries = self
            .nodes
            .into_iter()
            .enumerate()
            .map(|(i, rel)| {
                let transcript = rel.kind() == NodeKind::Op || rel.inputs().is_empty();
                (
                    ids[i],
                    Box::new(Adapter {
                        index: positions[i],
                        rel,
                        ports: ports[i].clone(),
                        transcript,
                        next: next_by_index[i],
                        merge: self.merge,
                        terminal_merge: self.terminal_merge,
                        inactive: self.inactive,
                    })
                        as Box<dyn ExecutableNode<State<'a>, Error = &'static str>>,
                )
            })
            .collect();
        let p = Program::new(graph, order, entries).map_err(|_| "program")?;
        Ok((
            p,
            State {
                pcs_identity: self.numeric_id,
                backend,
                ctx: None,
                handoff: Some(ctx),
                target: Some(first),
                data,
                trace,
                proof: Vec::new(),
                cursor: 0,
                bad: false,
                active: None,
                terminal_merge: self.terminal_merge,
            },
        ))
    }
}

#[cfg(test)]
mod port_position_tests {
    use super::*;
    #[test]
    fn duplicate_operands_keep_distinct_positions() {
        let plan = Plan::new(
            vec![
                Box::new(crate::node::Add {
                    out: Slot(0),
                    left: Slot(1),
                    right: Slot(1),
                }),
                Box::new(crate::node::Terminal { slot: Slot(1) }),
            ],
            Slot(0),
            vec![],
        )
        .unwrap();
        let positions = plan.numeric_port_positions().unwrap();
        let uses: Vec<_> = positions
            .iter()
            .filter(|(node, _, _, _)| *node == 0)
            .collect();
        assert_eq!(uses.len(), 2);
        assert_ne!(uses[0].1, uses[1].1);
        assert_eq!(uses[0].2, uses[1].2);
        assert_eq!(uses[0].3, "input-0");
        assert_eq!(uses[1].3, "input-1");
    }
}

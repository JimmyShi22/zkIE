use super::*;
/// Constructs a reviewed, explicitly ordered proof DAG. Claims are reduced
/// independently by default; optional operator-level multi-point merging is
/// transcript-bound. Optional inactive edges require a reviewed relation that
/// verifies their condition; arbitrary conditional routing is not implemented.
#[derive(Clone)]
pub struct Plan {
    nodes: Vec<Rc<dyn Relation>>,
    root: Slot,
    links: Vec<(Slot, Slot)>,
    numeric_id: Option<crate::numeric::contract::ProofDagId>,
    numeric_spec: Option<crate::numeric::contract::CompiledSpec>,
    merge: bool,
    inactive: bool,
    compute_program: std::cell::OnceCell<Rc<Program<ComputeState, &'static str>>>,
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
        for &(slot, _) in inputs {
            let node = self
                .nodes
                .iter()
                .find(|n| n.output() == slot)
                .ok_or("unknown input")?;
            if node.as_ref().type_id() != std::any::TypeId::of::<Terminal>()
                && node.as_ref().type_id() != std::any::TypeId::of::<StaticTerminal>()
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
        let mut graph = Graph::default();
        let ids: Vec<_> = self
            .nodes
            .iter()
            .map(|n| graph.add_node(n.kind()))
            .collect();
        let mut ports = vec![Vec::new(); ids.len()];
        for (i, n) in self.nodes.iter().enumerate() {
            for child in n.inputs() {
                let j = self
                    .nodes
                    .iter()
                    .position(|x| x.output() == child)
                    .ok_or("child")?;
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
    ) -> Result<HashMap<Slot, Vec<Scalar>>, &'static str> {
        let p = self.compute_program()?;
        let lanes = inputs
            .first()
            .map(|(_, table)| table.len())
            .ok_or("missing terminals")?;
        if zkie_core::protocols::shape::Shape::from_lanes(lanes).is_err() {
            return Err("unsupported shape");
        }
        let mut state = ComputeState {
            tables: HashMap::new(),
            active: None,
            cursor: 0,
            bad: false,
            lanes,
        };
        for &(slot, table) in inputs {
            if table.len() != lanes
                || !self.nodes.iter().any(|n| n.output() == slot)
                || state.tables.insert(slot, table.to_vec()).is_some()
            {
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
        Ok(state.tables)
    }
    /// Caller supplies the exact operator transcript chain. There is no transcript
    /// aggregation or forking, and an omitted/extra/reordered edge is rejected.
    pub fn new(
        nodes: Vec<Box<dyn Relation>>,
        root: Slot,
        links: Vec<(Slot, Slot)>,
    ) -> Result<Self, &'static str> {
        let mut available = HashMap::new();
        available.insert(root, 1usize);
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
            links,
            numeric_id: None,
            numeric_spec: None,
            merge: false,
            inactive: false,
            compute_program: std::cell::OnceCell::new(),
        })
    }
    /// Canonical structural descriptor; relation implementation identifiers
    /// remain separately verifier-reviewed and transcript-bound by each relation.
    pub fn proof_graph_layout(&self) -> Result<Graph, &'static str> {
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
    /// Every Claim-edge endpoint and its shared value slot.
    pub fn numeric_port_slots(&self) -> Result<Vec<(u64, u64, Slot)>, &'static str> {
        let graph = self.proof_graph_layout()?;
        let mut edges = graph.edges().filter(|e| e.kind == EdgeKind::Claim);
        let mut out = Vec::new();
        for n in &self.nodes {
            for child in n.inputs() {
                let e = edges.next().ok_or("missing edge")?;
                for id in [e.from, e.to] {
                    let p = graph.port(id).ok_or("missing port")?;
                    out.push((p.node.0 as u64, id.0 as u64, child));
                }
            }
        }
        if edges.next().is_some() {
            return Err("extra edge");
        }
        Ok(out)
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
        for (node, port, child) in self.numeric_port_slots()? {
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
            let names: Vec<String> = if relation.output() == child {
                vec!["output".into()]
            } else {
                relation
                    .inputs()
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| **s == child)
                    .map(|(i, _)| format!("input-{i}"))
                    .collect()
            };
            if names.is_empty() {
                return Err("port relation");
            }
            for name in names {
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
        let (program, mut s) = self.start(backend, roots, output, Some(witness))?;
        drive(&program, &mut s, Phase::Prove)?;
        if s.bad
            || s.cursor != program.order().len()
            || !s.claims.is_empty()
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
        let (program, mut s) = self.start(backend, roots, output, None)?;
        s.proof = proof.items.clone();
        if s.proof.len() != program.order().len() {
            return Err("proof length");
        }
        drive(&program, &mut s, Phase::Verify)?;
        if s.bad
            || s.cursor != program.order().len()
            || !s.claims.is_empty()
            || s.proof.iter().any(Option::is_some)
            || s.target.is_some()
            || s.handoff.is_none()
        {
            return Err("incomplete");
        }
        Ok(())
    }
    fn start<'a>(
        self,
        backend: &'a Backend,
        roots: &'a HashMap<Slot, Commitment>,
        output: &[Scalar],
        witness: Option<Witness<'a>>,
    ) -> Result<(Program<State<'a>, &'static str>, State<'a>), &'static str> {
        if zkie_core::protocols::shape::Shape::new(backend.num_variables()).map(|s| s.lanes())
            != Ok(output.len())
        {
            return Err("shape");
        }
        let mut ctx = backend.context();
        ctx.append(b"composable-tree-v2", b"");
        if let Some(id) = self.numeric_id {
            ctx.append(b"numeric-proofdag-id-v1", &id.0);
        }
        if self.merge {
            ctx.append(b"claim-merging", b"v1");
        }
        if self.inactive {
            ctx.append(b"runtime-inactive", b"v1");
        }
        let mut expected_roots = HashSet::new();
        let mut graph = Graph::default();
        let ids: Vec<_> = self
            .nodes
            .iter()
            .map(|n| graph.add_node(n.kind()))
            .collect();
        let mut ports = vec![Vec::new(); ids.len()];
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
                ports[i].push((a, child));
                ports[j].push((b, child));
            }
            if n.inputs().is_empty() {
                expected_roots.insert(n.output());
            }
        }
        for &(from, to) in &self.links {
            bind_slot(&mut ctx, b"transcript-source", from);
            bind_slot(&mut ctx, b"transcript-target", to);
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
                .map_err(|_| "transcript port")?;
            let b = graph
                .add_port(Port {
                    node: ids[j],
                    kind: EdgeKind::Transcript,
                    direction: Direction::Input,
                })
                .map_err(|_| "transcript port")?;
            graph
                .add_edge(Edge {
                    from: a,
                    to: b,
                    kind: EdgeKind::Transcript,
                })
                .map_err(|_| "transcript edge")?;
        }
        if let Some(spec) = &self.numeric_spec {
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
            if n.inputs().is_empty() {
                let slot = n.output();
                bind_slot(&mut ctx, b"root-slot", slot);
                backend
                    .bind_commitment(&roots[&slot], &mut ctx)
                    .map_err(|_| "bind root")?;
            }
        }
        ctx.append(b"output-length", &(output.len() as u64).to_le_bytes());
        for v in output {
            ctx.append(b"output-value", &F::encode(v));
        }
        let point: Vec<_> = (0..backend.num_variables())
            .map(|_| ctx.challenge(b"output-point"))
            .collect();
        let claim = C {
            value: eval(output, &point)?,
            point,
        };
        let mut claims = HashMap::new();
        claims.insert(self.root, vec![claim]);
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
                backend,
                ctx: None,
                handoff: Some(ctx),
                target: Some(first),
                claims,
                roots,
                witness,
                proof: Vec::new(),
                cursor: 0,
                bad: false,
                active: None,
            },
        ))
    }
}

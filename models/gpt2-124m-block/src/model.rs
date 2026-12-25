//! Batched real GPT-2 LN1; each polynomial spans 256 features and the token batch.
pub mod qkv;
use crate::{
    config::{b_width, input_min, input_width, output_limit, q12_config, q8_config},
    graph::{self, Kind, Layout},
    Config,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    sync::Mutex,
};
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, ProverData, Scalar};
use zkie_engine::{execution::context::RequestKey, Model, ProvingInput};
use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
use zkie_graph::numeric::contract::{
    CompiledSpec, Conversion, ErrorBudget, NumericPort, ProofDagId, Rounding,
};
use zkie_graph::{numeric::bounds::Bound, plan::execution::Slot, plan::runtime as comp};
fn scalar(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
fn vals(v: &[i64]) -> Vec<Scalar> {
    v.iter().copied().map(scalar).collect()
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input(pub Vec<Vec<i64>>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<Vec<i64>>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
pub struct Witness {
    pub a: Vec<i64>,
    pub b: Vec<i64>,
    tables: Vec<HashMap<Slot, Vec<Scalar>>>,
}
pub struct Commitments {
    roots: BTreeMap<String, Commitment>,
    data: Option<BTreeMap<String, ProverData>>,
    specs: Vec<CompiledSpec>,
    dag: ProofDagId,
}
impl Commitments {
    pub fn dag_id(&self) -> ProofDagId {
        self.dag
    }
    pub fn public(&self) -> Self {
        Self {
            roots: self.roots.clone(),
            data: None,
            specs: self.specs.clone(),
            dag: self.dag,
        }
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    dag: [u8; 32],
    dynamic: BTreeMap<String, Commitment>,
    ranges: Vec<zkie_graph::node::op_node::range8::Proof>,
    graphs: Vec<Vec<u8>>,
}
impl Proof {
    pub fn internal_graph_count(&self) -> usize {
        self.graphs.len()
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        bincode::serialize(self).map_err(|_| "proof encode")
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(8 * 1024 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(bytes)
            .map_err(|_| "proof decode")
    }
    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    pub fn omit_graph(&mut self) -> Result<(), &'static str> {
        self.graphs.pop().ok_or("graph")?;
        Ok(())
    }
    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    pub fn replace_dynamic(&mut self, name: &str, root: Commitment) -> Result<(), &'static str> {
        if !self.dynamic.contains_key(name) {
            return Err("root");
        }
        self.dynamic.insert(name.into(), root);
        Ok(())
    }
    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    pub fn omit_item(&mut self, index: usize, item: usize) -> Result<(), &'static str> {
        let bytes = self.graphs.get_mut(index).ok_or("graph")?;
        let mut p = comp::Proof::from_bytes(bytes)?;
        p.research_omit_item(item)?;
        *bytes = p.to_bytes()?;
        Ok(())
    }
    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    pub fn wrong_opening(&mut self, index: usize) -> Result<(), &'static str> {
        let bytes = self.graphs.get_mut(index).ok_or("graph")?;
        let mut p = comp::Proof::from_bytes(bytes)?;
        p.research_replace_terminal_opening()?;
        *bytes = p.to_bytes()?;
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct Timing {
    pub graph: String,
    pub phase: &'static str,
    pub node: u64,
    pub nanos: u128,
}
struct TensorRun<F, R> {
    phase: zkie_graph::plan::execution::Phase,
    operation: Option<F>,
    result: Option<R>,
    coverage: Option<zkie_graph::node::op_node::layer_norm::Coverage>,
    ports: [bool; 6],
}
impl<F, R> zkie_graph::node::op_node::layer_norm::TensorRuntime for TensorRun<F, R>
where
    F: FnOnce(
        &zkie_graph::node::op_node::layer_norm::LayerNorm,
    ) -> Result<(R, zkie_graph::node::op_node::layer_norm::Coverage), &'static str>,
{
    fn tensor(
        &mut self,
        op: &zkie_graph::node::op_node::layer_norm::LayerNorm,
        phase: zkie_graph::plan::execution::Phase,
    ) -> Result<(), &'static str> {
        if phase != self.phase || self.result.is_some() {
            return Err("tensor phase");
        }
        let (result, coverage) = self.operation.take().ok_or("tensor invocation")?(op)?;
        self.result = Some(result);
        self.coverage = Some(coverage);
        Ok(())
    }
    fn data(
        &mut self,
        port: zkie_graph::node::op_node::layer_norm::TensorPort,
        phase: zkie_graph::plan::execution::Phase,
    ) -> Result<(), &'static str> {
        use zkie_graph::node::op_node::layer_norm::TensorPort::*;
        if phase != self.phase
            || self.result.is_none()
            || self.coverage.as_ref().is_none_or(|c| !c.has(port))
        {
            return Err("tensor data before relation");
        }
        let i = match port {
            X => 0,
            A => 1,
            B => 2,
            Gamma => 3,
            Beta => 4,
            Y => 5,
        };
        if self.ports[i] {
            return Err("duplicate tensor data");
        }
        self.ports[i] = true;
        Ok(())
    }
}
pub struct Gpt2LayerNorm {
    backend: Backend,
    params: Parameters,
    gamma: Vec<i64>,
    beta: Vec<i64>,
    config: Config,
    layout: Layout,
    approved: Option<ProofDagId>,
    timings: Mutex<Vec<Timing>>,
}
impl Gpt2LayerNorm {
    pub fn set_execution_resources(
        &mut self,
        resources: &zkie_engine::execution::resources::ExecutionResources,
    ) {
        self.backend.set_execution_pool(resources.pool());
    }

    pub fn new(
        gamma: Vec<i64>,
        beta: Vec<i64>,
        params: Parameters,
        config: Config,
        tokens: usize,
    ) -> Result<Self, &'static str> {
        if config != q8_config() && config != q12_config() {
            return Err("unsupported precision");
        }
        let w = 4096i64 << (config.fg - 8);
        if gamma.len() != 768
            || beta.len() != 768
            || gamma.iter().chain(&beta).any(|x| !(-w..=w).contains(x))
        {
            return Err("weights");
        }
        let layout = Layout::new(tokens, 768)?;
        if (1usize.checked_shl(params.num_variables as u32)) != Some(layout.lanes) {
            return Err("backend shape");
        }
        Ok(Self {
            backend: Backend::new(params).map_err(|_| "backend")?,
            params,
            gamma,
            beta,
            config,
            layout,
            approved: None,
            timings: Mutex::new(Vec::new()),
        })
    }
    pub fn verifier(
        gamma: Vec<i64>,
        beta: Vec<i64>,
        params: Parameters,
        config: Config,
        tokens: usize,
        approved: ProofDagId,
    ) -> Result<Self, &'static str> {
        let mut m = Self::new(gamma, beta, params, config, tokens)?;
        m.approved = Some(approved);
        Ok(m)
    }
    fn dispatch_tensor<R, F>(
        &self,
        phase: zkie_graph::plan::execution::Phase,
        operation: F,
    ) -> Result<R, &'static str>
    where
        F: FnOnce(
            &zkie_graph::node::op_node::layer_norm::LayerNorm,
        )
            -> Result<(R, zkie_graph::node::op_node::layer_norm::Coverage), &'static str>,
    {
        let op = graph::op(self.layout, self.config)?;
        let program = zkie_graph::node::op_node::layer_norm::program(op)?;
        let mut state = TensorRun {
            phase,
            operation: Some(operation),
            result: None,
            coverage: None,
            ports: [false; 6],
        };
        zkie_engine::scheduler::execute(
            &zkie_engine::scheduler::Sequential,
            &program,
            phase,
            &mut state,
            None,
        )
        .map_err(|_| "tensor program")?;
        if state.ports.iter().any(|&closed| !closed) {
            return Err("tensor ports");
        }
        state.result.ok_or("tensor result")
    }
    pub fn timings(&self) -> Vec<Timing> {
        self.timings.lock().expect("timing lock").clone()
    }
    fn record(&self, graph: &str, t: zkie_engine::metrics::timing::NodeTiming) {
        self.timings.lock().expect("timing lock").push(Timing {
            graph: graph.into(),
            phase: t.phase,
            node: t.node,
            nanos: t.nanos,
        });
    }
    fn kinds(&self) -> Vec<Kind> {
        let mut v = vec![Kind::Mean, Kind::Scale];
        v.extend((0..self.layout.chunks).map(Kind::Output));
        v
    }
    fn names(&self) -> Vec<String> {
        let mut v: Vec<_> = (0..self.layout.chunks).map(|i| format!("x{i}")).collect();
        v.extend(["a".into(), "b".into()]);
        v
    }
    fn input_ok(&self, input: &Input) -> Result<(), &'static str> {
        let lo = input_min(self.config);
        let hi = -lo - 1;
        if input.0.len() != self.layout.tokens
            || input
                .0
                .iter()
                .any(|r| r.len() != 768 || r.iter().any(|x| !(lo..=hi).contains(x)))
        {
            Err("input domain")
        } else {
            Ok(())
        }
    }
    fn static_values(&self) -> BTreeMap<String, Vec<i64>> {
        let mut m = BTreeMap::new();
        for (name, value) in [
            ("epsilon", self.config.epsilon as i64),
            ("one", 1),
            ("lmin", self.config.l_min as i64),
            ("target", self.config.target as i64),
        ] {
            m.insert(name.into(), vec![value; self.layout.lanes]);
        }
        let f = self.layout.features_per_chunk;
        for i in 0..self.layout.chunks {
            m.insert(
                format!("gamma{i}"),
                (0..self.layout.lanes)
                    .map(|j| self.gamma[i * f + j % f])
                    .collect(),
            );
            m.insert(
                format!("beta{i}"),
                (0..self.layout.lanes)
                    .map(|j| self.beta[i * f + j % f])
                    .collect(),
            );
        }
        m
    }
    fn spec(
        &self,
        kind: Kind,
        roots: &BTreeMap<String, Commitment>,
        values: &BTreeMap<String, Vec<i64>>,
    ) -> Result<CompiledSpec, &'static str> {
        let built = graph::build(self.layout, kind, self.config, None)?;
        let mut bounds = HashMap::<Slot, Bound>::new();
        for (name, slot) in &built.slots {
            let bound = if name.starts_with('x') || name == "a" {
                Bound {
                    lo: input_min(self.config) as i128,
                    hi: (-input_min(self.config) - 1) as i128,
                    frac: self.config.fx as u8,
                }
            } else if name == "b" {
                Bound {
                    lo: 0,
                    hi: ((1i64 << b_width(self.config)) - 1) as i128,
                    frac: self.config.fb as u8,
                }
            } else {
                let v = values.get(name).ok_or("static metadata")?;
                let frac = if name == "count" {
                    0
                } else if name == "epsilon" {
                    2 * self.config.fx
                } else if name == "target" {
                    self.config.fx + self.config.fb
                } else if name.starts_with("gamma") {
                    self.config.fg
                } else if name.starts_with("beta") {
                    self.config.fy
                } else {
                    self.config.fx
                } as u8;
                Bound {
                    lo: *v.iter().min().ok_or("empty")? as i128,
                    hi: *v.iter().max().ok_or("empty")? as i128,
                    frac,
                }
            };
            bounds.insert(*slot, bound);
        }
        for (out, ins, _) in built.plan.numeric_nodes()? {
            if ins.is_empty() {
                if !bounds.contains_key(&out) {
                    return Err("terminal metadata");
                }
                continue;
            }
            let b = ins
                .iter()
                .map(|s| bounds.get(s).copied().ok_or("bound"))
                .collect::<Result<Vec<_>, _>>()?;
            bounds.insert(out, built.plan.infer_numeric_bound(out, &b)?);
        }
        let fixed = |b: Bound| Parameter::Fixed {
            total_bits: 62,
            fraction_bits: b.frac,
            min: b.lo as i64,
            max: b.hi as i64,
            rounding: Rounding::Exact,
        };
        let mut ns = Vec::new();
        for (slot, ins, version) in built.plan.numeric_nodes()? {
            let mut ps = vec![(
                "output".to_string(),
                fixed(*bounds.get(&slot).ok_or("bound")?),
            )];
            for (i, s) in ins.iter().enumerate() {
                ps.push((format!("input-{i}"), fixed(*bounds.get(s).ok_or("bound")?)));
            }
            if slot == built.root {
                let c = self.config;
                for (name, value) in [
                    ("tokens", self.layout.tokens as u64),
                    ("features", self.layout.features_per_chunk as u64),
                    ("fx", c.fx as u64),
                    ("fg", c.fg as u64),
                    ("fb", c.fb as u64),
                    ("fy", c.fy as u64),
                    ("k", c.k as u64),
                    ("epsilon", c.epsilon as u64),
                    ("target", c.target as u64),
                    ("lmin", c.l_min as u64),
                ] {
                    ps.push((name.into(), Parameter::Unsigned(value)));
                }
            }
            ns.push(NodeConfig {
                instance: slot.0 as u64,
                relation: String::from_utf8(version.to_vec()).map_err(|_| "version")?,
                parameters: ps,
            });
        }
        let node_configs = FrozenNodeConfigs::compile(ns).map_err(|_| "configs")?;
        let mut ports = Vec::new();
        for (node, port, slot) in built.plan.numeric_port_slots()? {
            let b = *bounds.get(&slot).ok_or("port")?;
            ports.push(NumericPort {
                node,
                port,
                shape: vec![
                    self.layout.tokens as u64,
                    self.layout.features_per_chunk as u64,
                ],
                valid_shape: if built
                    .slots
                    .iter()
                    .any(|(name, value)| (name == "a" || name == "b") && *value == slot)
                {
                    vec![self.layout.tokens as u64, 1]
                } else {
                    vec![
                        self.layout.tokens as u64,
                        self.layout.features_per_chunk as u64,
                    ]
                },
                encoding: "mle-feature-lsb".into(),
                min: b.lo as i64,
                max: b.hi as i64,
                total_bits: 62,
                fraction_bits: b.frac,
                zero_point: 0,
                rounding: Rounding::Exact,
                conversion: Conversion::Identity,
                budget: ErrorBudget {
                    reference: "native FP32 quality".into(),
                    metric: "absolute".into(),
                    aggregation: "item".into(),
                    domain: format!("bounded Q{} LN1", self.config.fx),
                    numerator: 1,
                    denominator: 1,
                    worst_case: false,
                },
                evidence: "static bounds and authenticated runtime inputs".into(),
            });
        }
        let mut static_commitments = b"tensor-static-roots-v1".to_vec();
        for name in built.slots.keys().filter(|name| values.contains_key(*name)) {
            let r = roots.get(name).ok_or("static root")?;
            let bytes = bincode::serialize(r).map_err(|_| "root")?;
            static_commitments.extend((name.len() as u64).to_le_bytes());
            static_commitments.extend(name.as_bytes());
            static_commitments.extend((bytes.len() as u64).to_le_bytes());
            static_commitments.extend(bytes);
        }
        let mut model = b"gpt2-ln1-tensor-op-v2".to_vec();
        model.extend(zkie_graph::node::op_node::layer_norm::topology()?);
        model.extend(graph::op(self.layout, self.config)?.canonical_port_specs());
        for n in [
            self.params.version as u64,
            self.params.num_variables as u64,
            self.params.security_bits as u64,
            self.params.pow_bits as u64,
            self.layout.tokens as u64,
        ] {
            model.extend(n.to_le_bytes());
        }
        let c = self.config;
        let rules=format!("kind={kind:?};tokens={};features={};N=768;fx={};fg={};fb={};fy={};k={};E={};T={};Lmin={};input-width={};B-width={};output-limit={};floor;vector-roots-v1",self.layout.tokens,self.layout.features_per_chunk,c.fx,c.fg,c.fb,c.fy,c.k,c.epsilon,c.target,c.l_min,input_width(c),b_width(c),output_limit(c)).into_bytes();
        Ok(CompiledSpec {
            approved_graph: built.plan.topology_bytes()?,
            model,
            relation_versions: built.plan.relation_versions()?,
            static_commitments,
            rules,
            node_configs,
            data_nodes: built.plan.data_specs(&ports)?,
            ports,
        })
    }
    fn dag(specs: &[CompiledSpec]) -> Result<ProofDagId, &'static str> {
        let mut h = Sha256::new();
        h.update(b"gpt2-ln1-tensor-op-v2");
        h.update(zkie_graph::node::op_node::layer_norm::topology()?);
        for s in specs {
            h.update(s.id().map_err(|_| "spec")?.0);
        }
        Ok(ProofDagId(h.finalize().into()))
    }
    fn packed(&self, input: &Input) -> BTreeMap<String, Vec<i64>> {
        let mut m = BTreeMap::new();
        let f = self.layout.features_per_chunk;
        for i in 0..self.layout.chunks {
            m.insert(
                format!("x{i}"),
                (0..self.layout.lanes)
                    .map(|j| input.0[j / f][i * f + j % f])
                    .collect(),
            );
        }
        m
    }
    fn dynamic_values(&self, input: &Input, w: &Witness) -> BTreeMap<String, Vec<i64>> {
        let mut m = self.packed(input);
        let f = self.layout.features_per_chunk;
        for (name, v) in [("a", &w.a), ("b", &w.b)] {
            m.insert(
                name.into(),
                (0..self.layout.lanes)
                    .map(|j| if j % f == 0 { v[j / f] } else { 0 })
                    .collect(),
            );
        }
        m
    }
    fn drive<C>(
        &self,
        kind: Kind,
        p: &zkie_graph::plan::execution::Program<C, &'static str>,
        s: &mut C,
        phase: zkie_graph::plan::execution::Phase,
    ) -> Result<(), &'static str> {
        zkie_engine::scheduler::execute(
            &zkie_engine::scheduler::Sequential,
            p,
            phase,
            s,
            Some(&mut |event| self.record(&format!("{kind:?}"), event)),
        )
        .map_err(|_| "graph traversal")
    }
    fn check(&self, c: &Commitments) -> Result<(), &'static str> {
        let kinds = self.kinds();
        if c.specs.len() != kinds.len() || Self::dag(&c.specs)? != c.dag {
            return Err("identity");
        }
        let values = self.static_values();
        let mut roots = BTreeMap::new();
        for (name, v) in &values {
            let (r, _) = self
                .backend
                .commit(&vals(v), &mut self.backend.context())
                .map_err(|_| "static root")?;
            roots.insert(name.clone(), r);
        }
        if roots != c.roots {
            return Err("static roots");
        }
        for (i, kind) in kinds.into_iter().enumerate() {
            if self.spec(kind, &roots, &values)? != c.specs[i] {
                return Err("static spec");
            }
        }
        Ok(())
    }
    fn packed_output(&self, out: &Output, kind: Kind) -> Result<Vec<Scalar>, &'static str> {
        let limit = output_limit(self.config);
        if out.0.len() != self.layout.tokens
            || out
                .0
                .iter()
                .any(|r| r.len() != 768 || r.iter().any(|x| !(-limit..=limit).contains(x)))
        {
            return Err("output domain");
        }
        let f = self.layout.features_per_chunk;
        Ok(match kind {
            Kind::Mean | Kind::Scale => vec![scalar(0); self.layout.lanes],
            Kind::Output(i) => (0..self.layout.lanes)
                .map(|j| scalar(out.0[j / f][i * f + j % f]))
                .collect(),
        })
    }
    fn range_config(&self, name: &str) -> (i64, u8) {
        if name == "b" {
            (0, b_width(self.config))
        } else {
            (input_min(self.config), input_width(self.config))
        }
    }
}

type OutputClaims = Vec<Vec<zkie_graph::Claim<Vec<Scalar>, Scalar>>>;
impl Gpt2LayerNorm {
    /// Prove claims from a downstream operator using the matching LN inference context.
    pub fn prove_output_claims(
        &self,
        input: &Input,
        c: &Commitments,
        execution: &zkie_engine::execution::context::Context<Output, Witness>,
        claims: &OutputClaims,
    ) -> Result<Proof, &'static str> {
        self.check(c)?;
        let (_, witness) = execution
            .for_request(&self.request_key(input, c)?)
            .ok_or("request context")?;
        if witness.a.len() != self.layout.tokens
            || witness.b.len() != self.layout.tokens
            || witness.tables.len() != self.kinds().len()
        {
            return Err("witness shape");
        }
        let dynamic = self.dynamic_values(input, witness);
        let (mut roots, mut data) = (BTreeMap::new(), BTreeMap::new());
        let names = self.names();
        for name in &names {
            let (r, d) = self
                .backend
                .commit(
                    &vals(dynamic.get(name).ok_or("dynamic")?),
                    &mut self.backend.context(),
                )
                .map_err(|_| "dynamic commit")?;
            roots.insert(name.clone(), r);
            data.insert(name.clone(), d);
        }
        let mut ranges = Vec::new();
        for name in &names {
            let (min, width) = self.range_config(name);
            ranges.push(zkie_graph::node::op_node::range8::prove(
                &self.backend,
                &roots[name],
                data[name].clone(),
                &dynamic[name],
                min,
                width,
            )?);
        }
        let static_data = c.data.as_ref().ok_or("static opening data")?;
        let proofs = self.dispatch_tensor(zkie_graph::plan::execution::Phase::Prove, |op| {
            op.prove_claims(
                &self.backend,
                &c.specs,
                &roots,
                &c.roots,
                &data,
                static_data,
                &witness.tables,
                claims,
                |kind, p, s, phase| self.drive(kind, p, s, phase),
            )
        })?;
        Ok(Proof {
            dag: c.dag.0,
            dynamic: roots,
            ranges,
            graphs: proofs,
        })
    }

    /// Verify downstream claims and close each through the LN graph.
    pub fn verify_output_claims(
        &self,
        input: &Input,
        c: &Commitments,
        p: &Proof,
        claims: &OutputClaims,
    ) -> Result<(), &'static str> {
        self.input_ok(input)?;
        self.check(c)?;
        let names = self.names();
        let kinds = self.kinds();
        if self.approved != Some(c.dag)
            || p.dag != c.dag.0
            || p.graphs.len() != kinds.len()
            || p.ranges.len() != names.len()
            || p.dynamic.len() != names.len()
        {
            return Err("proof identity");
        }
        for (name, v) in self.packed(input) {
            let (r, _) = self
                .backend
                .commit(&vals(&v), &mut self.backend.context())
                .map_err(|_| "input commitment")?;
            if p.dynamic.get(&name) != Some(&r) {
                return Err("input root");
            }
        }
        for (name, range) in names.iter().zip(&p.ranges) {
            let (min, width) = self.range_config(name);
            zkie_graph::node::op_node::range8::verify(
                &self.backend,
                p.dynamic.get(name).ok_or("dynamic root")?,
                min,
                width,
                range,
            )?;
        }
        self.dispatch_tensor(zkie_graph::plan::execution::Phase::Verify, |op| {
            let coverage = op.verify_claims(
                &self.backend,
                &c.specs,
                &p.dynamic,
                &c.roots,
                claims,
                &p.graphs,
                |kind, p, s, phase| self.drive(kind, p, s, phase),
            )?;
            Ok(((), coverage))
        })
    }
}
impl Model for Gpt2LayerNorm {
    type Input = Input;
    type Statement = Statement;
    type Output = Output;
    type Witness = Witness;
    type Commitments = Commitments;
    type Proof = Proof;
    type Error = &'static str;
    fn commit(&self) -> Result<Commitments, Self::Error> {
        let mut roots = BTreeMap::new();
        let mut data = BTreeMap::new();
        let values = self.static_values();
        for (name, v) in &values {
            let (result, timing) =
                zkie_engine::metrics::timing::measure_node("commit", roots.len() as u64, || {
                    self.backend.commit(&vals(v), &mut self.backend.context())
                });
            let (r, d) = result.map_err(|_| "static commit")?;
            self.record("model", timing);
            roots.insert(name.clone(), r);
            data.insert(name.clone(), d);
        }
        let specs = self
            .kinds()
            .into_iter()
            .map(|k| self.spec(k, &roots, &values))
            .collect::<Result<Vec<_>, _>>()?;
        let dag = Self::dag(&specs)?;
        for (i, kind) in self.kinds().into_iter().enumerate() {
            graph::build(self.layout, kind, self.config, Some(&specs[i]))?
                .plan
                .prepare_compute()?;
        }
        Ok(Commitments {
            roots,
            data: Some(data),
            specs,
            dag,
        })
    }
    fn request_key(&self, input: &Input, c: &Commitments) -> Result<RequestKey, Self::Error> {
        self.input_ok(input)?;
        self.check(c)?;
        let mut bytes = Vec::new();
        for row in &input.0 {
            for x in row {
                bytes.extend(x.to_le_bytes());
            }
        }
        Ok(RequestKey {
            dag: c.dag,
            static_commitments: bincode::serialize(&c.roots).map_err(|_| "roots")?,
            input: bytes,
            parameters: Vec::new(),
            randomness: Vec::new(),
            segment_state: Vec::new(),
        })
    }
    fn compute(&self, input: &Input, c: &Commitments) -> Result<(Output, Witness), Self::Error> {
        self.input_ok(input)?;
        self.check(c)?;
        let op = graph::op(self.layout, self.config)?;
        let (a, b) = op.auxiliary(&input.0)?;
        let mut w = Witness {
            a,
            b,
            tables: Vec::new(),
        };
        let dynamic = self.dynamic_values(input, &w);
        let (tables, out) =
            self.dispatch_tensor(zkie_graph::plan::execution::Phase::Compute, |op| {
                let (tables, coverage) = op.compute(
                    &c.specs,
                    &dynamic,
                    &self.static_values(),
                    |kind, p, s, phase| self.drive(kind, p, s, phase),
                )?;
                let out = Output(op.output(&c.specs, &tables)?);
                Ok(((tables, out), coverage))
            })?;
        w.tables = tables;
        self.packed_output(&out, Kind::Output(0))?;
        Ok((out, w))
    }
    fn prove_witness(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, Self::Error> {
        self.check(c)?;
        let (output, witness) = execution.values();
        if witness.a.len() != self.layout.tokens
            || witness.b.len() != self.layout.tokens
            || witness.tables.len() != self.kinds().len()
        {
            return Err("witness shape");
        }
        let dynamic = self.dynamic_values(input, witness);
        let mut roots = BTreeMap::new();
        let mut data = BTreeMap::new();
        let names = self.names();
        for name in &names {
            let (r, d) = self
                .backend
                .commit(
                    &vals(dynamic.get(name).ok_or("dynamic")?),
                    &mut self.backend.context(),
                )
                .map_err(|_| "dynamic commit")?;
            roots.insert(name.clone(), r);
            data.insert(name.clone(), d);
        }
        let mut ranges = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let (min, width) = self.range_config(name);
            let (r, t) = zkie_engine::metrics::timing::measure_node("prove", i as u64, || {
                zkie_graph::node::op_node::range8::prove(
                    &self.backend,
                    &roots[name],
                    data[name].clone(),
                    &dynamic[name],
                    min,
                    width,
                )
            });
            self.record("range", t);
            ranges.push(r?);
        }
        let static_data = c.data.as_ref().ok_or("static opening data")?;
        let expected = self
            .kinds()
            .into_iter()
            .map(|kind| self.packed_output(output, kind))
            .collect::<Result<Vec<_>, _>>()?;
        let proofs = self.dispatch_tensor(zkie_graph::plan::execution::Phase::Prove, |op| {
            op.prove(
                &self.backend,
                &c.specs,
                &roots,
                &c.roots,
                &data,
                static_data,
                &witness.tables,
                &expected,
                |kind, p, s, phase| self.drive(kind, p, s, phase),
            )
        })?;
        Ok(Proof {
            dag: c.dag.0,
            dynamic: roots,
            ranges,
            graphs: proofs,
        })
    }
    fn verify(&self, statement: &Statement, c: &Commitments, p: &Proof) -> Result<(), Self::Error> {
        self.input_ok(&statement.input)?;
        self.check(c)?;
        let names = self.names();
        let kinds = self.kinds();
        if self.approved != Some(c.dag)
            || p.dag != c.dag.0
            || p.graphs.len() != kinds.len()
            || p.ranges.len() != names.len()
            || p.dynamic.len() != names.len()
        {
            return Err("proof identity");
        }
        for (name, v) in self.packed(&statement.input) {
            let (r, _) = self
                .backend
                .commit(&vals(&v), &mut self.backend.context())
                .map_err(|_| "input commitment")?;
            if p.dynamic.get(&name) != Some(&r) {
                return Err("input root");
            }
        }
        for (i, (name, range)) in names.iter().zip(&p.ranges).enumerate() {
            let (min, width) = self.range_config(name);
            let (r, t) = zkie_engine::metrics::timing::measure_node("verify", i as u64, || {
                zkie_graph::node::op_node::range8::verify(
                    &self.backend,
                    p.dynamic.get(name).ok_or("dynamic root")?,
                    min,
                    width,
                    range,
                )
            });
            self.record("range", t);
            r?;
        }
        let expected = kinds
            .into_iter()
            .map(|kind| self.packed_output(&statement.output, kind))
            .collect::<Result<Vec<_>, _>>()?;
        self.dispatch_tensor(zkie_graph::plan::execution::Phase::Verify, |op| {
            let coverage = op.verify(
                &self.backend,
                &c.specs,
                &p.dynamic,
                &c.roots,
                &expected,
                &p.graphs,
                |kind, p, s, phase| self.drive(kind, p, s, phase),
            )?;
            Ok(((), coverage))
        })
    }
}

pub mod attention_score;

pub mod causal_softmax;

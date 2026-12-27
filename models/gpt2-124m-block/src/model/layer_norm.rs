//! Batched real GPT-2 LN1; each polynomial spans 256 features and the token batch.
use crate::{
    config::{b_width, input_min, input_width, output_limit},
    graph::{self, Kind, Layout},
    Config,
};
use std::{
    collections::{BTreeMap, HashMap},
    sync::Mutex,
};
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, ProverData, Scalar};
use zkie_engine::{execution::context::RequestKey, ProvingInput};
use zkie_graph::numeric::contract::{CompiledSpec, ProofDagId};
use zkie_graph::{plan::execution::Slot, plan::runtime as comp};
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
use super::block::Input;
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
    /// Supplies an already authenticated static tensor to an internal component.
    pub(crate) fn static_terminal(
        &self,
        name: &str,
    ) -> Result<(&Commitment, Option<&ProverData>), &'static str> {
        let root = self.roots.get(name).ok_or("missing static terminal")?;
        let data = self.data.as_ref().and_then(|d| d.get(name));
        Ok((root, data))
    }
    pub(crate) fn encode_public(&self) -> Result<Vec<u8>, &'static str> {
        bincode::serialize(&self.roots).map_err(|_| "ln public encoding")
    }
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
    virtual_graphs: Option<zkie_graph::node::op_node::layer_norm::virtual_input::DeferredProof>,
}
impl Proof {
    pub(crate) fn input_root(&self, chunk: usize) -> Option<&Commitment> {
        self.dynamic.get(&format!("x{chunk}"))
    }
    /// Input ranges are ordered before A and B in the fixed tensor layout.
    pub(crate) fn input_range(
        &self,
        chunk: usize,
    ) -> Option<&zkie_graph::node::op_node::range8::Proof> {
        self.ranges.get(chunk)
    }
    #[cfg(feature = "research-test-hooks")]
    pub(crate) fn research_wrong_aux(&mut self, name: &str) {
        let other_name = if name == "a" { "b" } else { "a" };
        if let Some(other) = self
            .dynamic
            .get("x0")
            .or_else(|| self.dynamic.get(other_name))
            .cloned()
        {
            self.dynamic.insert(name.into(), other);
        }
    }

    pub fn internal_graph_count(&self) -> usize {
        self.virtual_graphs
            .as_ref()
            .map_or(self.graphs.len(), |p| p.graph_count())
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = b"zkie-ln-native-dimensions-v2".to_vec();
        out.extend(bincode::serialize(self).map_err(|_| "proof encode")?);
        Ok(out)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let bytes = bytes
            .strip_prefix(b"zkie-ln-native-dimensions-v2")
            .ok_or("proof version")?;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(8 * 1024 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(bytes)
            .map_err(|_| "proof decode")
    }
    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    pub fn omit_graph(&mut self) -> Result<(), &'static str> {
        if let Some(proof) = &mut self.virtual_graphs {
            return proof.omit_graph();
        }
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
pub struct LayerNormComponent {
    backend: Backend,
    params: Parameters,
    gamma: Vec<i64>,
    beta: Vec<i64>,
    config: Config,
    layout: Layout,
    virtual_inputs: bool,
    approved: Option<ProofDagId>,
    timings: Mutex<Vec<Timing>>,
    static_roots: std::sync::Arc<Mutex<Option<BTreeMap<String, Commitment>>>>,
}
impl LayerNormComponent {
    pub(crate) fn precision(&self) -> Config {
        self.config
    }
    pub(crate) fn layout(&self) -> Layout {
        self.layout
    }
    pub(crate) fn enable_virtual_inputs(&mut self) -> Result<(), &'static str> {
        if self
            .static_roots
            .lock()
            .map_err(|_| "static cache")?
            .is_some()
        {
            return Err("layer norm already frozen");
        }
        self.virtual_inputs = true;
        Ok(())
    }
    pub(crate) fn affine_weights(&self) -> (&[i64], &[i64]) {
        (&self.gamma, &self.beta)
    }
    pub(crate) fn inherit_execution_resources(&mut self, other: &Self) {
        self.backend.inherit_execution_pool(&other.backend);
        self.virtual_inputs = other.virtual_inputs;
        if self.gamma == other.gamma
            && self.beta == other.beta
            && self.config == other.config
            && self.layout == other.layout
            && self.params == other.params
        {
            self.static_roots = other.static_roots.clone();
        }
    }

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
        crate::config::validate_layer_norm(config, 768)?;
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
            backend: zkie_engine::execution::resources::serial_backend(
                Backend::new(params).map_err(|_| "backend")?,
            )?,
            params,
            gamma,
            beta,
            config,
            layout,
            virtual_inputs: false,
            approved: None,
            timings: Mutex::new(Vec::new()),
            static_roots: std::sync::Arc::new(Mutex::new(None)),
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
        let op = graph::op_with_input_mode(self.layout, self.config, self.virtual_inputs)?;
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

    pub(crate) fn decode_public(&self, bytes: &[u8]) -> Result<Commitments, &'static str> {
        use bincode::Options;
        let roots: BTreeMap<String, Commitment> = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(1 << 30)
            .reject_trailing_bytes()
            .deserialize(bytes)
            .map_err(|_| "ln public decoding")?;
        let values = self.static_values();
        let committed: Vec<_> = values
            .keys()
            .filter(|name| !zkie_graph::node::op_node::layer_norm::is_public_constant(name))
            .collect();
        if roots.len() != committed.len() || committed.iter().any(|name| !roots.contains_key(*name))
        {
            return Err("ln public root set");
        }
        let specs = self
            .kinds()
            .into_iter()
            .map(|k| self.spec(k, &roots, &values))
            .collect::<Result<Vec<_>, _>>()?;
        let dag = Self::dag(&specs)?;
        Ok(Commitments {
            roots,
            data: None,
            specs,
            dag,
        })
    }
    fn static_values(&self) -> BTreeMap<String, Vec<i64>> {
        let mut m = BTreeMap::new();
        for (name, value) in [
            ("epsilon", self.config.epsilon as i64),
            ("one", 1),
            ("lmin", self.config.l_min as i64),
            ("target", self.config.target as i64),
        ] {
            m.insert(name.into(), vec![value]);
        }
        let f = self.layout.features_per_chunk;
        for i in 0..self.layout.chunks {
            m.insert(format!("gamma{i}"), self.gamma[i * f..(i + 1) * f].to_vec());
            m.insert(format!("beta{i}"), self.beta[i * f..(i + 1) * f].to_vec());
        }
        m
    }
    fn spec(
        &self,
        kind: Kind,
        roots: &BTreeMap<String, Commitment>,
        values: &BTreeMap<String, Vec<i64>>,
    ) -> Result<CompiledSpec, &'static str> {
        graph::layer_norm::spec(
            self.layout,
            self.config,
            self.params,
            kind,
            roots,
            values,
            self.virtual_inputs,
        )
    }
    fn dag(specs: &[CompiledSpec]) -> Result<ProofDagId, &'static str> {
        graph::layer_norm::dag(specs)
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
        for (name, v) in [("a", &w.a), ("b", &w.b)] {
            m.insert(name.into(), v.clone());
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
        let label = match kind {
            Kind::Mean => "mean",
            Kind::Scale => "scale",
            Kind::Output(_) => "output",
        };
        let _scope = zkie_core::metrics::Scope::new(label);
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
        let cached = self
            .static_roots
            .lock()
            .map_err(|_| "static cache")?
            .clone();
        let roots = if let Some(roots) = cached {
            roots
        } else {
            let mut roots = BTreeMap::new();
            for (name, v) in &values {
                if zkie_graph::node::op_node::layer_norm::is_public_constant(name) {
                    continue;
                }
                let b = self.terminal_backend(name)?;
                let (r, _) = b
                    .commit(&vals(&self.padded_terminal(name, v)?), &mut b.context())
                    .map_err(|_| "static root")?;
                roots.insert(name.clone(), r);
            }
            *self.static_roots.lock().map_err(|_| "static cache")? = Some(roots.clone());
            roots
        };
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
    pub(crate) fn terminal_backend(&self, name: &str) -> Result<Backend, &'static str> {
        let vars = if name == "a" || name == "b" {
            (self.layout.tokens.trailing_zeros() as usize).max(Backend::minimum_num_variables())
        } else if name.starts_with("gamma") || name.starts_with("beta") {
            self.layout.feature_bits as usize
        } else {
            self.backend.num_variables()
        };
        self.backend
            .with_num_variables(vars)
            .map_err(|_| "terminal backend")
    }
    fn padded_terminal(&self, name: &str, values: &[i64]) -> Result<Vec<i64>, &'static str> {
        let b = self.terminal_backend(name)?;
        let len = 1usize
            .checked_shl(b.num_variables() as u32)
            .ok_or("terminal size")?;
        if values.len() > len {
            return Err("terminal size");
        }
        let mut padded = values.to_vec();
        padded.resize(len, 0);
        Ok(padded)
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
impl LayerNormComponent {
    /// Prove claims from a downstream operator using the matching LN inference context.
    pub fn prove_output_claims(
        &self,
        input: &Input,
        c: &Commitments,
        execution: &zkie_engine::execution::context::Context<Output, Witness>,
        claims: &OutputClaims,
    ) -> Result<Proof, &'static str> {
        let (_, witness) = execution
            .for_request(&self.request_key_for_test(input, c)?)
            .ok_or("request context")?;
        self.prove_output_witness(input, c, witness, claims)
    }

    pub(crate) fn prove_output_witness(
        &self,
        input: &Input,
        c: &Commitments,
        witness: &Witness,
        claims: &OutputClaims,
    ) -> Result<Proof, &'static str> {
        if self.virtual_inputs {
            let binding = self.public_input_binding(input, c)?;
            let (proof, pending) =
                self.prove_virtual_output(input, c, witness, claims, &binding)?;
            self.close_public_inputs(input, &pending)?;
            Ok(proof)
        } else {
            self.prove_output_witness_with_data(input, c, witness, claims)
                .map(|(proof, _)| proof)
        }
    }

    pub(crate) fn prove_output_witness_with_data(
        &self,
        input: &Input,
        c: &Commitments,
        witness: &Witness,
        claims: &OutputClaims,
    ) -> Result<(Proof, BTreeMap<String, ProverData>), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("layer-norm");
        self.check(c)?;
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
            let b = self.terminal_backend(name)?;
            let values = self.padded_terminal(name, dynamic.get(name).ok_or("dynamic")?)?;
            let (r, d) = b
                .commit(&vals(&values), &mut b.context())
                .map_err(|_| "dynamic commit")?;
            roots.insert(name.clone(), r);
            data.insert(name.clone(), d);
        }
        let mut ranges = Vec::new();
        for name in &names {
            let (min, width) = self.range_config(name);
            let b = self.terminal_backend(name)?;
            let values = self.padded_terminal(name, &dynamic[name])?;
            ranges.push(zkie_graph::node::op_node::range8::prove(
                &b,
                &roots[name],
                data[name].clone(),
                &values,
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
        Ok((
            Proof {
                dag: c.dag.0,
                dynamic: roots,
                ranges,
                graphs: proofs,
                virtual_graphs: None,
            },
            data,
        ))
    }

    fn public_input_binding(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<Vec<u8>, &'static str> {
        use sha2::{Digest, Sha256};
        self.input_ok(input)?;
        let mut h = Sha256::new();
        h.update(b"layer-norm-public-input-v1");
        h.update(c.dag.0);
        for row in &input.0 {
            for value in row {
                h.update(value.to_le_bytes());
            }
        }
        Ok(h.finalize().to_vec())
    }

    fn close_public_inputs(
        &self,
        input: &Input,
        pending: &OutputClaims,
    ) -> Result<(), &'static str> {
        self.input_ok(input)?;
        if pending.len() != self.layout.chunks {
            return Err("public input claim count");
        }
        let tables = self.packed(input);
        for (chunk, group) in pending.iter().enumerate() {
            if group.is_empty() {
                return Err("public input claim");
            }
            let table = tables.get(&format!("x{chunk}")).ok_or("public input")?;
            for claim in group {
                let value = zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| {
                    scalar(table[i])
                })?;
                if claim.value != value {
                    return Err("public input claim");
                }
            }
        }
        Ok(())
    }

    /// Return input obligations to the enclosing producer for closure.
    pub(crate) fn prove_virtual_output(
        &self,
        input: &Input,
        c: &Commitments,
        witness: &Witness,
        claims: &OutputClaims,
        binding: &[u8],
    ) -> Result<(Proof, OutputClaims), &'static str> {
        if !self.virtual_inputs {
            return Err("layer norm input mode");
        }
        self.input_ok(input)?;
        self.check(c)?;
        if witness.a.len() != self.layout.tokens
            || witness.b.len() != self.layout.tokens
            || witness.tables.len() != self.kinds().len()
        {
            return Err("witness shape");
        }
        let dynamic = self.dynamic_values(input, witness);
        let (mut roots, mut data, mut ranges) = (BTreeMap::new(), BTreeMap::new(), Vec::new());
        for name in ["a", "b"] {
            let backend = self.terminal_backend(name)?;
            let values = self.padded_terminal(name, dynamic.get(name).ok_or("dynamic")?)?;
            let (root, opening) = backend
                .commit(&vals(&values), &mut backend.context())
                .map_err(|_| "dynamic commit")?;
            let (min, width) = self.range_config(name);
            ranges.push(zkie_graph::node::op_node::range8::prove(
                &backend,
                &root,
                opening.clone(),
                &values,
                min,
                width,
            )?);
            roots.insert(name.to_owned(), root);
            data.insert(name.to_owned(), opening);
        }
        let static_data = c.data.as_ref().ok_or("static opening data")?;
        let (graphs, pending) =
            self.dispatch_tensor(zkie_graph::plan::execution::Phase::Prove, |op| {
                let (proof, pending, coverage) = op.prove_virtual_inputs(
                    &self.backend,
                    &c.specs,
                    &roots,
                    &c.roots,
                    &data,
                    static_data,
                    &witness.tables,
                    claims,
                    binding,
                    |kind, p, s, phase| self.drive(kind, p, s, phase),
                )?;
                Ok(((proof, pending), coverage))
            })?;
        Ok((
            Proof {
                dag: c.dag.0,
                dynamic: roots,
                ranges,
                graphs: Vec::new(),
                virtual_graphs: Some(graphs),
            },
            pending,
        ))
    }

    /// Verify local relations; caller must close the returned input obligations.
    pub(crate) fn verify_virtual_output(
        &self,
        c: &Commitments,
        proof: &Proof,
        claims: &OutputClaims,
        binding: &[u8],
    ) -> Result<OutputClaims, &'static str> {
        if !self.virtual_inputs {
            return Err("layer norm input mode");
        }
        self.check(c)?;
        if self.approved != Some(c.dag)
            || proof.dag != c.dag.0
            || !proof.graphs.is_empty()
            || proof.dynamic.len() != 2
            || proof.ranges.len() != 2
        {
            return Err("proof identity");
        }
        for (name, range) in ["a", "b"].iter().zip(&proof.ranges) {
            let (min, width) = self.range_config(name);
            zkie_graph::node::op_node::range8::verify(
                &self.terminal_backend(name)?,
                proof.dynamic.get(*name).ok_or("dynamic root")?,
                min,
                width,
                range,
            )?;
        }
        self.dispatch_tensor(zkie_graph::plan::execution::Phase::Verify, |op| {
            let (pending, coverage) = op.verify_virtual_inputs(
                &self.backend,
                &c.specs,
                &proof.dynamic,
                &c.roots,
                claims,
                binding,
                proof.virtual_graphs.as_ref().ok_or("virtual graphs")?,
                |kind, p, s, phase| self.drive(kind, p, s, phase),
            )?;
            Ok((pending, coverage))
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
        let _scope = zkie_core::metrics::Scope::new("layer-norm");
        self.input_ok(input)?;
        if self.virtual_inputs {
            let binding = self.public_input_binding(input, c)?;
            let pending = self.verify_virtual_output(c, p, claims, &binding)?;
            return self.close_public_inputs(input, &pending);
        }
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
        self.verify_output_claims_linked(
            c,
            p,
            claims,
            &(0..self.layout.chunks)
                .map(|i| p.dynamic.get(&format!("x{i}")).cloned().ok_or("input root"))
                .collect::<Result<Vec<_>, _>>()?,
        )
    }

    /// The caller must independently authenticate each supplied input root
    /// against its producer before accepting this linked verification.
    pub(crate) fn verify_output_claims_linked(
        &self,
        c: &Commitments,
        p: &Proof,
        claims: &OutputClaims,
        linked_roots: &[Commitment],
    ) -> Result<(), &'static str> {
        self.check(c)?;
        let names = self.names();
        let kinds = self.kinds();
        if self.approved != Some(c.dag)
            || p.dag != c.dag.0
            || p.graphs.len() != kinds.len()
            || p.ranges.len() != names.len()
            || p.dynamic.len() != names.len()
            || linked_roots.len() != self.layout.chunks
            || linked_roots
                .iter()
                .enumerate()
                .any(|(i, root)| p.dynamic.get(&format!("x{i}")) != Some(root))
        {
            return Err("linked ln input roots");
        }
        for (name, range) in names.iter().zip(&p.ranges) {
            let (min, width) = self.range_config(name);
            let b = self.terminal_backend(name)?;
            zkie_graph::node::op_node::range8::verify(
                &b,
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
impl LayerNormComponent {
    pub fn commit_static(&self) -> Result<Commitments, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("static-layer-norm");
        let mut roots = BTreeMap::new();
        let mut data = BTreeMap::new();
        let values = self.static_values();
        for (name, v) in &values {
            if zkie_graph::node::op_node::layer_norm::is_public_constant(name) {
                continue;
            }
            let b = self.terminal_backend(name)?;
            let values = self.padded_terminal(name, v)?;
            let (result, timing) =
                zkie_engine::metrics::timing::measure_node("commit", roots.len() as u64, || {
                    b.commit(&vals(&values), &mut b.context())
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
            graph::build_with_input_mode(
                self.layout,
                kind,
                self.config,
                Some(&specs[i]),
                self.virtual_inputs,
            )?
            .plan
            .prepare_compute()?;
        }
        *self.static_roots.lock().map_err(|_| "static cache")? = Some(roots.clone());
        Ok(Commitments {
            roots,
            data: Some(data),
            specs,
            dag,
        })
    }
    #[doc(hidden)]
    pub fn request_key_for_test(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<RequestKey, &'static str> {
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
    pub fn compute_component(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<(Output, Witness), &'static str> {
        self.input_ok(input)?;
        self.check(c)?;
        let op = graph::op_with_input_mode(self.layout, self.config, self.virtual_inputs)?;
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
    #[doc(hidden)]
    pub fn prove_witness_for_test(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, &'static str> {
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
            let b = self.terminal_backend(name)?;
            let values = self.padded_terminal(name, dynamic.get(name).ok_or("dynamic")?)?;
            let (r, d) = b
                .commit(&vals(&values), &mut b.context())
                .map_err(|_| "dynamic commit")?;
            roots.insert(name.clone(), r);
            data.insert(name.clone(), d);
        }
        let mut ranges = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let (min, width) = self.range_config(name);
            let b = self.terminal_backend(name)?;
            let values = self.padded_terminal(name, &dynamic[name])?;
            let (r, t) = zkie_engine::metrics::timing::measure_node("prove", i as u64, || {
                zkie_graph::node::op_node::range8::prove(
                    &b,
                    &roots[name],
                    data[name].clone(),
                    &values,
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
            virtual_graphs: None,
        })
    }
    #[doc(hidden)]
    pub fn verify_for_test(
        &self,
        statement: &Statement,
        c: &Commitments,
        p: &Proof,
    ) -> Result<(), &'static str> {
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
            let b = self.terminal_backend(name)?;
            let (r, t) = zkie_engine::metrics::timing::measure_node("verify", i as u64, || {
                zkie_graph::node::op_node::range8::verify(
                    &b,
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

#[cfg(test)]
mod static_cache_tests {
    use super::*;
    use crate::config::q12_config;
    #[test]
    fn cached_static_roots_remain_bound_to_configuration() {
        let params = Parameters {
            version: 1,
            num_variables: 9,
            security_bits: 32,
            pow_bits: 10,
        };
        let m =
            LayerNormComponent::new(vec![0; 768], vec![0; 768], params, q12_config(), 2).unwrap();
        let mut c = m.commit_static().unwrap();
        assert!(m.static_roots.lock().unwrap().is_some());
        m.check(&c).unwrap();
        let key = c.roots.keys().next().unwrap().clone();
        c.roots.remove(&key);
        assert!(m.check(&c).is_err());
        let mut matching =
            LayerNormComponent::new(vec![0; 768], vec![0; 768], params, q12_config(), 2).unwrap();
        matching.inherit_execution_resources(&m);
        assert!(std::sync::Arc::ptr_eq(
            &matching.static_roots,
            &m.static_roots
        ));
        let mut gamma = vec![0; 768];
        gamma[0] = 1;
        let mut other =
            LayerNormComponent::new(gamma, vec![0; 768], params, q12_config(), 2).unwrap();
        other.inherit_execution_resources(&m);
        assert!(!std::sync::Arc::ptr_eq(
            &other.static_roots,
            &m.static_roots
        ));
    }
}

#[cfg(test)]
mod virtual_input_tests {
    use super::*;
    use zkie_core::protocols::tensor::public::evaluate;

    #[test]
    fn virtual_public_input_model_path_binds_request_and_closes_claims() {
        let params = Parameters {
            version: 1,
            num_variables: 9,
            security_bits: 32,
            pow_bits: 10,
        };
        let mut model = LayerNormComponent::new(
            vec![4096; 768],
            vec![0; 768],
            params,
            crate::config::q12_config(),
            2,
        )
        .unwrap();
        model.enable_virtual_inputs().unwrap();
        let c = model.commit_static().unwrap();
        let input = Input(vec![
            vec![0; 768],
            (0..768).map(|i| (i % 17) as i64 - 8).collect(),
        ]);
        let (out, witness) = model.compute_component(&input, &c).unwrap();
        let point = vec![Scalar::new(3); model.backend.num_variables()];
        let claims: OutputClaims = (0..model.layout.chunks)
            .map(|chunk| {
                let table: Vec<_> = (0..model.layout.lanes)
                    .map(|i| scalar(out.0[i / 256][chunk * 256 + i % 256]))
                    .collect();
                vec![zkie_graph::Claim {
                    point: point.clone(),
                    value: evaluate(&point, |i| table[i]).unwrap(),
                }]
            })
            .collect();
        let proof = model
            .prove_output_witness(&input, &c, &witness, &claims)
            .unwrap();
        let mut verifier = LayerNormComponent::verifier(
            vec![4096; 768],
            vec![0; 768],
            params,
            crate::config::q12_config(),
            2,
            c.dag,
        )
        .unwrap();
        verifier.enable_virtual_inputs().unwrap();
        verifier
            .verify_output_claims(&input, &c.public(), &proof, &claims)
            .unwrap();
        let mut changed = input.clone();
        changed.0[0][0] += 1;
        assert!(verifier
            .verify_output_claims(&changed, &c.public(), &proof, &claims)
            .is_err());
        let mut wrong = claims.clone();
        wrong[0][0].value += Scalar::new(1);
        assert!(verifier
            .verify_output_claims(&input, &c.public(), &proof, &wrong)
            .is_err());
    }

    #[test]
    fn deferred_layer_norm_claims_close_against_public_input() {
        let params = Parameters {
            version: 1,
            num_variables: 9,
            security_bits: 32,
            pow_bits: 10,
        };
        let mut model = LayerNormComponent::new(
            vec![4096; 768],
            vec![0; 768],
            params,
            crate::config::q12_config(),
            2,
        )
        .unwrap();
        model.virtual_inputs = true;
        let commitments = model.commit_static().unwrap();
        let input = Input(vec![
            vec![0; 768],
            (0..768).map(|i| (i % 17) as i64 - 8).collect(),
        ]);
        let (output, witness) = model.compute_component(&input, &commitments).unwrap();
        let mut dynamic_roots = BTreeMap::new();
        let mut dynamic_data = BTreeMap::new();
        let dynamic = model.dynamic_values(&input, &witness);
        for name in ["a", "b"] {
            let backend = model.terminal_backend(name).unwrap();
            let values = model.padded_terminal(name, &dynamic[name]).unwrap();
            let (root, data) = backend
                .commit(&vals(&values), &mut backend.context())
                .unwrap();
            dynamic_roots.insert(name.to_string(), root);
            dynamic_data.insert(name.to_string(), data);
        }
        let point = vec![Scalar::new(3); model.backend.num_variables()];
        let mut claims = Vec::new();
        for chunk in 0..model.layout.chunks {
            let table: Vec<_> = (0..model.layout.lanes)
                .map(|i| scalar(output.0[i / 256][chunk * 256 + i % 256]))
                .collect();
            let value = evaluate(&point, |i| table[i]).unwrap();
            claims.push(vec![zkie_graph::Claim {
                point: point.clone(),
                value,
            }]);
        }
        let op = graph::op_with_input_mode(model.layout, model.config, true).unwrap();
        let (proof, pending, _) = op
            .prove_virtual_inputs(
                &model.backend,
                &commitments.specs,
                &dynamic_roots,
                &commitments.roots,
                &dynamic_data,
                commitments.data.as_ref().unwrap(),
                &witness.tables,
                &claims,
                b"public-input-test",
                |kind, p, s, phase| model.drive(kind, p, s, phase),
            )
            .unwrap();
        let (checked, _) = op
            .verify_virtual_inputs(
                &model.backend,
                &commitments.specs,
                &dynamic_roots,
                &commitments.roots,
                &claims,
                b"public-input-test",
                &proof,
                |kind, p, s, phase| model.drive(kind, p, s, phase),
            )
            .unwrap();
        assert_eq!(pending.len(), 3);
        for (chunk, group) in checked.iter().enumerate() {
            assert_eq!(group.len(), pending[chunk].len());
            let x = &dynamic[&format!("x{chunk}")];
            for claim in group {
                assert_eq!(
                    claim.value,
                    evaluate(&claim.point, |i| scalar(x[i])).unwrap()
                );
            }
        }
        assert!(op
            .verify_virtual_inputs(
                &model.backend,
                &commitments.specs,
                &dynamic_roots,
                &commitments.roots,
                &claims,
                b"wrong-request",
                &proof,
                |kind, p, s, phase| model.drive(kind, p, s, phase),
            )
            .is_err());
    }
}

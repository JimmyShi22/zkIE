//! Full fixed-Q8 block graph experiment. Numeric matching and individual proof
//! tests are not full Model acceptance until Model and port contracts are bound.
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::builder::Builder;
use zkie_graph::{plan::execution::Slot, plan::runtime as c};
fn scalar(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 32) % 65) as i64 - 32
    }
    fn matrix(&mut self, n: usize, m: usize) -> Vec<Vec<i64>> {
        (0..n)
            .map(|_| (0..m).map(|_| self.next()).collect())
            .collect()
    }
    fn vector(&mut self, n: usize, offset: i64) -> Vec<i64> {
        (0..n).map(|_| offset + self.next()).collect()
    }
}
struct Weights {
    mat: Vec<Vec<Vec<i64>>>,
    bias: Vec<Vec<i64>>,
    gamma: Vec<Vec<i64>>,
    beta: Vec<Vec<i64>>,
}
fn generate(seed: u64, config: crate::config::BlockConfig) -> (Vec<Vec<i64>>, Weights) {
    let mut r = Rng(seed);
    let input = r.matrix(3, 4);
    let mat = vec![
        r.matrix(4, 4),
        r.matrix(4, 4),
        r.matrix(4, 4),
        r.matrix(4, 4),
        r.matrix(16, 4),
        r.matrix(4, 16),
    ];
    let gamma1 = r.vector(4, 1i64 << config.nodes.ln1.output_fraction_bits);
    let beta1 = r.vector(4, 0);
    let gamma2 = r.vector(4, 1i64 << config.nodes.ln2.output_fraction_bits);
    let beta2 = r.vector(4, 0);
    let bias = vec![
        r.vector(4, 0),
        r.vector(4, 0),
        r.vector(4, 0),
        r.vector(4, 0),
        r.vector(16, 0),
        r.vector(4, 0),
    ];
    (
        input,
        Weights {
            mat,
            bias,
            gamma: vec![gamma1, gamma2],
            beta: vec![beta1, beta2],
        },
    )
}
pub fn values(seed: u64) -> HashMap<&'static str, Vec<Scalar>> {
    configured_values(seed, crate::config::BlockConfig::default())
}
fn configured_values(
    seed: u64,
    config: crate::config::BlockConfig,
) -> HashMap<&'static str, Vec<Scalar>> {
    let (input, w) = generate(seed, config);
    let mut m = HashMap::new();
    let (ga, gb) = zkie_graph::node::op_node::gelu::relation::tables();
    m.insert(
        "exp_lut",
        zkie_graph::node::op_node::exponential::relation::static_table()
            .into_iter()
            .map(Scalar::new)
            .collect(),
    );
    m.insert("gelu_a", ga.into_iter().map(scalar).collect());
    m.insert("gelu_b", gb.into_iter().map(scalar).collect());
    m.insert(
        "input",
        (0..256)
            .map(|i| {
                let f = i & 3;
                let row = (i >> 4) & 3;
                scalar(if row < 3 { input[row][f] } else { 0 })
            })
            .collect(),
    );
    let scale = 1i64
        << config
            .nodes
            .shared_scale_bits()
            .expect("validated shared scale");
    let epsilon =
        1i64 << (config.nodes.ln1.variance_fraction_bits - config.nodes.ln1.input_fraction_bits);
    let rad_bits = config
        .nodes
        .terminal_fraction_bits("scale_rad")
        .expect("validated attention scale");
    m.insert("q", vec![scalar(scale); 256]);
    m.insert("epsilon", vec![scalar(epsilon); 256]);
    m.insert("four", vec![scalar(4); 256]);
    m.insert("scale_rad", vec![scalar(2i64 << rad_bits); 256]);
    m.insert(
        "mask",
        (0..256)
            .map(|i| {
                let key = i & 3;
                let row = (i >> 2) & 3;
                scalar(i64::from(if row < 3 { key <= row } else { key == 0 }))
            })
            .collect(),
    );
    for (idx, (gn, bn)) in [("g1", "n1"), ("g2", "n2")].into_iter().enumerate() {
        m.insert(gn, (0..256).map(|i| scalar(w.gamma[idx][i & 3])).collect());
        m.insert(bn, (0..256).map(|i| scalar(w.beta[idx][i & 3])).collect());
    }
    for (idx, (wn, bn, ib, ob)) in [
        ("wq", "bq", 2, 2),
        ("wk", "bk", 2, 2),
        ("wv", "bv", 2, 2),
        ("wo", "bo", 2, 2),
        ("w1", "bf", 2, 4),
        ("w2", "b2", 4, 2),
    ]
    .into_iter()
    .enumerate()
    {
        m.insert(
            wn,
            (0..256)
                .map(|i| {
                    let k = i & ((1 << ib) - 1);
                    let j = (i >> ib) & ((1 << ob) - 1);
                    scalar(w.mat[idx][j][k])
                })
                .collect(),
        );
        m.insert(
            bn,
            (0..256)
                .map(|i| {
                    let j = (i >> ib) & ((1 << ob) - 1);
                    scalar(w.bias[idx][j])
                })
                .collect(),
        );
    }
    m
}
pub fn try_build(
    b: &Backend,
    spec: Option<&zkie_graph::numeric::contract::CompiledSpec>,
) -> Result<
    (
        c::Plan,
        HashMap<&'static str, Slot>,
        HashMap<&'static str, Slot>,
        Slot,
    ),
    &'static str,
> {
    try_build_configured(b, spec, crate::config::BlockConfig::default())
}
fn try_build_configured(
    b: &Backend,
    spec: Option<&zkie_graph::numeric::contract::CompiledSpec>,
    config: crate::config::BlockConfig,
) -> Result<
    (
        c::Plan,
        HashMap<&'static str, Slot>,
        HashMap<&'static str, Slot>,
        Slot,
    ),
    &'static str,
> {
    config.validate()?;
    let mut g = Builder::new();
    let mut roots = HashMap::new();
    for name in [
        "input",
        "q",
        "epsilon",
        "four",
        "scale_rad",
        "mask",
        "exp_lut",
        "gelu_a",
        "gelu_b",
        "g1",
        "n1",
        "g2",
        "n2",
        "wq",
        "bq",
        "wk",
        "bk",
        "wv",
        "bv",
        "wo",
        "bo",
        "w1",
        "bf",
        "w2",
        "b2",
    ] {
        roots.insert(
            name,
            if name == "input" {
                g.terminal()
            } else {
                g.static_terminal()
            },
        );
    }
    let t = |name| roots[name];
    let mut stages = HashMap::new();
    let x = t("input");
    let ln1 = g.layernorm(x, t("g1"), t("n1"), t("four"), t("q"), t("epsilon"))?;
    stages.insert("layernorm1", ln1);
    let q = g.linear(ln1, t("wq"), t("bq"), t("q"), 2, 2)?;
    stages.insert("q", q);
    let k = g.linear(ln1, t("wk"), t("bk"), t("q"), 2, 2)?;
    stages.insert("k", k);
    let v = g.linear(ln1, t("wv"), t("bv"), t("q"), 2, 2)?;
    stages.insert("v", v);
    let qp = g.permute(q, [0, 1, 4, 5, 2, 3, 6, 7])?;
    let prod = g.mul(qp, k)?;
    let sum = g.sum(prod, 0)?;
    let scale = g.sqrt(t("scale_rad"))?;
    let score = g.div(sum, scale)?;
    let soft_scores = g.permute(score, [5, 4, 2, 3, 0, 1, 6, 7])?;
    stages.insert("scores", soft_scores);
    let probs = g.softmax_with_table(soft_scores, t("mask"), t("q"), b, t("exp_lut"))?;
    stages.insert("probabilities", probs);
    let attp = g.permute(probs, [4, 5, 2, 3, 1, 0, 6, 7])?;
    let pv = g.mul(attp, v)?;
    let v0 = g.sum(pv, 4)?;
    let v1 = g.sum(v0, 5)?;
    let att = g.div(v1, t("q"))?;
    let att = g.permute(att, [0, 1, 4, 5, 2, 3, 6, 7])?;
    stages.insert("attention", att);
    let proj = g.linear(att, t("wo"), t("bo"), t("q"), 2, 2)?;
    stages.insert("projection", proj);
    let res1 = g.add_op(x, proj)?;
    stages.insert("residual1", res1);
    let ln2 = g.layernorm(res1, t("g2"), t("n2"), t("four"), t("q"), t("epsilon"))?;
    stages.insert("layernorm2", ln2);
    let expand = g.linear(ln2, t("w1"), t("bf"), t("q"), 2, 4)?;
    stages.insert("expansion", expand);
    let gelu = g.gelu_with_tables(expand, b, t("gelu_a"), t("gelu_b"))?;
    stages.insert("gelu", gelu);
    let mlp = g.linear(gelu, t("w2"), t("b2"), t("q"), 4, 2)?;
    stages.insert("mlp_projection", mlp);
    let output = g.add_op(res1, mlp)?;
    stages.insert("output", output);
    Ok((
        if let Some(spec) = spec {
            g.finish_numeric(output, spec)?
        } else {
            g.finish(output, true)?
        },
        roots,
        stages,
        output,
    ))
}
pub fn backend() -> Backend {
    zkie_engine::execution::resources::serial_backend(
        Backend::new(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap(),
    )
    .unwrap()
}

/// Convenience wrapper for research tests with verifier-owned configuration.
pub fn build(
    b: &Backend,
    spec: Option<&zkie_graph::numeric::contract::CompiledSpec>,
) -> (
    c::Plan,
    HashMap<&'static str, Slot>,
    HashMap<&'static str, Slot>,
    Slot,
) {
    try_build(b, spec).expect("reviewed graph")
}

use p3_field::PrimeField64;
use zkie_core::pcs::whir::{Commitment, ProverData};
use zkie_engine::{execution::context::RequestKey, Model, ProvingInput};
use zkie_graph::numeric::contract::{
    CompiledSpec, Conversion, ErrorBudget, NumericPort, ProofDagId, Rounding,
};

/// Public fixed-Q8 input: three rows of four signed raw integers.
#[derive(Clone)]
pub struct Input(pub Vec<Vec<i64>>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
/// Self-identifying Model proof. The verifier still requires an independently
/// approved graph identity; the embedded value is not an approval.
pub struct BlockProof {
    pub dag: ProofDagId,
    inner: c::Proof,
}
impl BlockProof {
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = self.dag.0.to_vec();
        out.extend(self.inner.to_bytes()?);
        Ok(out)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < 32 {
            return Err("proof identity");
        }
        let mut id = [0u8; 32];
        id.copy_from_slice(&bytes[..32]);
        Ok(Self {
            dag: ProofDagId(id),
            inner: c::Proof::from_bytes(&bytes[32..])?,
        })
    }
    #[cfg(debug_assertions)]
    pub fn research_omit_item(&mut self, i: usize) -> Result<(), &'static str> {
        self.inner.research_omit_item(i)
    }
    #[cfg(debug_assertions)]
    pub fn research_replace_item(&mut self, d: usize, s: usize) -> Result<(), &'static str> {
        self.inner.research_replace_item(d, s)
    }
    #[cfg(debug_assertions)]
    pub fn research_replace_intermediate_root(&mut self) -> Result<(), &'static str> {
        self.inner.research_replace_intermediate_root()
    }
    #[cfg(debug_assertions)]
    pub fn research_replace_terminal_opening(&mut self) -> Result<(), &'static str> {
        self.inner.research_replace_terminal_opening()
    }
}
pub struct Witness {
    tables: HashMap<Slot, Vec<Scalar>>,
}
pub struct Commitments {
    roots: HashMap<Slot, Commitment>,
    data: Option<HashMap<Slot, ProverData>>,
    spec: CompiledSpec,
    dag: ProofDagId,
}
impl Commitments {
    pub fn dag_id(&self) -> ProofDagId {
        self.dag
    }
    pub fn node_configs(&self) -> &zkie_graph::node::config::FrozenNodeConfigs {
        &self.spec.node_configs
    }
    pub fn public(&self) -> Self {
        Self {
            roots: self.roots.clone(),
            data: None,
            spec: self.spec.clone(),
            dag: self.dag,
        }
    }
    #[cfg(any(test, debug_assertions))]
    pub fn research_replace_static_root(&mut self) -> Result<(), &'static str> {
        let mut entries = self.roots.iter();
        let (_, first) = entries.next().ok_or("static roots")?;
        let first = first.clone();
        let second = entries
            .find(|(_, root)| **root != first)
            .map(|(slot, _)| *slot)
            .ok_or("different static roots")?;
        self.roots.insert(second, first);
        Ok(())
    }
}
pub use zkie_engine::metrics::timing::NodeTiming;
struct PreparedExecution {
    roots: HashMap<Slot, Commitment>,
    spec: CompiledSpec,
    dag: ProofDagId,
    plan: c::Plan,
    slots: HashMap<&'static str, Slot>,
    root: Slot,
    values: HashMap<&'static str, Vec<Scalar>>,
}
pub struct Block {
    scheduler: Box<
        dyn zkie_engine::scheduler::Scheduler<
            zkie_graph::plan::execution::DispatchError<&'static str>,
        >,
    >,
    backend: Backend,
    params: Parameters,
    config: crate::config::BlockConfig,
    seed: u64,
    approved: Option<ProofDagId>,
    timings: std::cell::RefCell<Vec<NodeTiming>>,
    calls: std::cell::Cell<usize>,
    prepared: std::cell::RefCell<Option<std::rc::Rc<PreparedExecution>>>,
}
impl Block {
    pub fn new(seed: u64, params: Parameters) -> Result<Self, &'static str> {
        Self::new_with_config(seed, params, crate::config::BlockConfig::default())
    }
    pub fn new_with_config(
        seed: u64,
        params: Parameters,
        config: crate::config::BlockConfig,
    ) -> Result<Self, &'static str> {
        config.validate()?;
        if params.num_variables != 8 {
            return Err("backend shape");
        }
        Ok(Self {
            scheduler: Box::new(zkie_engine::scheduler::Sequential),
            backend: zkie_engine::execution::resources::serial_backend(
                Backend::new(params).map_err(|_| "backend")?,
            )?,
            params,
            config,
            seed,
            approved: None,
            timings: std::cell::RefCell::new(Vec::new()),
            calls: std::cell::Cell::new(0),
            prepared: std::cell::RefCell::new(None),
        })
    }
    pub fn config(&self) -> crate::config::BlockConfig {
        self.config
    }
    pub fn with_scheduler(
        mut self,
        scheduler: Box<
            dyn zkie_engine::scheduler::Scheduler<
                zkie_graph::plan::execution::DispatchError<&'static str>,
            >,
        >,
    ) -> Self {
        self.scheduler = scheduler;
        self
    }
    pub fn new_verifier(
        seed: u64,
        params: Parameters,
        approved: ProofDagId,
    ) -> Result<Self, &'static str> {
        Self::new_verifier_with_config(
            seed,
            params,
            crate::config::BlockConfig::default(),
            approved,
        )
    }
    pub fn new_verifier_with_config(
        seed: u64,
        params: Parameters,
        config: crate::config::BlockConfig,
        approved: ProofDagId,
    ) -> Result<Self, &'static str> {
        let mut b = Self::new_with_config(seed, params, config)?;
        b.approved = Some(approved);
        Ok(b)
    }
    pub fn compute_calls(&self) -> usize {
        self.calls.get()
    }
    pub fn timings(&self) -> Vec<NodeTiming> {
        self.timings.borrow().clone()
    }
    pub fn clear_timings(&self) {
        self.timings.borrow_mut().clear();
    }
    fn drive<C>(
        &self,
        p: &zkie_graph::plan::execution::Program<C, &'static str>,
        s: &mut C,
        phase: zkie_graph::plan::execution::Phase,
    ) -> Result<(), &'static str> {
        zkie_engine::scheduler::execute(
            &*self.scheduler,
            p,
            phase,
            s,
            Some(&mut |event| {
                self.timings.borrow_mut().push(event);
            }),
        )
        .map_err(|_| "graph traversal")
    }
    fn check(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<std::rc::Rc<PreparedExecution>, &'static str> {
        if input.0.len() != self.config.sequence_len
            || input
                .0
                .iter()
                .any(|r| r.len() != self.config.hidden || r.iter().any(|x| !(-32..=32).contains(x)))
        {
            return Err("input domain");
        }
        if let Some(prepared) = self.prepared.borrow().as_ref() {
            if prepared.dag == c.dag && prepared.spec == c.spec && prepared.roots == c.roots {
                return Ok(prepared.clone());
            }
        }
        if c.spec.id().map_err(|_| "spec")? != c.dag {
            return Err("dag");
        }
        let (expected, id) =
            numeric_spec(&self.backend, self.params, self.seed, self.config, &c.roots)?;
        if expected != c.spec || id != c.dag {
            return Err("static configuration");
        }
        let (plan, slots, _, root) =
            try_build_configured(&self.backend, Some(&c.spec), self.config)?;
        if c.roots.len() + 1 != slots.len()
            || slots
                .iter()
                .any(|(name, slot)| *name != "input" && !c.roots.contains_key(slot))
        {
            return Err("static roots");
        }
        let prepared = std::rc::Rc::new(PreparedExecution {
            roots: c.roots.clone(),
            spec: c.spec.clone(),
            dag: c.dag,
            plan,
            slots,
            root,
            values: configured_values(self.seed, self.config),
        });
        self.prepared.replace(Some(prepared.clone()));
        Ok(prepared)
    }
}
fn packed_input(input: &Input) -> Vec<Scalar> {
    (0..256)
        .map(|i| {
            let f = i & 3;
            let row = (i >> 4) & 3;
            scalar(if row < 3 { input.0[row][f] } else { 0 })
        })
        .collect()
}
fn signed_value(x: Scalar) -> i64 {
    let n = x.as_canonical_u64();
    const P: u64 = 18446744069414584321;
    if n > P / 2 {
        (i128::from(n) - i128::from(P)) as i64
    } else {
        n as i64
    }
}
use zkie_graph::numeric::bounds::Bound;
fn numeric_spec(
    b: &Backend,
    params: Parameters,
    seed: u64,
    config: crate::config::BlockConfig,
    roots: &HashMap<Slot, Commitment>,
) -> Result<(CompiledSpec, ProofDagId), &'static str> {
    config.validate()?;
    let (plan, slots, stages, _) = try_build_configured(b, None, config)?;
    let vals = configured_values(seed, config);
    let mut map = HashMap::<Slot, Bound>::new();
    for (name, slot) in &slots {
        let frac = config.nodes.terminal_fraction_bits(name)?;
        let (lo, hi) = if *name == "input" {
            (-32, 32)
        } else {
            let vs: Vec<_> = vals[name].iter().copied().map(signed_value).collect();
            (
                i128::from(*vs.iter().min().ok_or("empty")?),
                i128::from(*vs.iter().max().ok_or("empty")?),
            )
        };
        map.insert(*slot, Bound { lo, hi, frac });
    }
    for (out, inputs, _version) in plan.numeric_nodes()? {
        if inputs.is_empty() {
            if !map.contains_key(&out) {
                return Err("terminal metadata");
            }
            continue;
        }
        let bounds: Vec<_> = inputs
            .iter()
            .map(|slot| map.get(slot).copied().ok_or("input metadata"))
            .collect::<Result<_, _>>()?;
        let bound = plan.infer_numeric_bound(out, &bounds)?;
        map.insert(out, bound);
    }
    // Check each composite instance against the effective graph-derived outputs.
    let n = &config.nodes;
    for (name, frac) in [
        ("layernorm1", n.ln1.output_fraction_bits),
        ("q", n.q.output_fraction_bits),
        ("k", n.k.output_fraction_bits),
        ("v", n.v.output_fraction_bits),
        ("scores", n.attention.score_fraction_bits),
        ("probabilities", n.softmax.output_fraction_bits),
        ("attention", n.attention.output_fraction_bits),
        ("projection", n.output_projection.output_fraction_bits),
        ("residual1", n.residual1.output_fraction_bits),
        ("layernorm2", n.ln2.output_fraction_bits),
        ("expansion", n.expansion.output_fraction_bits),
        ("gelu", n.gelu.output_fraction_bits),
        ("mlp_projection", n.contraction.output_fraction_bits),
        ("output", n.residual2.output_fraction_bits),
    ] {
        if map
            .get(stages.get(name).ok_or("missing configured stage")?)
            .ok_or("missing stage bound")?
            .frac
            != frac
        {
            return Err("composite output precision");
        }
    }
    // Freeze the effective input/output contract of every actual graph instance,
    // including the root, in addition to the separately bound port contracts.
    use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter as NodeParameter};
    let fixed = |bound: Bound| NodeParameter::Fixed {
        total_bits: 62,
        fraction_bits: bound.frac,
        min: bound.lo as i64,
        max: bound.hi as i64,
        rounding: Rounding::Exact,
    };
    let mut node_specs = Vec::new();
    for (slot, inputs, version) in plan.numeric_nodes()? {
        let mut parameters = vec![(
            "output".to_string(),
            fixed(*map.get(&slot).ok_or("node output metadata")?),
        )];
        for (i, input) in inputs.iter().enumerate() {
            parameters.push((
                format!("input-{i}"),
                fixed(*map.get(input).ok_or("node input metadata")?),
            ));
        }
        node_specs.push(NodeConfig {
            instance: slot.0 as u64,
            relation: String::from_utf8(version.to_vec()).map_err(|_| "node version")?,
            parameters,
        });
    }
    let frozen_nodes = FrozenNodeConfigs::compile(node_specs).map_err(|_| "node configuration")?;
    let instances: Vec<_> = plan
        .numeric_nodes()?
        .iter()
        .map(|(slot, _, _)| slot.0 as u64)
        .collect();
    frozen_nodes
        .require_instances(&instances)
        .map_err(|_| "node coverage")?;
    let mut ports = Vec::new();
    for (node, port, slot) in plan.numeric_port_slots()? {
        let v = *map.get(&slot).ok_or("port metadata")?;
        ports.push(NumericPort {
            node,
            port,
            shape: vec![256],
            valid_shape: vec![256],
            encoding: "mle-little-endian".into(),
            min: v.lo as i64,
            max: v.hi as i64,
            total_bits: 62,
            fraction_bits: v.frac,
            zero_point: 0,
            rounding: Rounding::Exact,
            conversion: Conversion::Identity,
            budget: ErrorBudget {
                reference: "fixed-point output quality".into(),
                metric: "absolute".into(),
                aggregation: "item".into(),
                domain: "experimental block inputs".into(),
                numerator: 1000000,
                denominator: 1,
                worst_case: false,
            },
            evidence: "static interval propagation and enforced nonlinear component ranges".into(),
        });
    }
    let mut static_data = Vec::new();
    let mut ordered: Vec<_> = slots.iter().filter(|(name, _)| **name != "input").collect();
    ordered.sort_by_key(|(name, _)| **name);
    for (name, slot) in ordered {
        let root = roots.get(slot).ok_or("static root")?;
        static_data.extend((name.len() as u64).to_le_bytes());
        static_data.extend(name.as_bytes());
        let encoded = bincode::serialize(root).map_err(|_| "root")?;
        static_data.extend((encoded.len() as u64).to_le_bytes());
        static_data.extend(encoded);
    }
    let mut model = b"fixed-q8-transformer-block-research-v1".to_vec();
    model.extend(seed.to_le_bytes());
    model.extend(params.version.to_le_bytes());
    model.extend((params.num_variables as u64).to_le_bytes());
    model.extend((params.security_bits as u64).to_le_bytes());
    model.extend((params.pow_bits as u64).to_le_bytes());
    let mut rules =
        b"3x4;2-head;ff16;q8;rne;causal;fixed-tables;merged-claims;per-node-config-v2".to_vec();
    rules.extend(config.nodes.encode());
    let spec = CompiledSpec {
        shape_authority: None,
        approved_graph: plan.proof_graph_layout()?.canonical_topology(),
        model,
        relation_versions: plan.relation_versions()?,
        static_commitments: static_data,
        rules,
        node_configs: frozen_nodes,
        data_nodes: plan.data_specs(&ports)?,
        ports,
    };
    let id = spec.id().map_err(|_| "numeric spec")?;
    Ok((spec, id))
}
mod commit;
mod inference;
mod prover;
mod verifier;

impl Model for Block {
    type Input = Input;
    type Statement = Statement;
    type Output = Output;
    type Witness = Witness;
    type Commitments = Commitments;
    type Proof = BlockProof;
    type Error = &'static str;
    fn commit(&self) -> Result<Commitments, Self::Error> {
        self.commit_model()
    }
    fn request_key(&self, input: &Input, c: &Commitments) -> Result<RequestKey, Self::Error> {
        self.request_key_model(input, c)
    }
    fn compute(&self, input: &Input, c: &Commitments) -> Result<(Output, Witness), Self::Error> {
        self.compute_model(input, c)
    }
    fn prove_witness(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Self::Proof, Self::Error> {
        self.prove_witness_model(input, c, execution)
    }
    fn verify(
        &self,
        statement: &Statement,
        c: &Commitments,
        proof: &Self::Proof,
    ) -> Result<(), Self::Error> {
        self.verify_model(statement, c, proof)
    }
}

#[cfg(test)]
mod prepared_tests {
    use super::*;
    #[test]
    fn cached_plan_requires_exact_roots_and_frozen_configuration() {
        let p = Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        };
        let m = Block::new(7, p).unwrap();
        let c = m.commit().unwrap();
        let input = Input(
            crate::numeric::run(7)
                .unwrap()
                .input
                .iter()
                .map(|r| r.iter().map(|&v| v as i64).collect())
                .collect(),
        );
        let first = m.check(&input, &c).unwrap();
        let second = m.check(&input, &c.public()).unwrap();
        assert!(std::rc::Rc::ptr_eq(&first, &second));
        let mut altered = c.public();
        altered.research_replace_static_root().unwrap();
        assert!(m.check(&input, &altered).is_err());
        let mut altered = c.public();
        altered.spec.rules.push(0);
        assert!(m.check(&input, &altered).is_err());
        let third = m.check(&input, &c).unwrap();
        assert!(std::rc::Rc::ptr_eq(&first, &third));
        let mut different = input.clone();
        different.0[0][0] = if different.0[0][0] == 32 {
            31
        } else {
            different.0[0][0] + 1
        };
        for x in [&input, &different] {
            let ctx = m.inference(x, &c).unwrap();
            let key = m.request_key(x, &c).unwrap();
            let (actual, _) = ctx.for_request(&key).unwrap();
            let wide: Vec<Vec<i128>> =
                x.0.iter()
                    .map(|r| r.iter().map(|&v| i128::from(v)).collect())
                    .collect();
            let trace = crate::numeric::run_with_input(7, &wide).unwrap();
            let expected = &trace.stages.iter().find(|s| s.0 == "output").unwrap().1;
            for row in 0..3 {
                for feature in 0..4 {
                    assert_eq!(
                        actual.0[(row << 4) | feature],
                        expected[row][feature] as i64
                    );
                }
            }
        }
    }
}

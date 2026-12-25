//! Composed real GPT-2 LN1, fused QKV and scaled attention score.
use super::{qkv, Input};
use sha2::{Digest, Sha256};
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, Scalar};
use zkie_engine::{
    execution::context::{Context, RequestKey},
    Model, ProvingInput,
};
use zkie_graph::node::op_node::{
    batched_matmul::{proof as matproof, BatchedMatMul, Config as MatConfig},
    linear::{proof::OutputClaim, Range},
};
use zkie_graph::numeric::contract::ProofDagId;
const WIDTH: u8 = 28;
const B: i64 = 1 << (WIDTH - 1);
const HEADS: usize = 12;
const FEATURES: usize = 64;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
pub struct Witness {
    qkv: Context<qkv::Output, qkv::Witness>,
    qkv_output: qkv::Output,
    q: Vec<i64>,
    k: Vec<i64>,
}
pub struct Commitments {
    qkv: qkv::Commitments,
    dag: ProofDagId,
}
impl Commitments {
    pub fn dag_id(&self) -> ProofDagId {
        self.dag
    }
    pub fn qkv_dag_id(&self) -> ProofDagId {
        self.qkv.dag_id()
    }
    pub fn public(&self) -> Self {
        Self {
            qkv: self.qkv.public(),
            dag: self.dag,
        }
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    qkv: qkv::DirectProof,
    score: Option<matproof::TensorProof>,
    ranges: Option<matproof::TensorRangeProof>,
    views: Vec<zkie_graph::node::data_node::tensor_view::Proof>,
    merges: Vec<zkie_engine::execution::claims::Reduction>,
}
impl Proof {
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = b"zkie-attention-score-tensor-v3-range".to_vec();
        out.extend(bincode::serialize(self).map_err(|_| "score proof encode")?);
        Ok(out)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let data = bytes
            .strip_prefix(b"zkie-attention-score-tensor-v3-range")
            .ok_or("score proof version")?;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(8 * 1024 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(data)
            .map_err(|_| "score proof decode")
    }
}
pub struct Gpt2AttentionScore {
    qkv: qkv::Gpt2LnQkv,
    mat: BatchedMatMul,
    backend: Backend,
    tokens: usize,
    approved: Option<ProofDagId>,
    timings: std::sync::Mutex<Vec<(&'static str, u128)>>,
}
fn slices(output: &qkv::Output, tokens: usize) -> Result<(Vec<i64>, Vec<i64>), &'static str> {
    if output.0.len() != tokens * 2304 {
        return Err("qkv output shape");
    }
    let mut q = vec![0; HEADS * tokens * FEATURES];
    let mut k = q.clone();
    for t in 0..tokens {
        for h in 0..HEADS {
            for f in 0..FEATURES {
                let dst = (h * tokens + t) * FEATURES + f;
                q[dst] = output.0[t * 2304 + h * FEATURES + f];
                k[dst] = output.0[t * 2304 + 768 + h * FEATURES + f];
            }
        }
    }
    Ok((q, k))
}
#[cfg(test)]
fn source_claims(
    c: matproof::OperandClaims,
    tokens: usize,
) -> Result<Vec<OutputClaim>, &'static str> {
    if c.left.len() != HEADS || c.right.len() != HEADS {
        return Err("score claim count");
    }
    let token_bits = tokens.trailing_zeros() as usize;
    let mut result = Vec::with_capacity(2 * HEADS);
    for (side, claims) in [c.left, c.right].into_iter().enumerate() {
        for (head, claim) in claims.into_iter().enumerate() {
            if claim.point.len() != 6 + token_bits {
                return Err("score claim point");
            }
            let offset = side * 768 + head * FEATURES;
            let chunk = offset / 1024;
            let subgroup = (offset % 1024) / 64;
            let mut point = claim.point[..6].to_vec();
            for bit in 0..4 {
                point.push(Scalar::new(((subgroup >> bit) & 1) as u64));
            }
            point.extend_from_slice(&claim.point[6..]);
            point.resize(20, Scalar::new(0));
            result.push(OutputClaim {
                chunk,
                point,
                value: claim.value,
            });
        }
    }
    Ok(result)
}
fn binding(
    dag: ProofDagId,
    input: &Input,
    roots: &[Commitment],
    score: &Output,
) -> Result<Vec<u8>, &'static str> {
    let mut h = Sha256::new();
    h.update(b"gpt2-attention-score-request-v1");
    h.update(dag.0);
    h.update((input.0.len() as u64).to_le_bytes());
    for row in &input.0 {
        h.update((row.len() as u64).to_le_bytes());
        for v in row {
            h.update(v.to_le_bytes());
        }
    }
    h.update(bincode::serialize(roots).map_err(|_| "score roots encode")?);
    h.update((score.0.len() as u64).to_le_bytes());
    for v in &score.0 {
        h.update(v.to_le_bytes());
    }
    Ok(h.finalize().to_vec())
}
impl Gpt2AttentionScore {
    pub fn set_execution_resources(
        &mut self,
        resources: &zkie_engine::execution::resources::ExecutionResources,
    ) {
        self.qkv.set_execution_resources(resources);
        self.backend.set_execution_pool(resources.pool());
    }

    pub fn new(
        g: Vec<i64>,
        b: Vec<i64>,
        w: Vec<i64>,
        bias: Vec<i64>,
        tokens: usize,
        security: usize,
        pow: usize,
    ) -> Result<Self, &'static str> {
        if !tokens.is_power_of_two() || !(2..=64).contains(&tokens) {
            return Err("score tokens");
        }
        let qkv =
            qkv::Gpt2LnQkv::new_with_output_fraction(g, b, w, bias, tokens, security, pow, 24)?;
        let range = Range {
            min: -B,
            max: B - 1,
        };
        let mat = BatchedMatMul::new(MatConfig {
            batches: HEADS,
            rows: tokens,
            inner: FEATURES,
            columns: tokens,
            left_fraction_bits: 24,
            right_fraction_bits: 24,
            scale_down_bits: 3,
            left_range: range,
            right_range: range,
        })?;
        let backend = Backend::new(Parameters {
            version: 1,
            num_variables: (HEADS.next_power_of_two() * tokens * FEATURES).trailing_zeros()
                as usize,
            security_bits: security,
            pow_bits: pow,
        })
        .map_err(|_| "score backend")?;
        if tokens != FEATURES {
            return Err("score proof currently requires equal tokens and head dimension");
        }
        Ok(Self {
            qkv,
            mat,
            backend,
            tokens,
            approved: None,
            timings: std::sync::Mutex::new(Vec::new()),
        })
    }
    pub fn verifier(
        g: Vec<i64>,
        b: Vec<i64>,
        w: Vec<i64>,
        bias: Vec<i64>,
        tokens: usize,
        security: usize,
        pow: usize,
        qkv_dag: ProofDagId,
        dag: ProofDagId,
    ) -> Result<Self, &'static str> {
        let mut m = Self::new(
            g.clone(),
            b.clone(),
            w.clone(),
            bias.clone(),
            tokens,
            security,
            pow,
        )?;
        m.qkv = qkv::Gpt2LnQkv::verifier_with_output_fraction(
            g, b, w, bias, tokens, security, pow, qkv_dag, 24,
        )?;
        m.approved = Some(dag);
        Ok(m)
    }
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        self.timings.lock().expect("timings").clone()
    }
    fn record(&self, name: &'static str, start: std::time::Instant) {
        self.timings
            .lock()
            .expect("timings")
            .push((name, start.elapsed().as_nanos()));
    }
    fn dag(&self, c: &qkv::Commitments) -> Result<ProofDagId, &'static str> {
        score_dag(&self.qkv, c, self.mat.config())
    }
    fn check(&self, c: &Commitments) -> Result<(), &'static str> {
        if self.dag(&c.qkv)? != c.dag {
            return Err("score dag");
        }
        Ok(())
    }
}
impl Model for Gpt2AttentionScore {
    type Input = Input;
    type Statement = Statement;
    type Output = Output;
    type Witness = Witness;
    type Commitments = Commitments;
    type Proof = Proof;
    type Error = &'static str;
    fn commit(&self) -> Result<Commitments, Self::Error> {
        let t = std::time::Instant::now();
        let qkv = self.qkv.commit()?;
        self.record("qkv_commit", t);
        let dag = self.dag(&qkv)?;
        Ok(Commitments { qkv, dag })
    }
    fn request_key(&self, input: &Input, c: &Commitments) -> Result<RequestKey, Self::Error> {
        self.check(c)?;
        let mut key = self.qkv.request_key(input, &c.qkv)?;
        key.dag = c.dag;
        Ok(key)
    }
    fn compute(&self, input: &Input, c: &Commitments) -> Result<(Output, Witness), Self::Error> {
        self.check(c)?;
        let t = std::time::Instant::now();
        let ctx = self.qkv.inference(input, &c.qkv)?;
        self.record("qkv_inference", t);
        let (o, _) = ctx
            .for_request(&self.qkv.request_key(input, &c.qkv)?)
            .ok_or("qkv context")?;
        let qkv_output = o.clone();
        let t = std::time::Instant::now();
        let (q, k) = slices(&qkv_output, self.tokens)?;
        let output = Output(self.mat.compute(&q, &k)?);
        self.record("score_inference", t);
        Ok((
            output,
            Witness {
                qkv: ctx,
                qkv_output,
                q,
                k,
            },
        ))
    }
    fn prove_witness(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, Self::Error> {
        self.check(c)?;
        let (output, w) = execution.values();
        let bind = binding(c.dag, input, &[], output)?;
        let t = std::time::Instant::now();
        let (score, q, k) = self
            .mat
            .prove_tensor(&self.backend, &w.q, &w.k, &output.0, &bind)?;
        self.record("score_tensor_prove", t);
        let t = std::time::Instant::now();
        let (ranges, rq, rk) =
            self.mat
                .prove_tensor_ranges(&self.backend, &w.q, &w.k, &bind, WIDTH)?;
        self.record("operand_tensor_ranges_prove", t);
        let t = std::time::Instant::now();
        let tables = vec![
            self.qkv.output_chunk_table(&w.qkv_output, 0)?,
            self.qkv.output_chunk_table(&w.qkv_output, 1)?,
            self.qkv.output_chunk_table(&w.qkv_output, 2)?,
        ];
        let (views, merges, claims) =
            prove_views(&self.backend, self.tokens, &bind, &[q, k, rq, rk], &tables)?;
        self.record("view_claim_merge_prove", t);
        let t = std::time::Instant::now();
        let qkv = self
            .qkv
            .prove_direct(input, &c.qkv, &w.qkv, &bind, &claims)?;
        self.record("qkv_direct_prove", t);
        Ok(Proof {
            qkv,
            score: Some(score),
            ranges: Some(ranges),
            views,
            merges,
        })
    }
    fn verify(
        &self,
        statement: &Statement,
        c: &Commitments,
        proof: &Proof,
    ) -> Result<(), Self::Error> {
        self.check(c)?;
        if self.approved != Some(c.dag) {
            return Err("unapproved score dag");
        }
        if statement
            .output
            .0
            .iter()
            .any(|&v| i128::from(v).abs() > self.mat.accumulator_abs())
        {
            return Err("score output range");
        }
        let bind = binding(c.dag, &statement.input, &[], &statement.output)?;
        let t = std::time::Instant::now();
        let (q, k) = self.mat.verify_tensor(
            &self.backend,
            &statement.output.0,
            &bind,
            proof.score.as_ref().ok_or("missing tensor score")?,
        )?;
        self.record("score_tensor_verify", t);
        let t = std::time::Instant::now();
        let (rq, rk) = self.mat.verify_tensor_ranges(
            &self.backend,
            &bind,
            WIDTH,
            proof.ranges.as_ref().ok_or("missing tensor ranges")?,
        )?;
        self.record("operand_tensor_ranges_verify", t);
        let t = std::time::Instant::now();
        let claims = verify_views(
            &self.backend,
            self.tokens,
            &bind,
            &[q, k, rq, rk],
            &proof.views,
            &proof.merges,
        )?;
        self.record("view_claim_merge_verify", t);
        let t = std::time::Instant::now();
        self.qkv
            .verify_direct(&statement.input, &c.qkv, &bind, &claims, &proof.qkv)?;
        self.record("qkv_direct_verify", t);
        Ok(())
    }
}

impl Gpt2AttentionScore {
    pub(crate) fn tensor_backend(&self) -> &Backend {
        &self.backend
    }
    pub(crate) fn compiled_graph_for(
        &self,
        c: &Commitments,
    ) -> Result<
        (
            zkie_graph::Graph,
            zkie_graph::numeric::contract::CompiledSpec,
            zkie_graph::NodeId,
        ),
        &'static str,
    > {
        self.check(c)?;
        score_graph(&self.qkv, &c.qkv, self.mat.config())
    }
    /// Produce the score relation for a downstream commitment, then route
    /// its Q/K obligations to the existing fused-QKV and LN proofs.
    pub(crate) fn prove_for_consumer(
        &self,
        input: &Input,
        c: &Commitments,
        ctx: &Context<Output, Witness>,
        binding: &[u8],
    ) -> Result<Proof, &'static str> {
        self.check(c)?;
        if binding.is_empty() {
            return Err("score consumer binding");
        }
        let (output, w) = ctx
            .for_request(&self.request_key(input, c)?)
            .ok_or("score context")?;
        let t = std::time::Instant::now();
        let (score, q, k) = self
            .mat
            .prove_tensor(&self.backend, &w.q, &w.k, &output.0, binding)?;
        self.record("score_tensor_prove", t);
        let t = std::time::Instant::now();
        let (ranges, rq, rk) =
            self.mat
                .prove_tensor_ranges(&self.backend, &w.q, &w.k, binding, WIDTH)?;
        self.record("operand_tensor_ranges_prove", t);
        let t = std::time::Instant::now();
        let tables = vec![
            self.qkv.output_chunk_table(&w.qkv_output, 0)?,
            self.qkv.output_chunk_table(&w.qkv_output, 1)?,
            self.qkv.output_chunk_table(&w.qkv_output, 2)?,
        ];
        let (views, merges, claims) = prove_views(
            &self.backend,
            self.tokens,
            binding,
            &[q, k, rq, rk],
            &tables,
        )?;
        self.record("view_claim_merge_prove", t);
        let t = std::time::Instant::now();
        let qkv = self
            .qkv
            .prove_direct(input, &c.qkv, &w.qkv, binding, &claims)?;
        self.record("qkv_direct_prove", t);
        Ok(Proof {
            qkv,
            score: Some(score),
            ranges: Some(ranges),
            views,
            merges,
        })
    }
    pub(crate) fn verify_for_consumer(
        &self,
        input: &Input,
        c: &Commitments,
        binding: &[u8],
        score_root: &Commitment,
        proof: &Proof,
    ) -> Result<(), &'static str> {
        self.check(c)?;
        if self.approved != Some(c.dag) || binding.is_empty() {
            return Err("unapproved score consumer");
        }
        let t = std::time::Instant::now();
        let (q, k) = self.mat.verify_tensor_committed(
            &self.backend,
            score_root,
            binding,
            proof.score.as_ref().ok_or("missing tensor score")?,
        )?;
        self.record("score_tensor_verify", t);
        let t = std::time::Instant::now();
        let (rq, rk) = self.mat.verify_tensor_ranges(
            &self.backend,
            binding,
            WIDTH,
            proof.ranges.as_ref().ok_or("missing tensor ranges")?,
        )?;
        self.record("operand_tensor_ranges_verify", t);
        let t = std::time::Instant::now();
        let claims = verify_views(
            &self.backend,
            self.tokens,
            binding,
            &[q, k, rq, rk],
            &proof.views,
            &proof.merges,
        )?;
        self.record("view_claim_merge_verify", t);
        let t = std::time::Instant::now();
        self.qkv
            .verify_direct(input, &c.qkv, binding, &claims, &proof.qkv)?;
        self.record("qkv_direct_verify", t);
        Ok(())
    }
}
impl Proof {
    pub(crate) fn output_root(&self) -> Result<&Commitment, &'static str> {
        Ok(self
            .score
            .as_ref()
            .ok_or("missing tensor score")?
            .output_root())
    }
}

fn score_dag(
    qkv: &qkv::Gpt2LnQkv,
    c: &qkv::Commitments,
    cfg: MatConfig,
) -> Result<ProofDagId, &'static str> {
    let (_, spec, _) = score_graph(qkv, c, cfg)?;
    spec.id().map_err(|_| "score dag")
}
fn score_graph(
    qkv: &qkv::Gpt2LnQkv,
    c: &qkv::Commitments,
    cfg: MatConfig,
) -> Result<
    (
        zkie_graph::Graph,
        zkie_graph::numeric::contract::CompiledSpec,
        zkie_graph::NodeId,
    ),
    &'static str,
> {
    use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
    use zkie_graph::numeric::contract::{DataSource, DataSpec, Rounding};
    use zkie_graph::port::{ComputeRole, NumericBinding};
    use zkie_graph::{Direction, Edge, EdgeKind, NodeKind, Port};
    let topology = crate::graph::qkv_topology()?;
    let mut graph = topology.graph;
    let mut spec = qkv.compiled_spec_for(c)?;
    let score = graph.add_node(NodeKind::Data);
    let op = graph.add_node(NodeKind::Op);
    let score_data = graph
        .add_port(Port {
            node: score,
            kind: EdgeKind::Claim,
            direction: Direction::Output,
        })
        .map_err(|_| "score port")?;
    let score_op = graph
        .add_port(Port {
            node: op,
            kind: EdgeKind::Claim,
            direction: Direction::Input,
        })
        .map_err(|_| "score port")?;
    graph
        .add_edge(Edge {
            from: score_data,
            to: score_op,
            kind: EdgeKind::Claim,
        })
        .map_err(|_| "score edge")?;
    graph
        .add_numeric_binding(NumericBinding {
            op_port: score_op,
            data: score,
            role: ComputeRole::Write,
        })
        .map_err(|_| "score binding")?;
    let template = spec
        .ports
        .iter()
        .find(|p| p.node == topology.output.0 as u64)
        .ok_or("qkv output port")?
        .clone();
    let bound = i64::try_from((cfg.inner as i128) * (B as i128) * (B as i128))
        .map_err(|_| "score bound")?;
    let shape = vec![cfg.batches as u64, cfg.rows as u64, cfg.columns as u64];
    let score_spec = DataSpec {
        node: score.0 as u64,
        source: DataSource::Virtual {
            producer_port: score_op.0 as u64,
        },
        shape: shape.clone(),
        valid_shape: shape.clone(),
        encoding: "head-row-column-q51-v1".into(),
        total_bits: 62,
        fraction_bits: 51,
        zero_point: 0,
        min: -bound,
        max: bound,
        rounding: Rounding::Exact,
    };
    spec.data_nodes.push(score_spec);
    for (node, port) in [(score, score_data), (op, score_op)] {
        let mut p = template.clone();
        p.node = node.0 as u64;
        p.port = port.0 as u64;
        p.shape = shape.clone();
        p.valid_shape = shape.clone();
        p.encoding = "head-row-column-q51-v1".into();
        p.total_bits = 62;
        p.fraction_bits = 51;
        p.min = -bound;
        p.max = bound;
        p.rounding = Rounding::Exact;
        p.evidence = "authenticated operand ranges and exact matrix relation".into();
        spec.ports.push(p);
    }
    for _ in 0..2 {
        let a = graph
            .add_port(Port {
                node: op,
                kind: EdgeKind::Claim,
                direction: Direction::Output,
            })
            .map_err(|_| "score port")?;
        let b = graph
            .add_port(Port {
                node: topology.output,
                kind: EdgeKind::Claim,
                direction: Direction::Input,
            })
            .map_err(|_| "score port")?;
        graph
            .add_edge(Edge {
                from: a,
                to: b,
                kind: EdgeKind::Claim,
            })
            .map_err(|_| "score edge")?;
        graph
            .add_numeric_binding(NumericBinding {
                op_port: a,
                data: topology.output,
                role: ComputeRole::Read,
            })
            .map_err(|_| "score binding")?;
        for (node, port) in [(op, a), (topology.output, b)] {
            let mut p = template.clone();
            p.node = node.0 as u64;
            p.port = port.0 as u64;
            spec.ports.push(p);
        }
    }
    let a = graph
        .add_port(Port {
            node: op,
            kind: EdgeKind::Transcript,
            direction: Direction::Output,
        })
        .map_err(|_| "score transcript")?;
    let b = graph
        .add_port(Port {
            node: topology.linear,
            kind: EdgeKind::Transcript,
            direction: Direction::Input,
        })
        .map_err(|_| "score transcript")?;
    graph
        .add_edge(Edge {
            from: a,
            to: b,
            kind: EdgeKind::Transcript,
        })
        .map_err(|_| "score transcript")?;
    let mut nodes = spec.node_configs.nodes().to_vec();
    nodes.push(NodeConfig {
        instance: op.0 as u64,
        relation: "tensor-batched-einsum-direct-v2".into(),
        parameters: vec![
            ("heads".into(), Parameter::Unsigned(cfg.batches as u64)),
            (
                "padded_heads".into(),
                Parameter::Unsigned(cfg.batches.next_power_of_two() as u64),
            ),
            (
                "tensor_variables".into(),
                Parameter::Unsigned(
                    (cfg.batches.next_power_of_two() * cfg.rows * cfg.columns).trailing_zeros()
                        as u64,
                ),
            ),
            ("view_source_chunks".into(), Parameter::Unsigned(3)),
            ("rows".into(), Parameter::Unsigned(cfg.rows as u64)),
            ("inner".into(), Parameter::Unsigned(cfg.inner as u64)),
            ("columns".into(), Parameter::Unsigned(cfg.columns as u64)),
            (
                "left_fraction".into(),
                Parameter::Unsigned(cfg.left_fraction_bits as u64),
            ),
            (
                "right_fraction".into(),
                Parameter::Unsigned(cfg.right_fraction_bits as u64),
            ),
            (
                "scale_down_bits".into(),
                Parameter::Unsigned(cfg.scale_down_bits as u64),
            ),
            ("left_min".into(), Parameter::Signed(cfg.left_range.min)),
            ("left_max".into(), Parameter::Signed(cfg.left_range.max)),
            ("right_min".into(), Parameter::Signed(cfg.right_range.min)),
            ("right_max".into(), Parameter::Signed(cfg.right_range.max)),
            ("q_offset".into(), Parameter::Unsigned(0)),
            ("k_offset".into(), Parameter::Unsigned(768)),
            ("fused_width".into(), Parameter::Unsigned(2304)),
            ("output_chunk_columns".into(), Parameter::Unsigned(1024)),
            ("range_width".into(), Parameter::Unsigned(WIDTH as u64)),
        ],
    });
    spec.node_configs = FrozenNodeConfigs::compile(nodes).map_err(|_| "score config")?;
    spec.approved_graph = graph.canonical_topology();
    spec.model.extend(b";attention-score-tensor-v2");
    spec.relation_versions
        .extend(b";tensor-einsum-v1;batch-range-v1;direct-linear-v1;claim-merge-v1");
    spec.rules
        .extend(b";qk-tensor-view;score-q48-scale-q51;direct-qkv");
    graph
        .validate_numeric_ports(&spec)
        .map_err(|_| "score numeric ports")?;
    Ok((graph, spec, score))
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn omit_score(&mut self) {
        self.score = None;
    }
    pub fn swap_operands(&mut self) {
        if self.views.len() >= 2 {
            self.views.swap(0, 1);
        }
    }
    pub fn omit_range(&mut self) {
        self.ranges = None;
    }
    pub fn omit_view(&mut self) {
        self.views.pop();
    }
    pub fn swap_openings(&mut self) {
        self.qkv.swap_bias_openings();
    }
    pub fn omit_qkv(&mut self) {
        self.qkv.omit_linear();
    }
    pub fn omit_ln(&mut self) -> Result<(), &'static str> {
        self.qkv.omit_ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::protocols::arithmetic::matrix::virtual_pair::InputClaim;
    #[test]
    fn every_head_maps_to_its_fused_qkv_column_and_token() {
        let row = 37usize;
        let feature = 11usize;
        let point: Vec<_> = (0..6)
            .map(|b| Scalar::new(((feature >> b) & 1) as u64))
            .chain((0..6).map(|b| Scalar::new(((row >> b) & 1) as u64)))
            .collect();
        let one = |v| InputClaim {
            point: point.clone(),
            value: Scalar::new(v),
        };
        let input = matproof::OperandClaims {
            left: (0..12).map(one).collect(),
            right: (12..24).map(one).collect(),
        };
        let mapped = source_claims(input, 64).unwrap();
        assert_eq!(mapped.len(), 24);
        for (i, c) in mapped.iter().enumerate() {
            let offset = (i / 12) * 768 + (i % 12) * 64 + feature;
            assert_eq!(c.chunk, offset / 1024);
            for bit in 0..10 {
                assert_eq!(
                    c.point[bit],
                    Scalar::new((((offset % 1024) >> bit) & 1) as u64)
                );
            }
            for bit in 0..6 {
                assert_eq!(c.point[10 + bit], Scalar::new(((row >> bit) & 1) as u64));
            }
            assert!(c.point[16..].iter().all(|x| *x == Scalar::new(0)));
        }
    }
}

fn view_layout(tokens: usize, side: usize) -> zkie_graph::node::data_node::tensor_view::Layout {
    zkie_graph::node::data_node::tensor_view::Layout {
        batches: HEADS,
        tokens,
        features: FEATURES,
        source_chunk: 1024,
        offset: side * 768,
        source_chunks: 3,
    }
}
fn as_claim(c: &matproof::TensorClaim) -> zkie_graph::Claim<Vec<Scalar>, Scalar> {
    zkie_graph::Claim {
        point: c.point.clone(),
        value: c.value,
    }
}
fn prove_views(
    b: &Backend,
    tokens: usize,
    binding: &[u8],
    input: &[matproof::TensorClaim],
    tables: &[Vec<Scalar>],
) -> Result<
    (
        Vec<zkie_graph::node::data_node::tensor_view::Proof>,
        Vec<zkie_engine::execution::claims::Reduction>,
        Vec<OutputClaim>,
    ),
    &'static str,
> {
    use zkie_engine::execution::claims as ec;
    use zkie_graph::node::data_node::tensor_view as tv;
    if input.len() != 4 || tables.len() != 3 {
        return Err("view claim count");
    }
    let source = crate::graph::qkv_topology()?.output;
    let mut pending = Vec::new();
    let mut proofs = Vec::new();
    for (i, c) in input.iter().enumerate() {
        let (p, cs) = tv::prove(view_layout(tokens, i % 2), &as_claim(c), tables)?;
        pending.extend(cs.into_iter().map(|x| {
            (
                ec::PolynomialKey {
                    node: source,
                    chunk: x.chunk,
                },
                x.claim,
            )
        }));
        proofs.push(p);
    }
    let sources: Vec<_> = (0..2)
        .map(|chunk| {
            (
                ec::PolynomialKey {
                    node: source,
                    chunk,
                },
                tables[chunk].as_slice(),
            )
        })
        .collect();
    let (claims, merges) = ec::prove_sources(b, binding, pending, &sources)?;
    let claims = claims
        .into_iter()
        .enumerate()
        .map(|(chunk, c)| OutputClaim {
            chunk,
            point: c.point,
            value: c.value,
        })
        .collect();
    Ok((proofs, merges, claims))
}
fn verify_views(
    b: &Backend,
    tokens: usize,
    binding: &[u8],
    input: &[matproof::TensorClaim],
    proofs: &[zkie_graph::node::data_node::tensor_view::Proof],
    merges: &[zkie_engine::execution::claims::Reduction],
) -> Result<Vec<OutputClaim>, &'static str> {
    use zkie_engine::execution::claims as ec;
    use zkie_graph::node::data_node::tensor_view as tv;
    if input.len() != 4 || proofs.len() != 4 || merges.len() != 2 {
        return Err("view proof count");
    }
    let source = crate::graph::qkv_topology()?.output;
    let mut pending = Vec::new();
    for (i, (c, p)) in input.iter().zip(proofs).enumerate() {
        let cs = tv::verify(view_layout(tokens, i % 2), &as_claim(c), p)?;
        pending.extend(cs.into_iter().map(|x| {
            (
                ec::PolynomialKey {
                    node: source,
                    chunk: x.chunk,
                },
                x.claim,
            )
        }));
    }
    let sources: Vec<_> = (0..2)
        .map(|chunk| ec::PolynomialKey {
            node: source,
            chunk,
        })
        .collect();
    let claims = ec::verify_sources(b, binding, pending, &sources, merges)?;
    Ok(claims
        .into_iter()
        .enumerate()
        .map(|(chunk, c)| OutputClaim {
            chunk,
            point: c.point,
            value: c.value,
        })
        .collect())
}

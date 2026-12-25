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
    linear::{
        proof::{OutputClaim, OutputClaimOpenings},
        Range,
    },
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
    qkv: qkv::Proof,
    score: matproof::Proof,
    ranges: matproof::RangeProofs,
    openings: OutputClaimOpenings,
}
impl Proof {
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = b"zkie-attention-score-v1".to_vec();
        out.extend(bincode::serialize(self).map_err(|_| "score proof encode")?);
        Ok(out)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let data = bytes
            .strip_prefix(b"zkie-attention-score-v1")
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
            num_variables: (tokens * FEATURES).trailing_zeros() as usize,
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
        let t = std::time::Instant::now();
        let qkv = self.qkv.prove_private(input, &c.qkv, &w.qkv)?;
        self.record("qkv_prove", t);
        let bind = binding(c.dag, input, &qkv.private_output_roots()?, output)?;
        let t = std::time::Instant::now();
        let (score, score_claims) = self
            .mat
            .prove(&self.backend, &w.q, &w.k, &output.0, &bind)?;
        self.record("score_prove", t);
        let t = std::time::Instant::now();
        let (ranges, range_claims) =
            self.mat
                .prove_operand_ranges(&self.backend, &w.q, &w.k, &bind, WIDTH)?;
        self.record("operand_ranges_prove", t);
        let mut claims = source_claims(score_claims, self.tokens)?;
        claims.extend(source_claims(range_claims, self.tokens)?);
        let t = std::time::Instant::now();
        let openings = self
            .qkv
            .prove_output_claims(&w.qkv_output, &qkv, &bind, &claims)?;
        self.record("qkv_claim_openings_prove", t);
        Ok(Proof {
            qkv,
            score,
            ranges,
            openings,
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
        let t = std::time::Instant::now();
        self.qkv
            .verify_private(&statement.input, &c.qkv, &proof.qkv)?;
        self.record("qkv_verify", t);
        let bind = binding(
            c.dag,
            &statement.input,
            &proof.qkv.private_output_roots()?,
            &statement.output,
        )?;
        let t = std::time::Instant::now();
        let score_claims =
            self.mat
                .verify(&self.backend, &statement.output.0, &bind, &proof.score)?;
        self.record("score_verify", t);
        let t = std::time::Instant::now();
        let range_claims =
            self.mat
                .verify_operand_ranges(&self.backend, &bind, WIDTH, &proof.ranges)?;
        self.record("operand_ranges_verify", t);
        let mut claims = source_claims(score_claims, self.tokens)?;
        claims.extend(source_claims(range_claims, self.tokens)?);
        let t = std::time::Instant::now();
        self.qkv
            .verify_output_claims(&proof.qkv, &bind, &claims, &proof.openings)?;
        self.record("qkv_claim_openings_verify", t);
        Ok(())
    }
}

fn score_dag(
    qkv: &qkv::Gpt2LnQkv,
    c: &qkv::Commitments,
    cfg: MatConfig,
) -> Result<ProofDagId, &'static str> {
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
        relation: "tensor-batched-matmul-virtual-pair-v1".into(),
        parameters: vec![
            ("heads".into(), Parameter::Unsigned(cfg.batches as u64)),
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
    spec.model.extend(b";attention-score-v1");
    spec.relation_versions
        .extend(b";virtual-pair-matmul-v1;bound-range-v1");
    spec.rules
        .extend(b";qk-head-split;score-q48-scale-q51;private-qkv");
    graph
        .validate_numeric_ports(&spec)
        .map_err(|_| "score numeric ports")?;
    spec.id().map_err(|_| "score dag")
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn omit_score(&mut self) {
        self.score.omit_last_product();
    }
    pub fn swap_heads(&mut self) {
        self.score.swap_first_two_products();
    }
    pub fn omit_range(&mut self) {
        self.ranges.omit_last_range();
    }
    pub fn omit_opening(&mut self) {
        self.openings.omit_last();
    }
    pub fn swap_openings(&mut self) {
        self.openings.swap_first_two();
    }
    pub fn omit_qkv(&mut self) {
        self.qkv.omit_linear_chunk();
    }
    pub fn omit_ln(&mut self) -> Result<(), &'static str> {
        self.qkv.omit_ln_graph()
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

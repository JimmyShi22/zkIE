//! Composed real GPT-2 LN1, fused QKV and scaled attention score.
use super::{block::Input, qkv};
use sha2::{Digest, Sha256};
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, Scalar};
use zkie_engine::{execution::context::RequestKey, ProvingInput};
use zkie_graph::node::op_node::{
    batched_matmul::{proof as matproof, BatchedMatMul, Config as MatConfig},
    linear::{proof::OutputClaim, Range},
};
use zkie_graph::numeric::contract::ProofDagId;
const WIDTH: u8 = 28;
const B: i64 = 1 << (WIDTH - 1);
const SCORE_LIMIT: i64 = zkie_graph::node::op_node::causal_softmax::SCORE_BOUND;
const HEADS: usize = 12;
const FEATURES: usize = 64;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
pub struct Witness {
    qkv: qkv::Witness,
    qkv_output: qkv::Output,
    q: Vec<i64>,
    k: Vec<i64>,
}
#[cfg(feature = "research-test-hooks")]
impl Witness {
    pub(super) fn research_upstream(&self) -> (Vec<i64>, Vec<i64>) {
        (self.qkv.research_ln1(), self.qkv_output.0.clone())
    }
}
pub struct Commitments {
    qkv: qkv::Commitments,
    dag: ProofDagId,
}
impl Commitments {
    pub(crate) fn encode_public(&self) -> Result<Vec<u8>, &'static str> {
        self.qkv.encode_public()
    }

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
    virtual_score: Option<matproof::VirtualTensorProof>,
    ranges: Option<matproof::TensorRangeProof>,
    output_bounds: Option<zkie_graph::node::data_node::bounded_claim::Proof>,
    views: Vec<zkie_graph::node::data_node::tensor_view::Proof>,
    merges: Vec<zkie_engine::execution::claims::Reduction>,
}
impl Proof {
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = b"zkie-attention-score-tensor-v6-configured-range".to_vec();
        out.extend(bincode::serialize(self).map_err(|_| "score proof encode")?);
        Ok(out)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let data = bytes
            .strip_prefix(b"zkie-attention-score-tensor-v6-configured-range")
            .ok_or("score proof version")?;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(8 * 1024 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(data)
            .map_err(|_| "score proof decode")
    }
}

/// Local operator state. No upstream component is owned here.
pub struct State {
    mat: BatchedMatMul,
    operand_bits: u8,
    backend: Backend,
    output_backend: Backend,
    tokens: usize,
    approved: Option<ProofDagId>,
    timings: std::sync::Mutex<Vec<(&'static str, u128)>>,
}
/// Construction bundle, consumed into the Block's flat component ownership.
/// Standalone component tests may retain this bundle.
pub struct AttentionScoreComponent {
    pub(crate) qkv: qkv::ProjectionComponent,
    pub(crate) state: State,
}
impl std::ops::Deref for AttentionScoreComponent {
    type Target = State;
    fn deref(&self) -> &State {
        &self.state
    }
}
impl std::ops::DerefMut for AttentionScoreComponent {
    fn deref_mut(&mut self) -> &mut State {
        &mut self.state
    }
}
/// Borrowed composition context. Dependencies have the Block's lifetime.
pub struct View<'a> {
    pub(super) qkv: qkv::View<'a>,
    state: &'a State,
}
impl<'a> std::ops::Deref for View<'a> {
    type Target = State;
    fn deref(&self) -> &State {
        self.state
    }
}
impl<'a> View<'a> {
    pub(crate) fn from_parts(state: &'a State, qkv: qkv::View<'a>) -> Self {
        Self { state, qkv }
    }
}
impl AttentionScoreComponent {
    pub(crate) fn approve(&mut self, qkv: ProofDagId, dag: ProofDagId) {
        self.qkv.approve(qkv);
        self.approved = Some(dag);
    }
    pub(crate) fn view(&self) -> View<'_> {
        View::from_parts(&self.state, self.qkv.view())
    }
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
impl AttentionScoreComponent {
    pub fn set_execution_resources(
        &mut self,
        resources: &zkie_engine::execution::resources::ExecutionResources,
    ) {
        self.qkv.set_execution_resources(resources);
        self.backend.set_execution_pool(resources.pool());
        self.output_backend.set_execution_pool(resources.pool());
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
        if !tokens.is_power_of_two() || !(2..=1024).contains(&tokens) {
            return Err("score tokens");
        }
        let qkv = qkv::ProjectionComponent::new_with_output_fraction(
            g, b, w, bias, tokens, security, pow, 24,
        )?;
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
        let backend = zkie_engine::execution::resources::serial_backend(
            Backend::new(Parameters {
                version: 1,
                num_variables: (HEADS.next_power_of_two() * tokens * FEATURES).trailing_zeros()
                    as usize,
                security_bits: security,
                pow_bits: pow,
            })
            .map_err(|_| "score backend")?,
        )?;
        let output_lanes = HEADS
            .next_power_of_two()
            .checked_mul(tokens)
            .and_then(|v| v.checked_mul(tokens))
            .ok_or("score output shape")?;
        let output_backend = backend
            .with_num_variables(output_lanes.trailing_zeros() as usize)
            .map_err(|_| "score output backend")?;
        Ok(Self {
            qkv,
            state: State {
                mat,
                operand_bits: WIDTH,
                backend,
                output_backend,
                tokens,
                approved: None,
                timings: std::sync::Mutex::new(Vec::new()),
            },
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
        let mut m = Self::new(g, b, w, bias, tokens, security, pow)?;
        m.approve(qkv_dag, dag);
        Ok(m)
    }
    pub(crate) fn enable_virtual_ln_inputs(&mut self) -> Result<(), &'static str> {
        self.qkv.enable_virtual_ln_inputs()
    }
    pub(crate) fn set_operand_bits(&mut self, bits: u8) -> Result<(), &'static str> {
        if !(2..=29).contains(&bits) {
            return Err("score operand capacity");
        }
        let mut cfg = self.mat.config();
        let bound = 1i64 << (bits - 1);
        cfg.left_range = Range {
            min: -bound,
            max: bound - 1,
        };
        cfg.right_range = cfg.left_range;
        let mat = BatchedMatMul::new(cfg)?;
        if mat.accumulator_abs() + i128::from(SCORE_LIMIT)
            > zkie_graph::numeric::contract::CENTERED_MAX
        {
            return Err("score equality capacity");
        }
        self.mat = mat;
        self.operand_bits = bits;
        Ok(())
    }
    pub(crate) fn set_ln1_precision(
        &mut self,
        cfg: crate::config::Config,
    ) -> Result<(), &'static str> {
        self.qkv.set_ln_precision(cfg)
    }

    #[cfg(feature = "component-test-support")]
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        self.view().timings()
    }
}
impl<'a> View<'a> {
    pub(crate) fn decode_public(&self, bytes: &[u8]) -> Result<Commitments, &'static str> {
        let qkv = self.qkv.decode_public(bytes)?;
        let dag = self.dag(&qkv)?;
        Ok(Commitments { qkv, dag })
    }
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        let mut result = self.timings.lock().expect("timings").clone();
        result.extend(self.qkv.timings());
        result
    }
    fn record(&self, name: &'static str, start: std::time::Instant) {
        self.timings
            .lock()
            .expect("timings")
            .push((name, start.elapsed().as_nanos()));
    }
    fn dag(&self, c: &qkv::Commitments) -> Result<ProofDagId, &'static str> {
        crate::graph::attention_score::score_dag(self.qkv.compiled_spec_for(c)?, self.mat.config())
    }
    fn check(&self, c: &Commitments) -> Result<(), &'static str> {
        if self.dag(&c.qkv)? != c.dag {
            return Err("score dag");
        }
        Ok(())
    }
}
impl AttentionScoreComponent {
    #[cfg(feature = "component-test-support")]
    pub fn commit_static(&self) -> Result<Commitments, &'static str> {
        self.view().commit_static()
    }

    #[cfg(feature = "component-test-support")]
    pub fn request_fields(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<RequestKey, &'static str> {
        self.view().request_fields(input, c)
    }

    #[cfg(feature = "component-test-support")]
    pub fn compute_component(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<(Output, Witness), &'static str> {
        self.view().compute_component(input, c)
    }

    #[doc(hidden)]
    #[cfg(feature = "component-test-support")]
    pub fn prove_witness_for_test(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, &'static str> {
        self.view().prove_witness_for_test(input, c, execution)
    }

    #[doc(hidden)]
    #[cfg(feature = "component-test-support")]
    pub fn verify_for_test(
        &self,
        statement: &Statement,
        c: &Commitments,
        proof: &Proof,
    ) -> Result<(), &'static str> {
        self.view().verify_for_test(statement, c, proof)
    }
}
impl<'a> View<'a> {
    pub fn commit_static(&self) -> Result<Commitments, &'static str> {
        let t = std::time::Instant::now();
        let qkv = self.qkv.commit_static()?;
        self.record("qkv_commit", t);
        let dag = self.dag(&qkv)?;
        Ok(Commitments { qkv, dag })
    }
    pub fn request_fields(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<RequestKey, &'static str> {
        self.check(c)?;
        let mut key = self.qkv.request_fields(input, &c.qkv)?;
        key.dag = c.dag;
        Ok(key)
    }
    pub fn compute_component(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<(Output, Witness), &'static str> {
        self.check(c)?;
        let t = std::time::Instant::now();
        let (qkv_output, qkv_witness) = self.qkv.compute_component(input, &c.qkv)?;
        self.record("qkv_inference", t);
        let t = std::time::Instant::now();
        let (q, k) = slices(&qkv_output, self.tokens)?;
        let output = Output(self.mat.compute(&q, &k)?);
        if output
            .0
            .iter()
            .any(|&v| i128::from(v).abs() > i128::from(SCORE_LIMIT))
        {
            return Err("score output contract");
        }
        self.record("score_inference", t);
        Ok((
            output,
            Witness {
                qkv: qkv_witness,
                qkv_output,
                q,
                k,
            },
        ))
    }
    #[doc(hidden)]
    pub fn prove_witness_for_test(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, &'static str> {
        self.check(c)?;
        let (output, w) = execution.values();
        let bind = binding(c.dag, input, &[], output)?;
        let t = std::time::Instant::now();
        let (score, q, k, _) = self.mat.prove_tensor_reusing_output(
            &self.output_backend,
            &w.q,
            &w.k,
            &output.0,
            &bind,
        )?;
        self.record("score_tensor_prove", t);
        let t = std::time::Instant::now();
        let (ranges, rq, rk) =
            self.mat
                .prove_tensor_ranges(&self.backend, &w.q, &w.k, &bind, self.operand_bits)?;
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
            &bind,
            &[q, k, rq, rk],
            &[],
            &tables,
        )?;
        self.record("view_claim_merge_prove", t);
        let t = std::time::Instant::now();
        let qkv = self
            .qkv
            .prove_direct(input, &c.qkv, &w.qkv, &bind, &claims)?;
        self.record("qkv_direct_prove", t);
        Ok(Proof {
            qkv,
            score: Some(score),
            virtual_score: None,
            ranges: Some(ranges),
            output_bounds: None,
            views,
            merges,
        })
    }
    #[doc(hidden)]
    pub fn verify_for_test(
        &self,
        statement: &Statement,
        c: &Commitments,
        proof: &Proof,
    ) -> Result<(), &'static str> {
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
            &self.output_backend,
            &statement.output.0,
            &bind,
            proof.score.as_ref().ok_or("missing tensor score")?,
        )?;
        self.record("score_tensor_verify", t);
        let t = std::time::Instant::now();
        let (rq, rk) = self.mat.verify_tensor_ranges(
            &self.backend,
            &bind,
            self.operand_bits,
            proof.ranges.as_ref().ok_or("missing tensor ranges")?,
        )?;
        self.record("operand_tensor_ranges_verify", t);
        let t = std::time::Instant::now();
        let claims = verify_views(
            &self.backend,
            self.tokens,
            &bind,
            &[q, k, rq, rk],
            &[],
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

impl Witness {
    pub(crate) fn value_native(&self, tokens: usize) -> Result<Vec<i64>, &'static str> {
        if self.qkv_output.0.len() != tokens * 2304 {
            return Err("qkv output shape");
        }
        let mut v = vec![0; HEADS * tokens * FEATURES];
        for t in 0..tokens {
            for h in 0..HEADS {
                for f in 0..FEATURES {
                    v[(h * tokens + t) * FEATURES + f] =
                        self.qkv_output.0[t * 2304 + 1536 + h * FEATURES + f];
                }
            }
        }
        Ok(v)
    }
}
impl AttentionScoreComponent {
    pub(crate) fn value_backend(&self) -> &Backend {
        self.view().value_backend()
    }

    /// Produce the score relation for a downstream commitment, then route
    /// its Q/K and optional V obligations to the fused-QKV and LN proofs.
    pub(crate) fn prove_for_consumer_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        output: &Output,
        w: &Witness,
        binding: &[u8],
        v_claims: &[matproof::TensorClaim],
    ) -> Result<(Proof, zkie_core::pcs::whir::ProverData), &'static str> {
        self.view()
            .prove_for_consumer_with_v(input, c, output, w, binding, v_claims)
    }

    pub(crate) fn prove_virtual_for_consumer_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        w: &Witness,
        binding: &[u8],
        v_claims: &[matproof::TensorClaim],
        score_claim: &matproof::TensorClaim,
        scores: &[i64],
    ) -> Result<Proof, &'static str> {
        self.view().prove_virtual_for_consumer_with_v(
            input,
            c,
            w,
            binding,
            v_claims,
            score_claim,
            scores,
        )
    }

    pub(crate) fn verify_for_consumer_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        binding: &[u8],
        score_root: &Commitment,
        proof: &Proof,
        v_claims: &[matproof::TensorClaim],
    ) -> Result<(), &'static str> {
        self.view()
            .verify_for_consumer_with_v(input, c, binding, score_root, proof, v_claims)
    }
}
impl<'a> View<'a> {
    pub(crate) fn value_backend(&self) -> &'a Backend {
        &self.state.backend
    }
    pub(crate) fn tensor_backend(&self) -> &'a Backend {
        &self.state.output_backend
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
        crate::graph::attention_score::score_graph(
            self.qkv.compiled_spec_for(&c.qkv)?,
            self.mat.config(),
        )
    }
    /// Produce the score relation for a downstream commitment, then route
    /// its Q/K and optional V obligations to the fused-QKV and LN proofs.
    pub(crate) fn prove_for_consumer_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        output: &Output,
        w: &Witness,
        binding: &[u8],
        v_claims: &[matproof::TensorClaim],
    ) -> Result<(Proof, zkie_core::pcs::whir::ProverData), &'static str> {
        self.check(c)?;
        if binding.is_empty() {
            return Err("score consumer binding");
        }
        let t = std::time::Instant::now();
        let (score, q, k, output_data) = self.mat.prove_tensor_reusing_output(
            &self.output_backend,
            &w.q,
            &w.k,
            &output.0,
            binding,
        )?;
        self.record("score_tensor_prove", t);
        let t = std::time::Instant::now();
        let (ranges, rq, rk) =
            self.mat
                .prove_tensor_ranges(&self.backend, &w.q, &w.k, binding, self.operand_bits)?;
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
            v_claims,
            &tables,
        )?;
        self.record("view_claim_merge_prove", t);
        let t = std::time::Instant::now();
        let qkv = self
            .qkv
            .prove_direct(input, &c.qkv, &w.qkv, binding, &claims)?;
        self.record("qkv_direct_prove", t);
        Ok((
            Proof {
                qkv,
                score: Some(score),
                virtual_score: None,
                ranges: Some(ranges),
                output_bounds: None,
                views,
                merges,
            },
            output_data,
        ))
    }
    pub(crate) fn prove_virtual_for_consumer_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        w: &Witness,
        binding: &[u8],
        v_claims: &[matproof::TensorClaim],
        score_claim: &matproof::TensorClaim,
        scores: &[i64],
    ) -> Result<Proof, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("attention-score");
        self.check(c)?;
        if binding.is_empty() {
            return Err("score consumer binding");
        }
        let t = std::time::Instant::now();
        let (output_bounds, bound_claim) = if self.mat.accumulator_abs() > i128::from(SCORE_LIMIT) {
            let _scope = zkie_core::metrics::Scope::new("score-output-contract");
            let mut values = scores.to_vec();
            if values.len() != HEADS * self.tokens * self.tokens {
                return Err("score bound shape");
            }
            values.resize(1usize << self.output_backend.num_variables(), 0);
            let (p, c) = zkie_graph::node::data_node::bounded_claim::prove(
                &self.output_backend,
                &values,
                -SCORE_LIMIT,
                SCORE_LIMIT,
                binding,
                &zkie_core::protocols::multipoint::Evaluation {
                    point: score_claim.point.clone(),
                    value: score_claim.value,
                },
            )?;
            (
                Some(p),
                matproof::TensorClaim {
                    point: c.point,
                    value: c.value,
                },
            )
        } else {
            (None, score_claim.clone())
        };
        let (score, q, k) = self.mat.prove_tensor_virtual(
            &self.output_backend,
            &w.q,
            &w.k,
            &bound_claim,
            binding,
        )?;
        self.record("score_tensor_prove", t);
        let t = std::time::Instant::now();
        let (ranges, rq, rk) =
            self.mat
                .prove_tensor_ranges(&self.backend, &w.q, &w.k, binding, self.operand_bits)?;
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
            v_claims,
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
            score: None,
            virtual_score: Some(score),
            ranges: Some(ranges),
            output_bounds,
            views,
            merges,
        })
    }
    pub(crate) fn verify_for_consumer_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        binding: &[u8],
        score_root: &Commitment,
        proof: &Proof,
        v_claims: &[matproof::TensorClaim],
    ) -> Result<(), &'static str> {
        self.check(c)?;
        if self.approved != Some(c.dag) || binding.is_empty() {
            return Err("unapproved score consumer");
        }
        let t = std::time::Instant::now();
        if proof.virtual_score.is_some() {
            return Err("unexpected virtual score proof");
        }
        let (q, k) = self.mat.verify_tensor_committed(
            &self.output_backend,
            score_root,
            binding,
            proof.score.as_ref().ok_or("missing tensor score")?,
        )?;
        self.record("score_tensor_verify", t);
        let t = std::time::Instant::now();
        let (rq, rk) = self.mat.verify_tensor_ranges(
            &self.backend,
            binding,
            self.operand_bits,
            proof.ranges.as_ref().ok_or("missing tensor ranges")?,
        )?;
        self.record("operand_tensor_ranges_verify", t);
        let t = std::time::Instant::now();
        let claims = verify_views(
            &self.backend,
            self.tokens,
            binding,
            &[q, k, rq, rk],
            v_claims,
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
    pub(crate) fn verify_virtual_for_consumer_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        binding: &[u8],
        score_claim: &matproof::TensorClaim,
        proof: &Proof,
        v_claims: &[matproof::TensorClaim],
    ) -> Result<(), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("attention-score");
        self.check(c)?;
        if self.approved != Some(c.dag) || binding.is_empty() {
            return Err("unapproved score consumer");
        }
        let t = std::time::Instant::now();
        if proof.score.is_some() {
            return Err("unexpected committed score proof");
        }
        let bound_claim = if self.mat.accumulator_abs() > i128::from(SCORE_LIMIT) {
            let c = zkie_graph::node::data_node::bounded_claim::verify(
                &self.output_backend,
                -SCORE_LIMIT,
                SCORE_LIMIT,
                binding,
                &zkie_core::protocols::multipoint::Evaluation {
                    point: score_claim.point.clone(),
                    value: score_claim.value,
                },
                proof.output_bounds.as_ref().ok_or("missing score bound")?,
            )?;
            matproof::TensorClaim {
                point: c.point,
                value: c.value,
            }
        } else {
            if proof.output_bounds.is_some() {
                return Err("unexpected score bound");
            }
            score_claim.clone()
        };
        let (q, k) = self.mat.verify_tensor_virtual(
            &self.output_backend,
            &bound_claim,
            binding,
            proof
                .virtual_score
                .as_ref()
                .ok_or("missing virtual tensor score")?,
        )?;
        self.record("score_tensor_verify", t);
        let t = std::time::Instant::now();
        let (rq, rk) = self.mat.verify_tensor_ranges(
            &self.backend,
            binding,
            self.operand_bits,
            proof.ranges.as_ref().ok_or("missing tensor ranges")?,
        )?;
        self.record("operand_tensor_ranges_verify", t);
        let t = std::time::Instant::now();
        let claims = verify_views(
            &self.backend,
            self.tokens,
            binding,
            &[q, k, rq, rk],
            v_claims,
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

#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_score_claim(&mut self) {
        if let Some(p) = self.virtual_score.as_mut() {
            p.research_wrong_left();
        }
    }
    pub fn research_wrong_range_claim(&mut self) {
        if let Some(p) = self.ranges.as_mut() {
            p.research_wrong_range();
        }
    }
    pub fn omit_score(&mut self) {
        self.score = None;
        self.virtual_score = None;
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
    pub fn swap_value_views(&mut self) {
        if self.views.len() >= 6 {
            self.views.swap(4, 5);
        }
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
    extra: &[matproof::TensorClaim],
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
    if input.len() != 4 || !(extra.is_empty() || extra.len() == 2) || tables.len() != 3 {
        return Err("view claim count");
    }
    let source = crate::graph::qkv_topology()?.output;
    let mut pending = Vec::new();
    let mut proofs = Vec::new();
    for (i, c) in input.iter().chain(extra).enumerate() {
        let side = if i < 4 { i % 2 } else { 2 };
        let (p, cs) = tv::prove(view_layout(tokens, side), &as_claim(c), tables)?;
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
    let sources: Vec<_> = (0..if extra.is_empty() { 2 } else { 3 })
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
    extra: &[matproof::TensorClaim],
    proofs: &[zkie_graph::node::data_node::tensor_view::Proof],
    merges: &[zkie_engine::execution::claims::Reduction],
) -> Result<Vec<OutputClaim>, &'static str> {
    use zkie_engine::execution::claims as ec;
    use zkie_graph::node::data_node::tensor_view as tv;
    if input.len() != 4
        || !(extra.is_empty() || extra.len() == 2)
        || proofs.len() != 4 + extra.len()
        || merges.len() != if extra.is_empty() { 2 } else { 3 }
    {
        return Err("view proof count");
    }
    let source = crate::graph::qkv_topology()?.output;
    let mut pending = Vec::new();
    for (i, (c, p)) in input.iter().chain(extra).zip(proofs).enumerate() {
        let side = if i < 4 { i % 2 } else { 2 };
        let cs = tv::verify(view_layout(tokens, side), &as_claim(c), p)?;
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
    let sources: Vec<_> = (0..if extra.is_empty() { 2 } else { 3 })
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

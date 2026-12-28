//! Real GPT-2 LN1 → fused QKV → score → causal Softmax Model.
use super::{
    attention_score,
    block::{Input, Output, Statement},
};
use crate::graph;
use sha2::{Digest, Sha256};
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, ProverData, Scalar};
use zkie_engine::{execution::context::RequestKey, ProvingInput};
use zkie_graph::node::op_node::causal_softmax::{self as op, CausalSoftmax, Config, Tables};
use zkie_graph::numeric::contract::ProofDagId;
const HEADS: usize = 12;
pub struct Witness {
    pub(super) score_output: attention_score::Output,
    pub(super) score: attention_score::Witness,
    pub(super) softmax: op::Witness,
}
/// Authenticated EXP table reusable by compatible compiled graphs.
#[derive(Clone)]
pub(crate) struct PreparedExpTable {
    root: Commitment,
    data: ProverData,
    table_digest: [u8; 32],
    variables: usize,
    security: usize,
    pow: usize,
}
pub struct Commitments {
    pub(super) score: attention_score::Commitments,
    output_table: Commitment,
    output_table_data: Option<ProverData>,
    pub(super) dag: ProofDagId,
    pub(super) publication: Option<[u8; 32]>,
}
impl Commitments {
    pub(crate) fn encode_public(&self) -> Result<Vec<u8>, &'static str> {
        bincode::serialize(&(
            self.score.encode_public()?,
            &self.output_table,
            self.publication,
        ))
        .map_err(|_| "softmax public encoding")
    }
    pub(crate) fn commitment_material(&self) -> Result<Vec<u8>, &'static str> {
        bincode::serialize(&(self.score.encode_public()?, &self.output_table))
            .map_err(|_| "softmax commitment material")
    }

    pub(crate) fn set_publication(&mut self, id: [u8; 32]) {
        self.publication = Some(id);
    }
    pub(crate) fn publication(&self) -> Option<[u8; 32]> {
        self.publication
    }
    /// Fixed-encoding EXP table commitment used by this graph.
    pub fn output_table_commitment(&self) -> &Commitment {
        &self.output_table
    }
    pub fn dag_id(&self) -> ProofDagId {
        self.dag
    }
    pub fn score_dag_id(&self) -> ProofDagId {
        self.score.dag_id()
    }
    pub fn qkv_dag_id(&self) -> ProofDagId {
        self.score.qkv_dag_id()
    }
    pub fn public(&self) -> Self {
        Self {
            score: self.score.public(),
            output_table: self.output_table.clone(),
            output_table_data: None,
            dag: self.dag,
            publication: self.publication,
        }
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    score: Option<attention_score::Proof>,
    softmax: Option<op::proof::Proof>,
    virtual_softmax: Option<op::proof::VirtualProof>,
}
impl Proof {
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = b"zkie-gpt2-causal-softmax-v6-public-constant".to_vec();
        out.extend(bincode::serialize(self).map_err(|_| "softmax proof encode")?);
        Ok(out)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let data = bytes
            .strip_prefix(b"zkie-gpt2-causal-softmax-v6-public-constant")
            .ok_or("softmax proof version")?;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(8 * 1024 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(data)
            .map_err(|_| "softmax proof decode")
    }
}

/// Local operator state. No upstream component is owned here.
pub struct State {
    pub(super) node: CausalSoftmax,
    rows: Backend,
    output_wide: Backend,
    pub(super) output_table: Vec<i64>,
    resources: zkie_engine::execution::resources::ExecutionResources,
    security: usize,
    pow: usize,
    approved: Option<ProofDagId>,
    timings: std::sync::Mutex<Vec<(&'static str, u128)>>,
}
/// Construction bundle, consumed into the Block's flat component ownership.
/// Standalone component tests may retain this bundle.
pub struct CausalSoftmaxComponent {
    pub(crate) score: attention_score::AttentionScoreComponent,
    pub(crate) state: State,
}
impl std::ops::Deref for CausalSoftmaxComponent {
    type Target = State;
    fn deref(&self) -> &State {
        &self.state
    }
}
impl std::ops::DerefMut for CausalSoftmaxComponent {
    fn deref_mut(&mut self) -> &mut State {
        &mut self.state
    }
}
/// Borrowed composition context. Dependencies have the Block's lifetime.
pub struct View<'a> {
    pub(super) score: attention_score::View<'a>,
    state: &'a State,
}
impl<'a> std::ops::Deref for View<'a> {
    type Target = State;
    fn deref(&self) -> &State {
        self.state
    }
}
impl<'a> View<'a> {
    pub(crate) fn collect_witnesses(
        &self,
        w: &Witness,
        valid: usize,
        binding: &[u8],
    ) -> Result<(), &'static str> {
        self.score.collect_witnesses(&w.score, binding)?;
        op::proof::collect_witnesses(
            &self.node,
            &self.rows,
            self.score.tensor_backend(),
            &self.output_wide,
            &w.score_output.0,
            &w.softmax,
            &self.output_table,
            binding,
            valid,
        )
    }

    pub(crate) fn from_parts(state: &'a State, score: attention_score::View<'a>) -> Self {
        Self { state, score }
    }
}
impl CausalSoftmaxComponent {
    pub(crate) fn view(&self) -> View<'_> {
        View::from_parts(&self.state, self.score.view())
    }
}

fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
fn backend(n: usize, security: usize, pow: usize) -> Result<Backend, &'static str> {
    Backend::new(Parameters {
        version: 1,
        num_variables: n,
        security_bits: security,
        pow_bits: pow,
    })
    .map_err(|_| "softmax backend")
}
fn padded_table(b: &Backend, t: &[i64]) -> Result<Vec<Scalar>, &'static str> {
    let len = 1usize
        .checked_shl(b.num_variables() as u32)
        .ok_or("softmax table backend")?;
    if t.len() > len {
        return Err("softmax table backend");
    }
    let mut out: Vec<_> = t.iter().copied().map(signed).collect();
    out.resize(len, Scalar::new(0));
    Ok(out)
}
fn mask(cfg: Config, valid_length: usize) -> Result<Vec<Scalar>, &'static str> {
    if valid_length == 0 || valid_length > cfg.tokens {
        return Err("softmax valid length");
    }
    let hp = cfg
        .heads
        .checked_next_power_of_two()
        .ok_or("softmax shape")?;
    let len = hp
        .checked_mul(cfg.tokens)
        .and_then(|v| v.checked_mul(cfg.tokens))
        .ok_or("softmax shape")?;
    Ok((0..len)
        .map(|i| {
            let row = i / cfg.tokens;
            let h = row / cfg.tokens;
            let q = row % cfg.tokens;
            let k = i % cfg.tokens;
            Scalar::new(u64::from(
                h < cfg.heads && q < valid_length && k < valid_length && k <= q,
            ))
        })
        .collect())
}
fn binding(c: &Commitments, input: &Input, output: &Output) -> Result<Vec<u8>, &'static str> {
    let mut h = Sha256::new();
    h.update(b"gpt2-causal-softmax-prefix-request-v2");
    h.update(c.dag.0);
    if let Some(publication) = c.publication {
        h.update(b"publication-v1");
        h.update(publication);
    }

    h.update((input.0.len() as u64).to_le_bytes());
    for row in &input.0 {
        h.update((row.len() as u64).to_le_bytes());
        for v in row {
            h.update(v.to_le_bytes());
        }
    }
    h.update((output.0.len() as u64).to_le_bytes());
    for v in &output.0 {
        h.update(v.to_le_bytes());
    }
    h.update(bincode::serialize(&c.output_table).map_err(|_| "softmax roots encode")?);
    Ok(h.finalize().to_vec())
}
pub(super) fn pad_input(input: &Input, capacity: usize) -> Result<Input, &'static str> {
    if input.0.is_empty() || input.0.len() > capacity || input.0.iter().any(|row| row.len() != 768)
    {
        return Err("softmax input length or shape");
    }
    let mut rows = input.0.clone();
    rows.resize_with(capacity, || vec![0; 768]);
    Ok(Input(rows))
}
impl CausalSoftmaxComponent {
    pub fn set_execution_resources(
        &mut self,
        resources: &zkie_engine::execution::resources::ExecutionResources,
    ) {
        self.resources = resources.clone();
        self.score.set_execution_resources(resources);
        self.rows.set_execution_pool(resources.pool());
        self.output_wide.set_execution_pool(resources.pool());
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        g: Vec<i64>,
        b: Vec<i64>,
        w: Vec<i64>,
        bias: Vec<i64>,
        tokens: usize,
        security: usize,
        pow: usize,
        cfg: Config,
        output_table: Vec<i64>,
        resources: &zkie_engine::execution::resources::ExecutionResources,
    ) -> Result<Self, &'static str> {
        if cfg.heads != HEADS || cfg.tokens != tokens {
            return Err("real softmax shape");
        }
        let node = CausalSoftmax::new(cfg)?;
        node.validate_tables(Tables {
            output: &output_table,
        })?;
        let score =
            attention_score::AttentionScoreComponent::new(g, b, w, bias, tokens, security, pow)?;
        let rn = (HEADS.next_power_of_two() * tokens).trailing_zeros() as usize;
        // The table has its own PCS domain, independent of the query tensor.
        let ow = output_table.len().next_power_of_two().trailing_zeros() as usize;
        let mut model = Self {
            score,
            state: State {
                node,
                rows: backend(rn, security, pow)?,
                output_wide: backend(ow, security, pow)?,
                output_table,
                resources: resources.clone(),
                security,
                pow,
                approved: None,
                timings: std::sync::Mutex::new(Vec::new()),
            },
        };
        model.set_execution_resources(resources);
        Ok(model)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn verifier(
        g: Vec<i64>,
        b: Vec<i64>,
        w: Vec<i64>,
        bias: Vec<i64>,
        tokens: usize,
        security: usize,
        pow: usize,
        cfg: Config,
        output_table: Vec<i64>,
        qkv_dag: ProofDagId,
        score_dag: ProofDagId,
        dag: ProofDagId,
        resources: &zkie_engine::execution::resources::ExecutionResources,
    ) -> Result<Self, &'static str> {
        let mut m = Self::new(
            g,
            b,
            w,
            bias,
            tokens,
            security,
            pow,
            cfg,
            output_table,
            resources,
        )?;
        m.score.approve(qkv_dag, score_dag);
        m.approved = Some(dag);
        m.set_execution_resources(resources);
        Ok(m)
    }
    #[cfg(feature = "component-test-support")]
    pub fn execution_resources(&self) -> zkie_engine::execution::resources::ExecutionResources {
        self.view().execution_resources()
    }

    #[cfg(feature = "component-test-support")]
    pub fn actual_domains(&self) -> (usize, usize, usize) {
        self.view().actual_domains()
    }

    #[cfg(feature = "component-test-support")]
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        self.view().timings()
    }

    pub(crate) fn output_projection_dag(
        &self,
        c: &Commitments,
        cfg: zkie_graph::node::op_node::attention_value::Config,
        linear: &zkie_graph::node::op_node::linear::Linear,
        precision: crate::config::precision::OutputProjectionPrecision,
        weights: &[zkie_core::pcs::whir::Commitment],
        bias: &[zkie_core::pcs::whir::Commitment],
        ln2_config: crate::config::Config,
        shared_rounding: zkie_core::protocols::division::constant_floor::Rounding,
        ln2: &super::layer_norm::Commitments,
        mlp: graph::linear::Instance<'_>,
    ) -> Result<
        (
            ProofDagId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
        ),
        &'static str,
    > {
        self.view().output_projection_dag(
            c,
            cfg,
            linear,
            precision,
            weights,
            bias,
            ln2_config,
            shared_rounding,
            ln2,
            mlp,
        )
    }
}
impl<'a> View<'a> {
    pub fn execution_resources(&self) -> zkie_engine::execution::resources::ExecutionResources {
        self.resources.clone()
    }
    pub fn actual_domains(&self) -> (usize, usize, usize) {
        (
            1usize << self.score.tensor_backend().num_variables(),
            1usize << self.output_wide.num_variables(),
            1usize << self.output_wide.num_variables(),
        )
    }
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        let mut result = self.timings.lock().expect("timings").clone();
        result.extend(self.score.timings());
        result
    }
    pub(super) fn record(&self, name: &'static str, t: std::time::Instant) {
        self.timings
            .lock()
            .expect("timings")
            .push((name, t.elapsed().as_nanos()));
    }
    fn record_pcs_delta(&self, names: [&'static str; 6], before: [(u64, u64); 3]) {
        let delta = zkie_engine::metrics::timing::pcs_delta(
            before,
            zkie_engine::metrics::timing::pcs_counters(),
        );
        let mut result = self.timings.lock().expect("timings");
        for (i, (count, nanos)) in delta.into_iter().enumerate() {
            result.push((names[i * 2], u128::from(count)));
            result.push((names[i * 2 + 1], u128::from(nanos)));
        }
    }
    pub(crate) fn decode_public(&self, bytes: &[u8]) -> Result<Commitments, &'static str> {
        use bincode::Options;
        let (score, output_table, publication): (Vec<u8>, Commitment, Option<[u8; 32]>) =
            bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(1 << 30)
                .reject_trailing_bytes()
                .deserialize(bytes)
                .map_err(|_| "softmax public decoding")?;
        let score = self.score.decode_public(&score)?;
        let mut c = Commitments {
            score,
            output_table,
            output_table_data: None,
            dag: ProofDagId([0; 32]),
            publication,
        };
        c.dag = self.dag(&c)?;
        Ok(c)
    }

    pub(crate) fn collect_static(&self) -> Result<(), &'static str> {
        self.output_wide
            .register_ready(
                b"softmax/exp-table",
                &[padded_table(&self.output_wide, &self.output_table)?],
            )
            .map_err(|_| "EXP static registration")
    }
    pub(crate) fn prepare_exp_table(&self) -> Result<PreparedExpTable, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("static-exp-table");
        let (root, data) = self
            .output_wide
            .commit_published_named(
                b"softmax/exp-table",
                &[padded_table(&self.output_wide, &self.output_table)?],
            )
            .map_err(|_| "output table commit")?
            .remove(0);
        Ok(PreparedExpTable {
            root,
            data,
            table_digest: self.node.config().output_table_sha256,
            variables: self.output_wide.num_variables(),
            security: self.security,
            pow: self.pow,
        })
    }
    pub(crate) fn commit_reusing_exp_table(
        &self,
        table: &PreparedExpTable,
    ) -> Result<Commitments, &'static str> {
        if table.table_digest != self.node.config().output_table_sha256
            || table.variables != self.output_wide.num_variables()
            || table.security != self.security
            || table.pow != self.pow
        {
            return Err("incompatible shared EXP table");
        }
        let t = std::time::Instant::now();
        let score = self.score.commit_static()?;
        let mut c = Commitments {
            score,
            output_table: table.root.clone(),
            output_table_data: Some(table.data.clone()),
            dag: ProofDagId([0; 32]),
            publication: None,
        };
        c.dag = self.dag(&c)?;
        self.record("commit", t);
        Ok(c)
    }
    fn dag(&self, c: &Commitments) -> Result<ProofDagId, &'static str> {
        let (g, s, n) = self.score.compiled_graph_for(&c.score)?;
        graph::causal_softmax::compile(
            g,
            s,
            n,
            self.node.config(),
            &c.output_table,
            self.security,
            self.pow,
        )
    }
    pub(crate) fn attention_value_dag(
        &self,
        c: &Commitments,
        cfg: zkie_graph::node::op_node::attention_value::Config,
    ) -> Result<ProofDagId, &'static str> {
        let (g, s, n) = self.score.compiled_graph_for(&c.score)?;
        graph::attention_value::compile(
            g,
            s,
            n,
            self.node.config(),
            &c.output_table,
            self.security,
            self.pow,
            cfg,
        )
    }
    pub(crate) fn output_projection_dag(
        &self,
        c: &Commitments,
        cfg: zkie_graph::node::op_node::attention_value::Config,
        linear: &zkie_graph::node::op_node::linear::Linear,
        precision: crate::config::precision::OutputProjectionPrecision,
        weights: &[zkie_core::pcs::whir::Commitment],
        bias: &[zkie_core::pcs::whir::Commitment],
        ln2_config: crate::config::Config,
        shared_rounding: zkie_core::protocols::division::constant_floor::Rounding,
        ln2: &super::layer_norm::Commitments,
        mlp: graph::linear::Instance<'_>,
    ) -> Result<
        (
            ProofDagId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
        ),
        &'static str,
    > {
        let (g, s, n) = self.score.compiled_graph_for(&c.score)?;
        graph::output_projection::compile(
            g,
            s,
            n,
            self.node.config(),
            &c.output_table,
            self.security,
            self.pow,
            cfg,
            linear,
            precision,
            weights,
            bias,
            graph::ln2::Instance {
                config: ln2_config,
                rounding: shared_rounding,
                dag: ln2.dag_id(),
                roots: &ln2.encode_public()?,
            },
            mlp,
        )
    }
    pub(crate) fn check(&self, c: &Commitments) -> Result<(), &'static str> {
        if self.dag(c)? != c.dag {
            return Err("softmax dag");
        }
        Ok(())
    }
}
impl CausalSoftmaxComponent {
    pub(crate) fn prove_relation_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        output: &Output,
        w: &Witness,
        v_claims: &[zkie_graph::node::op_node::batched_matmul::proof::TensorClaim],
        bind: &[u8],
    ) -> Result<(Proof, ProverData), &'static str> {
        self.view()
            .prove_relation_with_v(input, c, output, w, v_claims, bind)
    }
}
impl<'a> View<'a> {
    pub(crate) fn prove_relation(
        &self,
        input: &Input,
        c: &Commitments,
        output: &Output,
        w: &Witness,
    ) -> Result<Proof, &'static str> {
        let bind = binding(c, input, output)?;
        Ok(self
            .prove_relation_with_v(input, c, output, w, &[], &bind)?
            .0)
    }
    pub(crate) fn prove_relation_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        output: &Output,
        w: &Witness,
        v_claims: &[zkie_graph::node::op_node::batched_matmul::proof::TensorClaim],
        bind: &[u8],
    ) -> Result<(Proof, ProverData), &'static str> {
        self.check(c)?;
        let padded = pad_input(input, self.node.config().tokens)?;
        let t = std::time::Instant::now();
        let score_pcs = zkie_engine::metrics::timing::pcs_counters();
        let (score, data) = self.score.prove_for_consumer_with_v(
            &padded,
            &c.score,
            &w.score_output,
            &w.score,
            bind,
            v_claims,
        )?;
        self.record("score_prove", t);
        self.record_pcs_delta(
            [
                "score_prove_commit_count",
                "score_prove_commit_ns",
                "score_prove_open_count",
                "score_prove_open_ns",
                "score_prove_verify_open_count",
                "score_prove_verify_open_ns",
            ],
            score_pcs,
        );
        let tensor = self.score.tensor_backend();
        let root = score.output_root()?;
        let t = std::time::Instant::now();
        let soft_pcs = zkie_engine::metrics::timing::pcs_counters();
        let (actual, mask_root, softmax, node_witness) = op::proof::prove_with_length(
            &self.node,
            &self.rows,
            tensor,
            &self.output_wide,
            &w.score_output.0,
            &op::Output(output.0.clone()),
            &w.softmax,
            root,
            &data,
            &c.output_table,
            c.output_table_data.as_ref().ok_or("missing table data")?,
            Tables {
                output: &self.output_table,
            },
            &bind,
            input.0.len(),
        )?;
        self.record("softmax_prove", t);
        self.record_pcs_delta(
            [
                "soft_prove_commit_count",
                "soft_prove_commit_ns",
                "soft_prove_open_count",
                "soft_prove_open_ns",
                "soft_prove_verify_open_count",
                "soft_prove_verify_open_ns",
            ],
            soft_pcs,
        );
        self.timings
            .lock()
            .expect("timings")
            .extend(node_witness.timings);
        let (expected_mask, _) = tensor
            .commit(
                &mask(self.node.config(), input.0.len())?,
                &mut tensor.context(),
            )
            .map_err(|_| "softmax mask commit")?;
        if actual != output.0 || mask_root != expected_mask {
            return Err("softmax execution mismatch");
        }
        Ok((
            Proof {
                score: Some(score),
                softmax: Some(softmax),
                virtual_softmax: None,
            },
            node_witness.output,
        ))
    }
    pub(crate) fn prove_relation_virtual_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        output: &Output,
        w: &Witness,
        v_claims: &[zkie_graph::node::op_node::batched_matmul::proof::TensorClaim],
        bind: &[u8],
        probability_claim: &zkie_graph::node::op_node::batched_matmul::proof::TensorClaim,
    ) -> Result<Proof, &'static str> {
        self.check(c)?;
        let padded = pad_input(input, self.node.config().tokens)?;
        let tensor = self.score.tensor_backend();
        let t = std::time::Instant::now();
        let pcs = zkie_engine::metrics::timing::pcs_counters();
        let (actual, softmax, node_witness, score_claim) = op::proof::prove_virtual_with_length(
            &self.node,
            &self.rows,
            tensor,
            &self.output_wide,
            &w.score_output.0,
            &op::Output(output.0.clone()),
            &w.softmax,
            &c.output_table,
            c.output_table_data.as_ref().ok_or("missing table data")?,
            Tables {
                output: &self.output_table,
            },
            bind,
            input.0.len(),
            &zkie_graph::Claim {
                point: probability_claim.point.clone(),
                value: probability_claim.value,
            },
        )?;
        self.record("softmax_prove", t);
        self.record_pcs_delta(
            [
                "soft_prove_commit_count",
                "soft_prove_commit_ns",
                "soft_prove_open_count",
                "soft_prove_open_ns",
                "soft_prove_verify_open_count",
                "soft_prove_verify_open_ns",
            ],
            pcs,
        );
        self.timings
            .lock()
            .expect("timings")
            .extend(node_witness.timings);
        if actual != output.0 {
            return Err("softmax execution mismatch");
        }
        let score_claim = zkie_graph::node::op_node::batched_matmul::proof::TensorClaim {
            point: score_claim.point,
            value: score_claim.value,
        };
        let t = std::time::Instant::now();
        let pcs = zkie_engine::metrics::timing::pcs_counters();
        let score = self.score.prove_virtual_for_consumer_with_v(
            &padded,
            &c.score,
            &w.score,
            bind,
            v_claims,
            &score_claim,
            &w.score_output.0,
        )?;
        self.record("score_prove", t);
        self.record_pcs_delta(
            [
                "score_prove_commit_count",
                "score_prove_commit_ns",
                "score_prove_open_count",
                "score_prove_open_ns",
                "score_prove_verify_open_count",
                "score_prove_verify_open_ns",
            ],
            pcs,
        );
        Ok(Proof {
            score: Some(score),
            softmax: None,
            virtual_softmax: Some(softmax),
        })
    }
}
impl CausalSoftmaxComponent {
    #[doc(hidden)]
    #[cfg(feature = "component-test-support")]
    pub fn commit_for_test(&self) -> Result<Commitments, &'static str> {
        self.view().commit_for_test()
    }

    #[doc(hidden)]
    #[cfg(feature = "component-test-support")]
    pub fn request_key_for_test(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<RequestKey, &'static str> {
        self.view().request_key_for_test(input, c)
    }

    #[doc(hidden)]
    #[cfg(feature = "component-test-support")]
    pub fn compute_for_test(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<(Output, Witness), &'static str> {
        self.view().compute_for_test(input, c)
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

    #[cfg(feature = "component-test-support")]
    pub fn verify_relation(
        &self,
        statement: &Statement,
        c: &Commitments,
        proof: &Proof,
    ) -> Result<(), &'static str> {
        self.view().verify_relation(statement, c, proof)
    }

    pub(crate) fn verify_relation_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        proof: &Proof,
        v_claims: &[zkie_graph::node::op_node::batched_matmul::proof::TensorClaim],
        bind: &[u8],
    ) -> Result<Commitment, &'static str> {
        self.view()
            .verify_relation_with_v(input, c, proof, v_claims, bind)
    }
}
impl<'a> View<'a> {
    #[doc(hidden)]
    pub fn commit_for_test(&self) -> Result<Commitments, &'static str> {
        let t = std::time::Instant::now();
        let table = self.prepare_exp_table()?;
        let result = self.commit_reusing_exp_table(&table);
        self.record("commit_with_table", t);
        result
    }
    #[doc(hidden)]
    pub fn request_key_for_test(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<RequestKey, &'static str> {
        self.check(c)?;
        let padded = pad_input(input, self.node.config().tokens)?;
        let mut key = self.score.request_fields(&padded, &c.score)?;
        key.dag = c.dag;
        if let Some(publication) = c.publication {
            key.parameters.extend_from_slice(b"publication-v1");
            key.parameters.extend_from_slice(&publication);
        }

        key.parameters
            .extend_from_slice(&(input.0.len() as u64).to_le_bytes());
        Ok(key)
    }
    #[doc(hidden)]
    pub fn compute_for_test(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<(Output, Witness), &'static str> {
        self.check(c)?;
        let t = std::time::Instant::now();
        let padded = pad_input(input, self.node.config().tokens)?;
        let (score_output, score) = self.score.compute_component(&padded, &c.score)?;
        let (out, softmax) = self.node.compute_with_length(
            &score_output.0,
            Tables {
                output: &self.output_table,
            },
            input.0.len(),
        )?;
        self.record("inference", t);
        Ok((
            Output(out.0),
            Witness {
                score_output,
                score,
                softmax,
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
        let (output, witness) = execution.values();
        self.prove_relation(input, c, output, witness)
    }
    pub fn verify_relation(
        &self,
        statement: &Statement,
        c: &Commitments,
        proof: &Proof,
    ) -> Result<(), &'static str> {
        let cfg = self.node.config();
        if statement.output.0.len() != cfg.heads * cfg.tokens * cfg.tokens {
            return Err("softmax output shape");
        }
        let bind = binding(c, &statement.input, &statement.output)?;
        let root = self.verify_relation_with_v(&statement.input, c, proof, &[], &bind)?;
        let tensor = self.score.tensor_backend();
        let mut out: Vec<_> = statement.output.0.iter().copied().map(signed).collect();
        out.resize(1 << tensor.num_variables(), Scalar::new(0));
        let (actual, _) = tensor
            .commit(&out, &mut tensor.context())
            .map_err(|_| "softmax output commit")?;
        if actual != root {
            return Err("softmax output root");
        }
        Ok(())
    }
    pub(crate) fn verify_relation_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        proof: &Proof,
        v_claims: &[zkie_graph::node::op_node::batched_matmul::proof::TensorClaim],
        bind: &[u8],
    ) -> Result<Commitment, &'static str> {
        self.check(c)?;
        if self.approved != Some(c.dag) {
            return Err("unapproved softmax dag");
        }
        let cfg = self.node.config();
        let padded = pad_input(input, cfg.tokens)?;
        let score = proof.score.as_ref().ok_or("missing score proof")?;
        if proof.virtual_softmax.is_some() {
            return Err("unexpected virtual softmax proof");
        }
        let s = proof.softmax.as_ref().ok_or("missing softmax proof")?;
        let t = std::time::Instant::now();
        let score_pcs = zkie_engine::metrics::timing::pcs_counters();
        self.score.verify_for_consumer_with_v(
            &padded,
            &c.score,
            bind,
            score.output_root()?,
            score,
            v_claims,
        )?;
        self.record("score_verify", t);
        self.record_pcs_delta(
            [
                "score_verify_commit_count",
                "score_verify_commit_ns",
                "score_verify_open_count",
                "score_verify_open_ns",
                "score_verify_verify_open_count",
                "score_verify_verify_open_ns",
            ],
            score_pcs,
        );
        let tensor = self.score.tensor_backend();
        let t = std::time::Instant::now();
        let soft_pcs = zkie_engine::metrics::timing::pcs_counters();
        let (mask_root, _) = tensor
            .commit(&mask(cfg, input.0.len())?, &mut tensor.context())
            .map_err(|_| "softmax mask commit")?;
        let node_timings = op::proof::verify_with_length(
            cfg,
            &self.rows,
            tensor,
            &self.output_wide,
            score.output_root()?,
            &mask_root,
            &c.output_table,
            &bind,
            s,
            input.0.len(),
        )?;
        self.record("softmax_verify", t);
        self.record_pcs_delta(
            [
                "soft_verify_commit_count",
                "soft_verify_commit_ns",
                "soft_verify_open_count",
                "soft_verify_open_ns",
                "soft_verify_verify_open_count",
                "soft_verify_verify_open_ns",
            ],
            soft_pcs,
        );
        self.timings.lock().expect("timings").extend(node_timings);
        Ok(s.output_root().clone())
    }
    pub(crate) fn verify_relation_virtual_with_v(
        &self,
        input: &Input,
        c: &Commitments,
        proof: &Proof,
        v_claims: &[zkie_graph::node::op_node::batched_matmul::proof::TensorClaim],
        bind: &[u8],
        probability_claim: &zkie_graph::node::op_node::batched_matmul::proof::TensorClaim,
    ) -> Result<(), &'static str> {
        self.check(c)?;
        if self.approved != Some(c.dag) {
            return Err("unapproved softmax dag");
        }
        if proof.softmax.is_some() {
            return Err("unexpected committed softmax proof");
        }
        let cfg = self.node.config();
        let padded = pad_input(input, cfg.tokens)?;
        let score = proof.score.as_ref().ok_or("missing score proof")?;
        let softmax = proof
            .virtual_softmax
            .as_ref()
            .ok_or("missing softmax proof")?;
        let tensor = self.score.tensor_backend();
        let t = std::time::Instant::now();
        let pcs = zkie_engine::metrics::timing::pcs_counters();
        let (node_timings, score_claim) = op::proof::verify_virtual_with_length(
            cfg,
            &self.rows,
            tensor,
            &self.output_wide,
            &c.output_table,
            bind,
            softmax,
            input.0.len(),
            &zkie_graph::Claim {
                point: probability_claim.point.clone(),
                value: probability_claim.value,
            },
        )?;
        self.record("softmax_verify", t);
        self.record_pcs_delta(
            [
                "soft_verify_commit_count",
                "soft_verify_commit_ns",
                "soft_verify_open_count",
                "soft_verify_open_ns",
                "soft_verify_verify_open_count",
                "soft_verify_verify_open_ns",
            ],
            pcs,
        );
        self.timings.lock().expect("timings").extend(node_timings);
        let score_claim = zkie_graph::node::op_node::batched_matmul::proof::TensorClaim {
            point: score_claim.point,
            value: score_claim.value,
        };
        let t = std::time::Instant::now();
        let pcs = zkie_engine::metrics::timing::pcs_counters();
        self.score.verify_virtual_for_consumer_with_v(
            &padded,
            &c.score,
            bind,
            &score_claim,
            score,
            v_claims,
        )?;
        self.record("score_verify", t);
        self.record_pcs_delta(
            [
                "score_verify_commit_count",
                "score_verify_commit_ns",
                "score_verify_open_count",
                "score_verify_open_ns",
                "score_verify_verify_open_count",
                "score_verify_verify_open_ns",
            ],
            pcs,
        );
        Ok(())
    }
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_merge(&mut self) {
        if let Some(p) = self.virtual_softmax.as_mut() {
            p.research_wrong_merge();
        }
    }
    pub fn research_omit_merge(&mut self) {
        if let Some(p) = self.virtual_softmax.as_mut() {
            p.research_omit_merge();
        }
    }
    pub fn research_omit_reduction(&mut self) {
        if let Some(p) = self.virtual_softmax.as_mut() {
            p.research_omit_reduction();
        }
    }
    pub fn research_wrong_mask(&mut self) {
        if let Some(p) = self.virtual_softmax.as_mut() {
            p.research_wrong_mask();
        }
        if let Some(softmax) = &mut self.softmax {
            softmax.research_wrong_mask();
        }
    }
    pub fn research_wrong_score_claim(&mut self) {
        if let Some(p) = self.score.as_mut() {
            p.research_wrong_score_claim();
        }
    }
    pub fn research_wrong_range_claim(&mut self) {
        if let Some(p) = self.score.as_mut() {
            p.research_wrong_range_claim();
        }
    }
    pub fn research_omit_ln1(&mut self) {
        if let Some(p) = self.score.as_mut() {
            let _ = p.omit_ln();
        }
    }
    pub fn research_omit_score(&mut self) {
        self.score = None;
    }
    pub fn research_omit_softmax(&mut self) {
        self.softmax = None;
        self.virtual_softmax = None;
    }
    pub fn research_wrong_c(&mut self) {
        if let Some(p) = self.virtual_softmax.as_mut() {
            p.research_wrong_c();
        }
        if let Some(p) = self.softmax.as_mut() {
            p.research_wrong_c();
        }
    }
    pub fn research_wrong_exp(&mut self) {
        if let Some(p) = self.virtual_softmax.as_mut() {
            p.research_wrong_exp();
        }
        if let Some(p) = self.softmax.as_mut() {
            p.research_wrong_exp();
        }
    }
    pub fn research_omit_normalization_range(&mut self) {
        if let Some(p) = self.virtual_softmax.as_mut() {
            p.research_omit_normalization_range();
        }
        if let Some(p) = self.softmax.as_mut() {
            p.research_omit_normalization_range();
        }
    }
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_tail(&mut self) {
        if let Some(p) = self.virtual_softmax.as_mut() {
            p.research_wrong_tail();
        }
        if let Some(p) = self.softmax.as_mut() {
            p.research_wrong_tail();
        }
    }
    pub fn research_omit_score_range(&mut self) {
        if let Some(p) = self.score.as_mut() {
            p.omit_range();
        }
    }
    pub fn research_wrong_value_view(&mut self) {
        if let Some(p) = self.score.as_mut() {
            p.swap_value_views();
        }
    }
    pub fn research_wrong_score_opening(&mut self) {
        if let Some(p) = self.score.as_mut() {
            p.swap_openings();
        }
    }
}

impl State {
    pub(crate) fn approve_identity(&mut self, dag: ProofDagId) {
        self.approved = Some(dag);
    }
}

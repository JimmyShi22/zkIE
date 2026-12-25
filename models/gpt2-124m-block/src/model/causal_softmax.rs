//! Real GPT-2 LN1 → fused QKV → score → causal Softmax Model.
use super::{attention_score, Input};
use crate::graph;
use sha2::{Digest, Sha256};
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, Scalar};
use zkie_engine::{
    execution::context::{Context, RequestKey},
    Model, ProvingInput,
};
use zkie_graph::node::op_node::causal_softmax::{self as op, CausalSoftmax, Config, Tables};
use zkie_graph::numeric::contract::ProofDagId;
const HEADS: usize = 12;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
pub struct Witness {
    score: Context<attention_score::Output, attention_score::Witness>,
}
pub struct Commitments {
    score: attention_score::Commitments,
    mask: Commitment,
    selection: Commitment,
    output_table: Commitment,
    dag: ProofDagId,
}
impl Commitments {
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
            mask: self.mask.clone(),
            selection: self.selection.clone(),
            output_table: self.output_table.clone(),
            dag: self.dag,
        }
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    score: Option<attention_score::Proof>,
    softmax: Option<op::proof::Proof>,
}
impl Proof {
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = b"zkie-gpt2-causal-softmax-v1".to_vec();
        out.extend(bincode::serialize(self).map_err(|_| "softmax proof encode")?);
        Ok(out)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let data = bytes
            .strip_prefix(b"zkie-gpt2-causal-softmax-v1")
            .ok_or("softmax proof version")?;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(8 * 1024 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(data)
            .map_err(|_| "softmax proof decode")
    }
}
pub struct Gpt2CausalSoftmax {
    score: attention_score::Gpt2AttentionScore,
    node: CausalSoftmax,
    rows: Backend,
    selection_wide: Backend,
    output_wide: Backend,
    selection: Vec<i64>,
    output_table: Vec<i64>,
    security: usize,
    pow: usize,
    approved: Option<ProofDagId>,
    timings: std::sync::Mutex<Vec<(&'static str, u128)>>,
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
fn mask(cfg: Config) -> Result<Vec<Scalar>, &'static str> {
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
            Scalar::new(u64::from(h < cfg.heads && k <= q))
        })
        .collect())
}
fn binding(c: &Commitments, input: &Input, output: &Output) -> Result<Vec<u8>, &'static str> {
    let mut h = Sha256::new();
    h.update(b"gpt2-causal-softmax-request-v1");
    h.update(c.dag.0);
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
    h.update(
        bincode::serialize(&(&c.mask, &c.selection, &c.output_table))
            .map_err(|_| "softmax roots encode")?,
    );
    Ok(h.finalize().to_vec())
}
impl Gpt2CausalSoftmax {
    pub fn set_execution_resources(
        &mut self,
        resources: &zkie_engine::execution::resources::ExecutionResources,
    ) {
        self.score.set_execution_resources(resources);
        self.rows.set_execution_pool(resources.pool());
        self.selection_wide.set_execution_pool(resources.pool());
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
        selection: Vec<i64>,
        output_table: Vec<i64>,
    ) -> Result<Self, &'static str> {
        if cfg.heads != HEADS || cfg.tokens != tokens || tokens != 64 {
            return Err("real softmax shape");
        }
        let node = CausalSoftmax::new(cfg)?;
        node.validate_tables(Tables {
            selection: &selection,
            output: &output_table,
        })?;
        let score = attention_score::Gpt2AttentionScore::new(g, b, w, bias, tokens, security, pow)?;
        let tn = score.tensor_backend().num_variables();
        let rn = (HEADS.next_power_of_two() * tokens).trailing_zeros() as usize;
        let sw = tn.max(selection.len().next_power_of_two().trailing_zeros() as usize);
        let ow = tn.max(output_table.len().next_power_of_two().trailing_zeros() as usize);
        Ok(Self {
            score,
            node,
            rows: backend(rn, security, pow)?,
            selection_wide: backend(sw, security, pow)?,
            output_wide: backend(ow, security, pow)?,
            selection,
            output_table,
            security,
            pow,
            approved: None,
            timings: std::sync::Mutex::new(Vec::new()),
        })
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
        selection: Vec<i64>,
        output_table: Vec<i64>,
        qkv_dag: ProofDagId,
        score_dag: ProofDagId,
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
            cfg,
            selection,
            output_table,
        )?;
        m.score = attention_score::Gpt2AttentionScore::verifier(
            g, b, w, bias, tokens, security, pow, qkv_dag, score_dag,
        )?;
        m.approved = Some(dag);
        Ok(m)
    }
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        self.timings.lock().expect("timings").clone()
    }
    fn record(&self, name: &'static str, t: std::time::Instant) {
        self.timings
            .lock()
            .expect("timings")
            .push((name, t.elapsed().as_nanos()));
    }
    fn dag(&self, c: &Commitments) -> Result<ProofDagId, &'static str> {
        let (g, s, n) = self.score.compiled_graph_for(&c.score)?;
        graph::causal_softmax::compile(
            g,
            s,
            n,
            self.node.config(),
            &c.mask,
            &c.selection,
            &c.output_table,
            self.security,
            self.pow,
        )
    }
    fn check(&self, c: &Commitments) -> Result<(), &'static str> {
        if self.dag(c)? != c.dag {
            return Err("softmax dag");
        }
        Ok(())
    }
}
impl Model for Gpt2CausalSoftmax {
    type Input = Input;
    type Statement = Statement;
    type Output = Output;
    type Witness = Witness;
    type Commitments = Commitments;
    type Proof = Proof;
    type Error = &'static str;
    fn commit(&self) -> Result<Commitments, Self::Error> {
        let t = std::time::Instant::now();
        let score = self.score.commit()?;
        let tensor = self.score.tensor_backend();
        let (mask, _) = tensor
            .commit(&mask(self.node.config())?, &mut tensor.context())
            .map_err(|_| "softmax mask commit")?;
        let (selection, _) = self
            .selection_wide
            .commit(
                &padded_table(&self.selection_wide, &self.selection)?,
                &mut self.selection_wide.context(),
            )
            .map_err(|_| "selection table commit")?;
        let (output_table, _) = self
            .output_wide
            .commit(
                &padded_table(&self.output_wide, &self.output_table)?,
                &mut self.output_wide.context(),
            )
            .map_err(|_| "output table commit")?;
        let mut c = Commitments {
            score,
            mask,
            selection,
            output_table,
            dag: ProofDagId([0; 32]),
        };
        c.dag = self.dag(&c)?;
        self.record("commit", t);
        Ok(c)
    }
    fn request_key(&self, input: &Input, c: &Commitments) -> Result<RequestKey, Self::Error> {
        self.check(c)?;
        let mut key = self.score.request_key(input, &c.score)?;
        key.dag = c.dag;
        Ok(key)
    }
    fn compute(&self, input: &Input, c: &Commitments) -> Result<(Output, Witness), Self::Error> {
        self.check(c)?;
        let t = std::time::Instant::now();
        let score = self.score.inference(input, &c.score)?;
        let (v, _) = score
            .for_request(&self.score.request_key(input, &c.score)?)
            .ok_or("score context")?;
        let (out, _) = self.node.compute(
            &v.0,
            Tables {
                selection: &self.selection,
                output: &self.output_table,
            },
        )?;
        self.record("inference", t);
        Ok((Output(out.0), Witness { score }))
    }
    fn prove_witness(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, Self::Error> {
        self.check(c)?;
        let (output, w) = execution.values();
        let bind = binding(c, input, output)?;
        let t = std::time::Instant::now();
        let score = self
            .score
            .prove_for_consumer(input, &c.score, &w.score, &bind)?;
        self.record("score_prove", t);
        let (v, _) = w
            .score
            .for_request(&self.score.request_key(input, &c.score)?)
            .ok_or("score context")?;
        let tensor = self.score.tensor_backend();
        let mut values: Vec<_> = v.0.iter().copied().map(signed).collect();
        values.resize(1 << tensor.num_variables(), Scalar::new(0));
        let (root, data) = tensor
            .commit(&values, &mut tensor.context())
            .map_err(|_| "score commit")?;
        if &root != score.output_root()? {
            return Err("score commitment mismatch");
        }
        let t = std::time::Instant::now();
        let (actual, mask, softmax, node_witness) = op::proof::prove(
            &self.node,
            &self.rows,
            tensor,
            &self.selection_wide,
            &self.output_wide,
            &v.0,
            &root,
            &data,
            Tables {
                selection: &self.selection,
                output: &self.output_table,
            },
            &bind,
        )?;
        self.record("softmax_prove", t);
        self.timings
            .lock()
            .expect("timings")
            .extend(node_witness.timings);
        if actual != output.0 || mask != c.mask {
            return Err("softmax execution mismatch");
        }
        Ok(Proof {
            score: Some(score),
            softmax: Some(softmax),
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
            return Err("unapproved softmax dag");
        }
        let cfg = self.node.config();
        if statement.output.0.len() != cfg.heads * cfg.tokens * cfg.tokens {
            return Err("softmax output shape");
        }
        let bind = binding(c, &statement.input, &statement.output)?;
        let score = proof.score.as_ref().ok_or("missing score proof")?;
        let s = proof.softmax.as_ref().ok_or("missing softmax proof")?;
        let t = std::time::Instant::now();
        self.score.verify_for_consumer(
            &statement.input,
            &c.score,
            &bind,
            score.output_root()?,
            score,
        )?;
        self.record("score_verify", t);
        let tensor = self.score.tensor_backend();
        let t = std::time::Instant::now();
        let node_timings = op::proof::verify(
            cfg,
            &self.rows,
            tensor,
            &self.selection_wide,
            &self.output_wide,
            score.output_root()?,
            &c.mask,
            &c.selection,
            &c.output_table,
            &bind,
            s,
        )?;
        self.record("softmax_verify", t);
        self.timings.lock().expect("timings").extend(node_timings);
        let mut out: Vec<_> = statement.output.0.iter().copied().map(signed).collect();
        out.resize(1 << tensor.num_variables(), Scalar::new(0));
        let (root, _) = tensor
            .commit(&out, &mut tensor.context())
            .map_err(|_| "softmax output commit")?;
        if &root != s.output_root() {
            return Err("softmax output root");
        }
        Ok(())
    }
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_omit_score(&mut self) {
        self.score = None;
    }
    pub fn research_omit_softmax(&mut self) {
        self.softmax = None;
    }
    pub fn research_wrong_c(&mut self) {
        if let Some(p) = self.softmax.as_mut() {
            p.research_wrong_c();
        }
    }
    pub fn research_wrong_exp(&mut self) {
        if let Some(p) = self.softmax.as_mut() {
            p.research_wrong_exp();
        }
    }
    pub fn research_omit_normalization_range(&mut self) {
        if let Some(p) = self.softmax.as_mut() {
            p.research_omit_normalization_range();
        }
    }
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_tail(&mut self) {
        if let Some(p) = self.softmax.as_mut() {
            p.research_wrong_tail();
        }
    }
    pub fn research_omit_score_range(&mut self) {
        if let Some(p) = self.score.as_mut() {
            p.omit_range();
        }
    }
    pub fn research_wrong_score_opening(&mut self) {
        if let Some(p) = self.score.as_mut() {
            p.swap_openings();
        }
    }
}
#[cfg(feature = "research-test-hooks")]
impl Commitments {
    pub fn research_wrong_mask(&mut self) {
        std::mem::swap(&mut self.mask, &mut self.selection);
    }
}

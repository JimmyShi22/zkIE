//! Unified GPT-2 Block Model entry point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input(pub Vec<Vec<i64>>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
use super::{causal_softmax as soft, publication::identity};
use crate::config::{
    buckets::{bucket_set, TOKEN_BUCKETS},
    parameters::ModelParameters,
};
use zkie_engine::{
    execution::{context::RequestKey, publication::BucketCommitment},
    Model, ProvingInput,
};
use zkie_graph::node::op_node::causal_softmax::Tables;

impl ModelParameters {
    pub(crate) fn build_component(
        &self,
        tokens: usize,
    ) -> Result<soft::CausalSoftmaxComponent, &'static str> {
        soft::CausalSoftmaxComponent::new(
            self.gamma.clone(),
            self.beta.clone(),
            self.weights.clone(),
            self.bias.clone(),
            tokens,
            self.security,
            self.pow,
            self.config(tokens)?,
            self.table.clone(),
            &self.resources,
        )
    }
    pub(crate) fn verifier_component(
        &self,
        tokens: usize,
        c: &soft::Commitments,
    ) -> Result<soft::CausalSoftmaxComponent, &'static str> {
        soft::CausalSoftmaxComponent::verifier(
            self.gamma.clone(),
            self.beta.clone(),
            self.weights.clone(),
            self.bias.clone(),
            tokens,
            self.security,
            self.pow,
            self.config(tokens)?,
            self.table.clone(),
            c.qkv_dag_id(),
            c.score_dag_id(),
            c.dag_id(),
            &self.resources,
        )
    }
}

pub struct Gpt2Block {
    bucket: usize,
    softmax: soft::CausalSoftmaxComponent,
    parameters: ModelParameters,
    approved: Option<BucketCommitment>,
}
pub struct Commitments {
    bucket: usize,
    graph: soft::Commitments,
    identity: BucketCommitment,
}
impl Commitments {
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_identity(&mut self) {
        self.identity.0[0] ^= 1;
    }
    pub fn dag_id(&self) -> zkie_graph::numeric::contract::ProofDagId {
        self.graph.dag_id()
    }
    pub fn identity(&self) -> BucketCommitment {
        self.identity
    }
    pub fn bucket(&self) -> usize {
        self.bucket
    }
    pub fn public(&self) -> Self {
        Self {
            bucket: self.bucket,
            graph: self.graph.public(),
            identity: self.identity,
        }
    }
    pub fn to_public_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut bytes = b"zkie-independent-bucket-v1".to_vec();
        bytes.extend(
            bincode::serialize(&(self.bucket, self.graph.encode_public()?, self.identity.0))
                .map_err(|_| "bucket publication encoding")?,
        );
        Ok(bytes)
    }
}
pub struct Witness {
    inner: soft::Witness,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    bucket: usize,
    length: usize,
    identity: [u8; 32],
    inner: soft::Proof,
}
impl Proof {
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_bucket(&mut self) {
        self.bucket = 16;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_publication(&mut self) {
        self.identity[0] ^= 1;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_c(&mut self) {
        self.inner.research_wrong_c();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_mask(&mut self) {
        self.inner.research_wrong_mask();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_exp(&mut self) {
        self.inner.research_wrong_exp();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_score(&mut self) {
        self.inner.research_omit_score();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_score_opening(&mut self) {
        self.inner.research_wrong_score_opening();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_score_range(&mut self) {
        self.inner.research_omit_score_range();
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut bytes = b"zkie-independent-proof-v1".to_vec();
        bytes.extend(bincode::serialize(self).map_err(|_| "bucket proof encoding")?);
        Ok(bytes)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let payload = bytes
            .strip_prefix(b"zkie-independent-proof-v1")
            .ok_or("bucket proof version")?;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(8 * 1024 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(payload)
            .map_err(|_| "bucket proof decoding")
    }
}
impl Gpt2Block {
    /// Creates exactly one graph and backend, selected by request length.
    pub fn new(p: &ModelParameters, length: usize) -> Result<Self, &'static str> {
        let bucket = bucket_set()?.select(length)?;
        Ok(Self {
            bucket,
            softmax: p.build_component(bucket)?,
            parameters: p.clone(),
            approved: None,
        })
    }
    pub fn bucket(&self) -> usize {
        self.bucket
    }
    pub fn initialized_buckets(&self) -> [usize; 1] {
        [self.bucket]
    }
    pub fn actual_domains(&self) -> (usize, usize, usize) {
        self.softmax.actual_domains()
    }
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        self.softmax.timings()
    }
    pub fn read_public_commitments(
        &self,
        bytes: &[u8],
        expected: BucketCommitment,
    ) -> Result<Commitments, &'static str> {
        use bincode::Options;
        let data = bytes
            .strip_prefix(b"zkie-independent-bucket-v1")
            .ok_or("bucket publication version")?;
        let (bucket, encoded, id): (usize, Vec<u8>, [u8; 32]) = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(1 << 30)
            .reject_trailing_bytes()
            .deserialize(data)
            .map_err(|_| "bucket publication decoding")?;
        if bucket != self.bucket || id != expected.0 {
            return Err("bucket publication mismatch");
        }
        let graph = self.softmax.decode_public(&encoded)?;
        if identity(&self.parameters, bucket, &graph)? != expected
            || graph.publication() != Some(id)
        {
            return Err("bucket publication identity");
        }
        Ok(Commitments {
            bucket,
            graph,
            identity: expected,
        })
    }
    pub fn verifier(
        p: &ModelParameters,
        c: &Commitments,
        expected: BucketCommitment,
    ) -> Result<Self, &'static str> {
        if !TOKEN_BUCKETS.contains(&c.bucket)
            || c.identity != expected
            || identity(p, c.bucket, &c.graph)? != expected
            || c.graph.publication() != Some(expected.0)
        {
            return Err("unapproved bucket publication");
        }
        let softmax = p.verifier_component(c.bucket, &c.graph)?;
        softmax.check(&c.graph)?;
        Ok(Self {
            bucket: c.bucket,
            softmax,
            parameters: p.clone(),
            approved: Some(expected),
        })
    }
    /// Resolve the expected commitment from verifier-owned registration.
    pub fn verifier_for_request(
        p: &ModelParameters,
        c: &Commitments,
        registry: &zkie_engine::execution::publication::ApprovedBuckets,
        length: usize,
    ) -> Result<Self, &'static str> {
        let (bucket, expected) = registry.select(length)?;
        if c.bucket != bucket {
            return Err("unapproved request bucket");
        }
        Self::verifier(p, c, expected)
    }
    fn check_request(&self, input: &Input, c: &Commitments) -> Result<(), &'static str> {
        if bucket_set()?.select(input.0.len())? != self.bucket
            || c.bucket != self.bucket
            || identity(&self.parameters, self.bucket, &c.graph)? != c.identity
            || c.graph.publication() != Some(c.identity.0)
        {
            return Err("request bucket mismatch");
        }
        Ok(())
    }
}
impl Model for Gpt2Block {
    type Input = Input;
    type Output = Output;
    type Statement = Statement;
    type Witness = Witness;
    type Commitments = Commitments;
    type Proof = Proof;
    type Error = &'static str;
    fn commit(&self) -> Result<Commitments, Self::Error> {
        let t = std::time::Instant::now();
        let table = self.softmax.prepare_exp_table()?;
        let mut graph = self.softmax.commit_reusing_exp_table(&table)?;
        self.softmax.record("commit_with_table", t);
        let id = identity(&self.parameters, self.bucket, &graph)?;
        graph.set_publication(id.0);
        Ok(Commitments {
            bucket: self.bucket,
            graph,
            identity: id,
        })
    }
    fn request_key(&self, input: &Input, c: &Commitments) -> Result<RequestKey, Self::Error> {
        self.check_request(input, c)?;
        self.softmax.check(&c.graph)?;
        let padded = soft::pad_input(input, self.softmax.node.config().tokens)?;
        let mut key = self.softmax.score.request_fields(&padded, &c.graph.score)?;
        key.dag = c.graph.dag;
        if let Some(publication) = c.graph.publication {
            key.parameters.extend_from_slice(b"publication-v1");
            key.parameters.extend_from_slice(&publication);
        }
        key.parameters
            .extend_from_slice(&(input.0.len() as u64).to_le_bytes());
        key.parameters
            .extend_from_slice(&(self.bucket as u64).to_le_bytes());
        Ok(key)
    }
    fn mismatched_context_error(&self) -> Option<Self::Error> {
        Some("mismatched request context")
    }
    fn compute(&self, input: &Input, c: &Commitments) -> Result<(Output, Witness), Self::Error> {
        self.check_request(input, c)?;
        self.softmax.check(&c.graph)?;
        let start = std::time::Instant::now();
        let padded = soft::pad_input(input, self.softmax.node.config().tokens)?;
        let (score_output, score) = self
            .softmax
            .score
            .compute_component(&padded, &c.graph.score)?;
        let (output, softmax) = self.softmax.node.compute_with_length(
            &score_output.0,
            Tables {
                output: &self.softmax.output_table,
            },
            input.0.len(),
        )?;
        self.softmax.record("inference", start);
        let inner = soft::Witness {
            score_output,
            score,
            softmax,
        };
        Ok((Output(output.0), Witness { inner }))
    }
    fn prove_witness(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, Self::Error> {
        self.check_request(input, c)?;
        let (expected, w) = execution.values();
        let inner = self
            .softmax
            .prove_relation(input, &c.graph, expected, &w.inner)?;
        Ok(Proof {
            bucket: self.bucket,
            length: input.0.len(),
            identity: c.identity.0,
            inner,
        })
    }
    fn verify(&self, s: &Statement, c: &Commitments, p: &Proof) -> Result<(), Self::Error> {
        self.check_request(&s.input, c)?;
        if self.approved != Some(c.identity)
            || p.identity != c.identity.0
            || p.bucket != self.bucket
            || p.length != s.input.0.len()
        {
            return Err("unapproved bucket proof");
        }
        self.softmax.verify_relation(s, &c.graph, &p.inner)
    }
}

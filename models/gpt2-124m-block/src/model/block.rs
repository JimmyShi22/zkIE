//! Unified GPT-2 Block Model entry point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input(pub Vec<Vec<i64>>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
use super::{causal_softmax as soft, output_projection as projection, publication::identity};
use crate::config::{
    buckets::{bucket_set, TOKEN_BUCKETS},
    parameters::ModelParameters,
};
use sha2::{Digest, Sha256};
use zkie_engine::{
    execution::{context::RequestKey, publication::BucketCommitment},
    Model, ProvingInput,
};
use zkie_graph::node::op_node::attention_value::{proof as value_proof, AttentionValue};
use zkie_graph::node::op_node::causal_softmax::Tables;

impl ModelParameters {
    fn bind_ln2_dag(
        &self,
        bucket: usize,
        original: (
            zkie_graph::numeric::contract::ProofDagId,
            zkie_graph::NodeId,
        ),
    ) -> Result<
        (
            zkie_graph::numeric::contract::ProofDagId,
            zkie_graph::NodeId,
        ),
        &'static str,
    > {
        let original = if let Some(cfg) = self.reciprocal_ln1 {
            if !bucket.is_power_of_two() {
                return Err("reciprocal LN1 bucket");
            }
            let frozen =
                zkie_graph::node::op_node::layer_norm::reciprocal_instance::Frozen::new(cfg)?;
            let plan = zkie_graph::node::op_node::layer_norm::reciprocal_tensor_plan::build(
                &frozen,
                bucket.trailing_zeros() as u8,
                8,
            )?;
            let mut h = Sha256::new();
            h.update(b"gpt2-block-reciprocal-ln1-dag-v1");
            h.update(original.0 .0);
            h.update(plan.frozen_identity(&frozen)?);
            (
                zkie_graph::numeric::contract::ProofDagId(h.finalize().into()),
                original.1,
            )
        } else {
            original
        };
        if let Some(cfg) = self.reciprocal_config()? {
            if !bucket.is_power_of_two() {
                return Err("reciprocal bucket");
            }
            let frozen =
                zkie_graph::node::op_node::layer_norm::reciprocal_instance::Frozen::new(cfg)?;
            let plan = zkie_graph::node::op_node::layer_norm::reciprocal_tensor_plan::build(
                &frozen,
                bucket.trailing_zeros() as u8,
                8,
            )?;
            let mut h = Sha256::new();
            h.update(b"gpt2-block-reciprocal-ln2-dag-v1");
            h.update(original.0 .0);
            h.update(plan.frozen_identity(&frozen)?);
            return Ok((
                zkie_graph::numeric::contract::ProofDagId(h.finalize().into()),
                original.1,
            ));
        }
        let Some(cfg) = self.fused_config(bucket)? else {
            return Ok(original);
        };
        let fused =
            zkie_graph::node::op_node::layer_norm::fused_relation::build(cfg)?.frozen_identity()?;
        let mut h = Sha256::new();
        h.update(b"gpt2-block-fused-ln2-dag-v1");
        h.update(original.0 .0);
        h.update(fused);
        Ok((
            zkie_graph::numeric::contract::ProofDagId(h.finalize().into()),
            original.1,
        ))
    }
    pub(crate) fn build_component(
        &self,
        tokens: usize,
    ) -> Result<soft::CausalSoftmaxComponent, &'static str> {
        let mut component = soft::CausalSoftmaxComponent::new(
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
        )?;
        component.score.set_ln1_precision(self.ln1_precision)?;
        component.score.set_reciprocal_ln1(self.reciprocal_ln1)?;
        if self.reciprocal_ln1.is_none() {
            component.score.enable_virtual_ln_inputs()?;
        }
        Ok(component)
    }
    pub(crate) fn verifier_component(
        &self,
        tokens: usize,
        c: &soft::Commitments,
    ) -> Result<soft::CausalSoftmaxComponent, &'static str> {
        let mut component = soft::CausalSoftmaxComponent::verifier(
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
        )?;
        component.score.set_ln1_precision(self.ln1_precision)?;
        component.score.set_reciprocal_ln1(self.reciprocal_ln1)?;
        if self.reciprocal_ln1.is_none() {
            component.score.enable_virtual_ln_inputs()?;
        }
        Ok(component)
    }
}

pub struct Gpt2Block {
    bucket: usize,
    softmax: soft::CausalSoftmaxComponent,
    attention: AttentionValue,
    projection: projection::Component,
    residual: super::residual::Residual,
    ln2: super::ln2::Component,
    parameters: ModelParameters,
    approved: Option<BucketCommitment>,
}
pub struct Commitments {
    bucket: usize,
    graph: soft::Commitments,
    projection: projection::Commitments,
    ln2: super::layer_norm::Commitments,
    residual_node: zkie_graph::NodeId,
    dag: zkie_graph::numeric::contract::ProofDagId,
    identity: BucketCommitment,
}
impl Commitments {
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_identity(&mut self) {
        self.identity.0[0] ^= 1;
    }
    pub fn dag_id(&self) -> zkie_graph::numeric::contract::ProofDagId {
        self.dag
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
            projection: self.projection.public(),
            ln2: self.ln2.public(),
            residual_node: self.residual_node,
            dag: self.dag,
            identity: self.identity,
        }
    }
    pub fn to_public_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut bytes = b"zkie-independent-bucket-v4-ln2".to_vec();
        bytes.extend(
            bincode::serialize(&(
                self.bucket,
                self.graph.encode_public()?,
                &self.projection.weights,
                &self.projection.bias,
                self.ln2.encode_public()?,
                self.residual_node.0 as u64,
                self.dag.0,
                self.identity.0,
            ))
            .map_err(|_| "bucket publication encoding")?,
        );
        Ok(bytes)
    }
}
enum Ln2Witness {
    Baseline(super::ln2::Witness),
    Fused(super::ln2::FusedWitness),
    Reciprocal(super::ln2::ReciprocalWitness),
}
pub struct Witness {
    inner: soft::Witness,
    probabilities: Vec<i64>,
    values: Vec<i64>,
    context: Vec<i64>,
    projected: Vec<i64>,
    residual_output: Vec<i64>,
    ln2: Ln2Witness,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    bucket: usize,
    length: usize,
    identity: [u8; 32],
    inner: soft::Proof,
    attention: Option<value_proof::Proof>,
    projection: Option<projection::Proof>,
    ln2: Option<super::ln2::Proof>,
    fused_ln2: Option<super::ln2::FusedProof>,
    reciprocal_ln2: Option<super::ln2::ReciprocalProof>,
}
impl Proof {
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_ln2(&mut self) {
        self.ln2 = None;
        self.fused_ln2 = None;
        self.reciprocal_ln2 = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_reciprocal_omit_relation(&mut self) {
        if let Some(p) = &mut self.reciprocal_ln2 {
            p.research_omit_relation();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_reciprocal_omit_middle_merge(&mut self) {
        if let Some(p) = &mut self.reciprocal_ln2 {
            p.research_omit_middle_merge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_reciprocal_omit_remainder_merge(&mut self) {
        if let Some(p) = &mut self.reciprocal_ln2 {
            p.research_omit_remainder_merge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_reciprocal_omit_normalized_merge(&mut self) {
        if let Some(p) = &mut self.reciprocal_ln2 {
            p.research_omit_normalized_merge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_reciprocal_omit_input_merge(&mut self) {
        if let Some(p) = &mut self.reciprocal_ln2 {
            p.research_omit_input_merge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_reciprocal_omit_input_relation(&mut self) {
        if let Some(p) = &mut self.reciprocal_ln2 {
            p.research_omit_input_relation();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_reciprocal_wrong_root(&mut self) {
        if let Some(p) = &mut self.reciprocal_ln2 {
            p.research_wrong_root();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_reciprocal_wrong_merge(&mut self) {
        if let Some(p) = &mut self.reciprocal_ln2 {
            p.research_wrong_merge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_fused_omit_input_bridge(&mut self) {
        if let Some(p) = &mut self.fused_ln2 {
            p.research_omit_input_bridge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_fused_wrong_merge(&mut self) {
        if let Some(p) = &mut self.fused_ln2 {
            p.research_wrong_merge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_fused_wrong_mean(&mut self) {
        if let Some(p) = &mut self.fused_ln2 {
            p.research_wrong_mean_root();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_fused_wrong_divisor(&mut self) {
        if let Some(p) = &mut self.fused_ln2 {
            p.research_wrong_divisor_root();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_fused_wrong_output_root(&mut self) {
        if let Some(p) = &mut self.fused_ln2 {
            p.research_wrong_output_root();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_fused_omit_graph(&mut self) {
        if let Some(p) = &mut self.fused_ln2 {
            p.research_omit_graph();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_merge(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_wrong_merge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_ln2_floor(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_omit_floor();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_remainder(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_wrong_remainder();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_input_root(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_wrong_input_root();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_a(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_wrong_aux("a");
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_b(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_wrong_aux("b");
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_projection(&mut self) {
        self.projection = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_projection_floor(&mut self) {
        if let Some(p) = &mut self.projection {
            p.research_wrong_floor();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_projection_view(&mut self) {
        if let Some(p) = &mut self.projection {
            p.research_omit_view();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_projection_linear(&mut self) {
        if let Some(p) = &mut self.projection {
            p.research_omit_linear();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_attention(&mut self) {
        self.attention = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_value_range(&mut self) {
        if let Some(p) = &mut self.attention {
            p.research_omit_value_range();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_p_merge(&mut self) {
        self.inner.research_wrong_merge();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_p_merge(&mut self) {
        self.inner.research_omit_merge();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_p_reduction(&mut self) {
        self.inner.research_omit_reduction();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_score_claim(&mut self) {
        self.inner.research_wrong_score_claim();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_range_claim(&mut self) {
        self.inner.research_wrong_range_claim();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_lookup_index(&mut self) {
        self.inner.research_wrong_tail();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_normalization(&mut self) {
        self.inner.research_omit_normalization_range();
    }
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
    pub fn research_omit_ln1(&mut self) {
        self.inner.research_omit_ln1();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_score(&mut self) {
        self.inner.research_omit_score();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_value_view(&mut self) {
        self.inner.research_wrong_value_view();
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
        if self.reciprocal_ln2.is_some() {
            let mut bytes = b"zkie-independent-proof-v15-reciprocal-ln2".to_vec();
            bytes.extend(bincode::serialize(self).map_err(|_| "bucket proof encoding")?);
            return Ok(bytes);
        }
        if self.fused_ln2.is_some() {
            let mut bytes = b"zkie-independent-proof-v14-fused-ln2".to_vec();
            bytes.extend(
                bincode::serialize(&(
                    self.bucket,
                    self.length,
                    self.identity,
                    &self.inner,
                    &self.attention,
                    &self.projection,
                    &self.ln2,
                    &self.fused_ln2,
                ))
                .map_err(|_| "bucket proof encoding")?,
            );
            return Ok(bytes);
        }
        let mut bytes = b"zkie-independent-proof-v13-ln2".to_vec();
        bytes.extend(
            bincode::serialize(&(
                self.bucket,
                self.length,
                self.identity,
                &self.inner,
                &self.attention,
                &self.projection,
                &self.ln2,
            ))
            .map_err(|_| "bucket proof encoding")?,
        );
        Ok(bytes)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        if let Some(payload) = bytes.strip_prefix(b"zkie-independent-proof-v15-reciprocal-ln2") {
            return bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(8 * 1024 * 1024 * 1024)
                .reject_trailing_bytes()
                .deserialize(payload)
                .map_err(|_| "bucket proof decoding");
        }
        if let Some(payload) = bytes.strip_prefix(b"zkie-independent-proof-v14-fused-ln2") {
            let (bucket, length, identity, inner, attention, projection, ln2, fused_ln2) =
                bincode::DefaultOptions::new()
                    .with_fixint_encoding()
                    .with_limit(8 * 1024 * 1024 * 1024)
                    .reject_trailing_bytes()
                    .deserialize(payload)
                    .map_err(|_| "bucket proof decoding")?;
            return Ok(Self {
                bucket,
                length,
                identity,
                inner,
                attention,
                projection,
                ln2,
                fused_ln2,
                reciprocal_ln2: None,
            });
        }
        let payload = bytes
            .strip_prefix(b"zkie-independent-proof-v13-ln2")
            .ok_or("bucket proof version")?;
        let (bucket, length, identity, inner, attention, projection, ln2) =
            bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(8 * 1024 * 1024 * 1024)
                .reject_trailing_bytes()
                .deserialize(payload)
                .map_err(|_| "bucket proof decoding")?;
        Ok(Self {
            bucket,
            length,
            identity,
            inner,
            attention,
            projection,
            ln2,
            fused_ln2: None,
            reciprocal_ln2: None,
        })
    }
}
impl Gpt2Block {
    /// Creates exactly one graph and backend, selected by request length.
    pub fn new(p: &ModelParameters, length: usize) -> Result<Self, &'static str> {
        let bucket = bucket_set()?.select(length)?;
        let softmax = p.build_component(bucket)?;
        let projection = projection::Component::new(
            bucket,
            u64::from(p.config(bucket)?.normalization_tolerance),
            p.attention_value_config(bucket)?,
            p.output_precision,
            p.output_weights.clone(),
            p.output_bias.clone(),
            softmax.score.value_backend(),
        )?;
        let residual = super::residual::Residual::new(bucket, &projection.op)?;
        let ln2 = super::ln2::Component::new(
            p.ln2_gamma.clone(),
            p.ln2_beta.clone(),
            bucket,
            residual.output_fraction,
            p.ln2_precision,
            p.security,
            p.pow,
            &p.resources,
        )?;
        Ok(Self {
            bucket,
            softmax,
            attention: AttentionValue::new(p.attention_value_config(bucket)?)?,
            projection,
            residual,
            ln2,
            parameters: p.clone(),
            approved: None,
        })
    }
    pub fn bucket(&self) -> usize {
        self.bucket
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_residual_contract(&self) -> (u8, u8, u64, i64, i128) {
        (
            self.residual.input_fraction,
            self.residual.output_fraction,
            self.residual.scale,
            self.residual.output_abs,
            self.projection.op.bounds().output_abs,
        )
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_residual_input(&mut self) {
        self.projection.research_omit_residual_input();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_scale(&mut self) {
        self.ln2.rescale.shift ^= 1;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_residual_scale(&mut self) {
        self.residual.scale ^= 1;
    }
    pub fn initialized_buckets(&self) -> [usize; 1] {
        [self.bucket]
    }
    pub fn actual_domains(&self) -> (usize, usize, usize) {
        self.softmax.actual_domains()
    }
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        let mut result = self.softmax.timings();
        result.extend(self.projection.timings());
        result.extend(self.ln2.timings());
        result
    }
    pub fn read_public_commitments(
        &self,
        bytes: &[u8],
        expected: BucketCommitment,
    ) -> Result<Commitments, &'static str> {
        use bincode::Options;
        let data = bytes
            .strip_prefix(b"zkie-independent-bucket-v4-ln2")
            .ok_or("bucket publication version")?;
        let (bucket, encoded, weights, bias, ln2_bytes, residual_node, dag, id): (
            usize,
            Vec<u8>,
            Vec<zkie_core::pcs::whir::Commitment>,
            Vec<zkie_core::pcs::whir::Commitment>,
            Vec<u8>,
            u64,
            [u8; 32],
            [u8; 32],
        ) = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(1 << 30)
            .reject_trailing_bytes()
            .deserialize(data)
            .map_err(|_| "bucket publication decoding")?;
        if bucket != self.bucket || id != expected.0 {
            return Err("bucket publication mismatch");
        }
        let graph = self.softmax.decode_public(&encoded)?;
        let dag = zkie_graph::numeric::contract::ProofDagId(dag);
        let ln2 = self.ln2.inner.decode_public(&ln2_bytes)?;
        let residual_node =
            zkie_graph::NodeId(usize::try_from(residual_node).map_err(|_| "residual node")?);
        let projection = projection::Commitments {
            weights,
            bias,
            weight_data: None,
            bias_data: None,
        };
        if self.parameters.bind_ln2_dag(
            bucket,
            self.softmax.output_projection_dag(
                &graph,
                self.parameters.attention_value_config(bucket)?,
                &self.projection.op,
                self.projection.precision,
                &projection.weights,
                &projection.bias,
                self.parameters.ln2_precision,
                &ln2,
            )?,
        )? != (dag, residual_node)
            || identity(&self.parameters, bucket, &graph, &projection, &ln2, dag)? != expected
            || graph.publication() != Some(id)
        {
            return Err("bucket publication identity");
        }
        Ok(Commitments {
            bucket,
            graph,
            projection,
            ln2,
            residual_node,
            dag,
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
            || identity(p, c.bucket, &c.graph, &c.projection, &c.ln2, c.dag)? != expected
            || c.graph.publication() != Some(expected.0)
        {
            return Err("unapproved bucket publication");
        }
        let softmax = p.verifier_component(c.bucket, &c.graph)?;
        softmax.check(&c.graph)?;
        let projection = projection::Component::new(
            c.bucket,
            u64::from(p.config(c.bucket)?.normalization_tolerance),
            p.attention_value_config(c.bucket)?,
            p.output_precision,
            p.output_weights.clone(),
            p.output_bias.clone(),
            softmax.score.value_backend(),
        )?;
        projection.check_static(&c.projection)?;
        if p.bind_ln2_dag(
            c.bucket,
            softmax.output_projection_dag(
                &c.graph,
                p.attention_value_config(c.bucket)?,
                &projection.op,
                projection.precision,
                &c.projection.weights,
                &c.projection.bias,
                p.ln2_precision,
                &c.ln2,
            )?,
        )? != (c.dag, c.residual_node)
        {
            return Err("projection dag mismatch");
        }
        let residual = super::residual::Residual::new(c.bucket, &projection.op)?;
        let mut ln2 = super::ln2::Component::new(
            p.ln2_gamma.clone(),
            p.ln2_beta.clone(),
            c.bucket,
            residual.output_fraction,
            p.ln2_precision,
            p.security,
            p.pow,
            &p.resources,
        )?;
        ln2.approve(
            p.ln2_gamma.clone(),
            p.ln2_beta.clone(),
            p.security,
            p.pow,
            &p.resources,
            c.ln2.dag_id(),
        )?;
        Ok(Self {
            bucket: c.bucket,
            softmax,
            attention: AttentionValue::new(p.attention_value_config(c.bucket)?)?,
            projection,
            residual,
            ln2,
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
            || identity(
                &self.parameters,
                self.bucket,
                &c.graph,
                &c.projection,
                &c.ln2,
                c.dag,
            )? != c.identity
            || self.parameters.bind_ln2_dag(
                self.bucket,
                self.softmax.output_projection_dag(
                    &c.graph,
                    self.parameters.attention_value_config(self.bucket)?,
                    &self.projection.op,
                    self.projection.precision,
                    &c.projection.weights,
                    &c.projection.bias,
                    self.parameters.ln2_precision,
                    &c.ln2,
                )?,
            )? != (c.dag, c.residual_node)
            || c.graph.publication() != Some(c.identity.0)
        {
            return Err("request bucket mismatch");
        }
        Ok(())
    }
}
fn request_binding(input: &Input, output: &Output, c: &Commitments) -> Vec<u8> {
    let mut h = Sha256::new();
    h.update(b"gpt2-block-ln2-request-v1");
    h.update(c.identity.0);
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
    h.finalize().to_vec()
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
        let projection = self.projection.commit()?;
        let ln2 = self.ln2.commit()?;
        let (dag, residual_node) = self.parameters.bind_ln2_dag(
            self.bucket,
            self.softmax.output_projection_dag(
                &graph,
                self.parameters.attention_value_config(self.bucket)?,
                &self.projection.op,
                self.projection.precision,
                &projection.weights,
                &projection.bias,
                self.parameters.ln2_precision,
                &ln2,
            )?,
        )?;
        let id = identity(
            &self.parameters,
            self.bucket,
            &graph,
            &projection,
            &ln2,
            dag,
        )?;
        graph.set_publication(id.0);
        Ok(Commitments {
            bucket: self.bucket,
            graph,
            projection,
            ln2,
            residual_node,
            dag,
            identity: id,
        })
    }
    fn request_key(&self, input: &Input, c: &Commitments) -> Result<RequestKey, Self::Error> {
        self.check_request(input, c)?;
        self.softmax.check(&c.graph)?;
        let padded = soft::pad_input(input, self.softmax.node.config().tokens)?;
        let mut key = self.softmax.score.request_fields(&padded, &c.graph.score)?;
        key.dag = c.dag;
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
        let values = score.value_native(self.bucket)?;
        let probabilities = output.0;
        let av_start = std::time::Instant::now();
        let result = self
            .attention
            .compute(&probabilities, &values, input.0.len())?;
        self.softmax.record("attention_value_inference", av_start);
        let projection_start = std::time::Instant::now();
        let projected = self.projection.compute(&result, input.0.len())?;
        self.softmax
            .record("output_projection_inference", projection_start);
        let residual_start = std::time::Instant::now();
        let residual_output = self.residual.compute(input, &projected)?;
        self.softmax.record("residual_inference", residual_start);
        let ln2_start = std::time::Instant::now();
        let reciprocal = self.parameters.reciprocal_config()?;
        let (ln2_output, ln2) = if let Some(cfg) = reciprocal {
            let (out, w) = self
                .ln2
                .compute_reciprocal(cfg, &residual_output, input.0.len())?;
            (out, Ln2Witness::Reciprocal(w))
        } else {
            match self.parameters.fused_config(self.bucket)? {
                None => {
                    let (out, w) = self.ln2.compute(&residual_output, input.0.len(), &c.ln2)?;
                    (out, Ln2Witness::Baseline(w))
                }
                Some(cfg) => {
                    let (out, w) = self
                        .ln2
                        .compute_fused(cfg, &residual_output, input.0.len())?;
                    (out, Ln2Witness::Fused(w))
                }
            }
        };
        self.softmax.record("ln2_inference", ln2_start);
        let inner = soft::Witness {
            score_output,
            score,
            softmax,
        };
        Ok((
            Output(ln2_output),
            Witness {
                inner,
                probabilities,
                values,
                context: result,
                projected,
                residual_output,
                ln2,
            },
        ))
    }
    fn prove_witness(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, Self::Error> {
        self.check_request(input, c)?;
        let (expected, w) = execution.values();
        let bind = request_binding(input, expected, c);
        let backend = self.softmax.score.value_backend();
        let ln2_start = std::time::Instant::now();
        let (ln2, fused_ln2, reciprocal_ln2, residual_claim) = match (
            self.parameters.reciprocal_config()?,
            self.parameters.fused_config(self.bucket)?,
            &w.ln2,
        ) {
            (Some(cfg), None, Ln2Witness::Reciprocal(witness)) => {
                let (proof, claim) = self.ln2.prove_reciprocal(
                    cfg,
                    &c.ln2,
                    &w.residual_output,
                    &expected.0,
                    input.0.len(),
                    witness,
                    &bind,
                    c.residual_node,
                )?;
                (None, None, Some(proof), claim)
            }
            (None, None, Ln2Witness::Baseline(witness)) => {
                let (proof, claim) = self.ln2.prove_linked(
                    &c.ln2,
                    &w.residual_output,
                    &expected.0,
                    input.0.len(),
                    witness,
                    &bind,
                    c.residual_node,
                )?;
                (Some(proof), None, None, claim)
            }
            (None, Some(cfg), Ln2Witness::Fused(witness)) => {
                let (proof, claim) = self.ln2.prove_fused(
                    cfg,
                    &c.ln2,
                    &w.residual_output,
                    &expected.0,
                    input.0.len(),
                    witness,
                    &bind,
                    c.residual_node,
                )?;
                (None, Some(proof), None, claim)
            }
            _ => return Err("ln2 witness configuration"),
        };
        self.softmax.record("ln2_prove", ln2_start);
        let t = std::time::Instant::now();
        let (projection, context_claim) = self.projection.prove(
            &c.projection,
            &w.context,
            &w.projected,
            &self.residual,
            input,
            &w.residual_output,
            input.0.len(),
            &bind,
            Some(&residual_claim),
        )?;
        self.softmax.record("output_projection_prove", t);
        let av_start = std::time::Instant::now();
        let (attention, claims) = self.attention.prove_tensor_virtual_output(
            backend,
            backend,
            &w.probabilities,
            &w.values,
            &w.context,
            input.0.len(),
            &bind,
            &context_claim,
        )?;
        self.softmax.record("attention_value_prove", av_start);
        let v_claims = [claims.value, claims.value_range];
        let inner = self.softmax.prove_relation_virtual_with_v(
            input,
            &c.graph,
            &Output(w.probabilities.clone()),
            &w.inner,
            &v_claims,
            &bind,
            &claims.probability,
        )?;
        Ok(Proof {
            bucket: self.bucket,
            length: input.0.len(),
            identity: c.identity.0,
            inner,
            attention: Some(attention),
            projection: Some(projection),
            ln2,
            fused_ln2,
            reciprocal_ln2,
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
        let bind = request_binding(&s.input, &s.output, c);
        let backend = self.softmax.score.value_backend();
        let ln2_start = std::time::Instant::now();
        let residual_claim = match (
            self.parameters.reciprocal_config()?,
            self.parameters.fused_config(self.bucket)?,
            &p.ln2,
            &p.fused_ln2,
            &p.reciprocal_ln2,
        ) {
            (Some(cfg), None, None, None, Some(proof)) => self.ln2.verify_reciprocal(
                cfg,
                &c.ln2,
                &s.output.0,
                s.input.0.len(),
                proof,
                &bind,
                c.residual_node,
            )?,
            (None, None, Some(proof), None, None) => self.ln2.verify_linked(
                &c.ln2,
                &s.output.0,
                s.input.0.len(),
                proof,
                &bind,
                c.residual_node,
            )?,
            (None, Some(cfg), None, Some(proof), None) => self.ln2.verify_fused(
                cfg,
                &c.ln2,
                &s.output.0,
                s.input.0.len(),
                proof,
                &bind,
                c.residual_node,
            )?,
            _ => return Err("ln2 proof configuration"),
        };
        self.softmax.record("ln2_verify", ln2_start);
        let t = std::time::Instant::now();
        let context_claim = self.projection.verify(
            &c.projection,
            &self.residual,
            &s.input,
            &s.output.0,
            s.input.0.len(),
            &bind,
            p.projection
                .as_ref()
                .ok_or("missing output projection proof")?,
            Some(&residual_claim),
        )?;
        self.softmax.record("output_projection_verify", t);
        let av_start = std::time::Instant::now();
        let claims = self.attention.verify_tensor_virtual_output(
            backend,
            backend,
            &bind,
            p.attention
                .as_ref()
                .ok_or("missing attention value proof")?,
            &context_claim,
        )?;
        self.softmax.record("attention_value_verify", av_start);
        let v_claims = [claims.value, claims.value_range];
        self.softmax.verify_relation_virtual_with_v(
            &s.input,
            &c.graph,
            &p.inner,
            &v_claims,
            &bind,
            &claims.probability,
        )
    }
}

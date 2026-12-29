//! Publication reuse, authenticated bucket loading and request identity.
use super::*;

impl Commitments {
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
            mlp: self.mlp.public(),
            gelu: self.gelu.public(),
            mlp_output: self.mlp_output.public(),
            gelu_node: self.gelu_node,
            shared_node: self.shared_node,
            rounded_node: self.rounded_node,
            residual_node: self.residual_node,
            dag: self.dag,
            identity: self.identity,
        }
    }
    pub fn to_public_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut bytes = b"zkie-independent-bucket-v10-unified-rescale".to_vec();
        bytes.extend(
            bincode::serialize(&(
                self.bucket,
                self.graph.encode_public()?,
                &self.projection.weights,
                &self.projection.bias,
                self.ln2.encode_public()?,
                &self.mlp.weights,
                &self.mlp.bias,
                &self.gelu.root,
                &self.mlp_output.weights,
                &self.mlp_output.bias,
                self.gelu_node.0 as u64,
                self.shared_node.0 as u64,
                self.rounded_node.0 as u64,
                self.residual_node.0 as u64,
                self.dag.0,
                self.identity.0,
            ))
            .map_err(|_| "bucket publication encoding")?,
        );
        Ok(bytes)
    }
}
impl Gpt2Block {
    /// Creates exactly one graph and backend, selected by request length.
    /// Build publication-scoped static groups once; requests only borrow views.
    pub(super) fn publication_scope(
        &self,
    ) -> Result<zkie_core::pcs::whir::deferred::PublicationScope, &'static str> {
        let mut cache = self
            .publication_pcs
            .lock()
            .map_err(|_| "publication resources")?;
        if cache.is_none() {
            let binding = bincode::serialize(&(
                b"model-static-pcs-v2",
                crate::model::publication::definition(&self.parameters).0,
                self.bucket,
            ))
            .map_err(|_| "PCS static binding")?;
            let pcs = zkie_engine::pcs::PcsEngine::with_config(
                binding,
                self.parameters.resources.pcs_config(),
            )?;
            {
                let _scope = pcs.enter();
                self.ln1.collect_static()?;
                self.ln2.inner.collect_static()?;
                self.frontend().score.qkv.collect_static()?;
                self.frontend().collect_static()?;
                self.projection.collect_static()?;
                self.mlp.collect_static()?;
                self.mlp_output.collect_static()?;
                self.gelu.collect_static()?;
                pcs.seal_registered()?;
            }
            #[cfg(feature = "research-test-hooks")]
            for group in pcs.manifest()? {
                eprintln!(
                    "pcs_static_global_group={} members={} shapes={:?}",
                    group.group.event,
                    group.group.members.len(),
                    group.group.root.shapes()
                );
            }
            *cache = Some(pcs);
        }
        Ok(zkie_core::pcs::whir::deferred::PublicationScope::enter(
            cache.as_ref().ok_or("publication resources")?.clone(),
        ))
    }
    pub fn read_public_commitments(
        &self,
        bytes: &[u8],
        expected: BucketCommitment,
    ) -> Result<Commitments, &'static str> {
        use bincode::Options;
        let data = bytes
            .strip_prefix(b"zkie-independent-bucket-v10-unified-rescale")
            .ok_or("bucket publication version")?;
        let (
            bucket,
            encoded,
            weights,
            bias,
            ln2_bytes,
            mlp_weights,
            mlp_bias,
            gelu_root,
            mlp_output_weights,
            mlp_output_bias,
            gelu_node,
            shared_node,
            rounded_node,
            residual_node,
            dag,
            id,
        ): (
            usize,
            Vec<u8>,
            Vec<zkie_core::pcs::whir::Commitment>,
            Vec<zkie_core::pcs::whir::Commitment>,
            Vec<u8>,
            Vec<zkie_core::pcs::whir::Commitment>,
            Vec<zkie_core::pcs::whir::Commitment>,
            zkie_core::pcs::whir::Commitment,
            Vec<zkie_core::pcs::whir::Commitment>,
            Vec<zkie_core::pcs::whir::Commitment>,
            u64,
            u64,
            u64,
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
        let graph = self.frontend().decode_public(&encoded)?;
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
        let mlp = crate::model::linear::Commitments {
            weights: mlp_weights,
            bias: mlp_bias,
            weight_data: None,
            bias_data: None,
        };
        let mlp_output = crate::model::linear::Commitments {
            weights: mlp_output_weights,
            bias: mlp_output_bias,
            weight_data: None,
            bias_data: None,
        };
        let shared_node =
            zkie_graph::NodeId(usize::try_from(shared_node).map_err(|_| "shared node")?);
        let rounded_node =
            zkie_graph::NodeId(usize::try_from(rounded_node).map_err(|_| "rounded node")?);
        let gelu_node = zkie_graph::NodeId(usize::try_from(gelu_node).map_err(|_| "GELU node")?);
        let gelu = crate::model::gelu::Commitments {
            root: gelu_root,
            data: None,
        };
        if self.parameters.bind_ln2_dag(
            bucket,
            self.frontend().output_projection_dag(
                &graph,
                self.parameters.attention_value_config(bucket)?,
                &self.projection.op,
                self.projection.precision,
                &projection.weights,
                &projection.bias,
                self.parameters.ln2_precision,
                self.parameters.shared_rescale_rounding,
                &ln2,
                crate::graph::linear::Instance {
                    output_rounding: self.parameters.output_rescale_rounding,
                    output_range_strategy: self.parameters.output_range_strategy,
                    op: &self.mlp.op,
                    weights: &mlp.weights,
                    bias: &mlp.bias,
                    activation: (self.parameters.gelu_precision, &gelu.root),
                    projection: Some((&self.mlp_output.op, &mlp_output.weights, &mlp_output.bias)),
                },
            )?,
        )? != (dag, residual_node, gelu_node, shared_node, rounded_node)
            || identity(
                &self.parameters,
                bucket,
                &graph,
                &projection,
                &ln2,
                &mlp,
                &gelu,
                &mlp_output,
                dag,
            )? != expected
            || graph.publication() != Some(id)
        {
            return Err("bucket publication identity");
        }
        Ok(Commitments {
            bucket,
            graph,
            projection,
            ln2,
            mlp,
            gelu,
            mlp_output,
            gelu_node,
            shared_node,
            rounded_node,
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
            || identity(
                p,
                c.bucket,
                &c.graph,
                &c.projection,
                &c.ln2,
                &c.mlp,
                &c.gelu,
                &c.mlp_output,
                c.dag,
            )? != expected
            || c.graph.publication() != Some(expected.0)
        {
            return Err("unapproved bucket publication");
        }
        let mut model = Self::new(p, c.bucket)?;
        let rebuilt = model.commit()?;
        if rebuilt.identity != expected
            || identity(
                p,
                c.bucket,
                &c.graph,
                &c.projection,
                &c.ln2,
                &c.mlp,
                &c.gelu,
                &c.mlp_output,
                c.dag,
            )? != expected
            || c.graph.publication() != Some(expected.0)
        {
            return Err("unapproved bucket publication");
        }
        model.qkv.approve_identity(c.graph.qkv_dag_id());
        model.score.approve_identity(c.graph.score_dag_id());
        model.softmax.approve_identity(c.graph.dag_id());
        model.ln2.inner.approve_identity(c.ln2.dag_id());
        model.approved = Some(expected);
        Ok(model)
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
    pub(super) fn check_request(&self, input: &Input, c: &Commitments) -> Result<(), &'static str> {
        if bucket_set()?.select(input.0.len())? != self.bucket
            || c.bucket != self.bucket
            || identity(
                &self.parameters,
                self.bucket,
                &c.graph,
                &c.projection,
                &c.ln2,
                &c.mlp,
                &c.gelu,
                &c.mlp_output,
                c.dag,
            )? != c.identity
            || self.parameters.bind_ln2_dag(
                self.bucket,
                self.frontend().output_projection_dag(
                    &c.graph,
                    self.parameters.attention_value_config(self.bucket)?,
                    &self.projection.op,
                    self.projection.precision,
                    &c.projection.weights,
                    &c.projection.bias,
                    self.parameters.ln2_precision,
                    self.parameters.shared_rescale_rounding,
                    &c.ln2,
                    crate::graph::linear::Instance {
                        output_rounding: self.parameters.output_rescale_rounding,
                        output_range_strategy: self.parameters.output_range_strategy,
                        op: &self.mlp.op,
                        weights: &c.mlp.weights,
                        bias: &c.mlp.bias,
                        activation: (self.parameters.gelu_precision, &c.gelu.root),
                        projection: Some((
                            &self.mlp_output.op,
                            &c.mlp_output.weights,
                            &c.mlp_output.bias,
                        )),
                    },
                )?,
            )? != (
                c.dag,
                c.residual_node,
                c.gelu_node,
                c.shared_node,
                c.rounded_node,
            )
            || c.graph.publication() != Some(c.identity.0)
        {
            return Err("request bucket mismatch");
        }
        Ok(())
    }
}
pub(super) fn request_binding(input: &Input, output: &Output, c: &Commitments) -> Vec<u8> {
    let mut h = Sha256::new();
    h.update(b"gpt2-block-unified-rescale-request-v2");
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

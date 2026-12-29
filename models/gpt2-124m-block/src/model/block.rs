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
        _bucket: usize,
        original: (
            zkie_graph::numeric::contract::ProofDagId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
        ),
    ) -> Result<
        (
            zkie_graph::numeric::contract::ProofDagId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
        ),
        &'static str,
    > {
        let mut bound = original;
        let mut digest = Sha256::new();
        digest.update(b"zkie-pcs-engine-logup-gkr-v4");
        digest
            .update(bincode::serialize(&self.resources.pcs_config()).expect("PCS grouping config"));
        digest.update(bound.0 .0);
        bound.0 .0 = digest.finalize().into();
        Ok(bound)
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
        component.score.set_operand_bits(self.score_operand_bits)?;
        component
            .score
            .set_range_strategy(self.operand_range_strategy)?;
        component.score.enable_virtual_ln_inputs()?;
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
        component.score.set_operand_bits(self.score_operand_bits)?;
        component
            .score
            .set_range_strategy(self.operand_range_strategy)?;
        component.score.enable_virtual_ln_inputs()?;
        Ok(component)
    }
}

/// Published integer interface, distinct from observed sample magnitudes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoContract {
    pub tokens: usize,
    pub features: usize,
    pub input_fraction_bits: u8,
    pub output_fraction_bits: u8,
    pub input_min: i64,
    pub input_max: i64,
    pub output_min: i64,
    pub output_max: i64,
}
impl IoContract {
    pub fn guarantees_same_input_range(&self) -> bool {
        self.output_fraction_bits == self.input_fraction_bits
            && self.output_min >= self.input_min
            && self.output_max <= self.input_max
    }
}
pub struct Gpt2Block {
    publication_pcs: std::sync::Mutex<Option<std::sync::Arc<zkie_engine::pcs::PcsEngine>>>,
    bucket: usize,
    timings: std::sync::Mutex<Vec<(&'static str, u128)>>,
    ln1: super::layer_norm::LayerNormComponent,
    qkv: super::qkv::State,
    score: super::attention_score::State,
    softmax: soft::State,
    attention: AttentionValue,
    projection: projection::Component,
    residual: super::residual::Residual,
    ln2: super::ln2::Component,
    mlp: super::mlp::Component,
    gelu: super::gelu::Component,
    mlp_output: super::mlp::Component,
    block_output: super::block_output::Component,
    parameters: ModelParameters,
    approved: Option<BucketCommitment>,
}
pub struct Commitments {
    bucket: usize,
    graph: soft::Commitments,
    projection: projection::Commitments,
    ln2: super::layer_norm::Commitments,
    mlp: super::linear::Commitments,
    gelu: super::gelu::Commitments,
    mlp_output: super::linear::Commitments,
    gelu_node: zkie_graph::NodeId,
    shared_node: zkie_graph::NodeId,
    rounded_node: zkie_graph::NodeId,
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
pub struct Witness {
    inner: soft::Witness,
    probabilities: Vec<i64>,
    values: Vec<i64>,
    context: Vec<i64>,
    projected: Vec<i64>,
    residual_output: Vec<i64>,
    ln2: super::ln2::Witness,
    gelu: super::gelu::Witness,
    gelu_raw: Vec<Vec<i64>>,
    block_output: super::block_output::Witness,
}

#[cfg(feature = "research-test-hooks")]
impl Witness {
    pub fn research_stages(&self, valid: usize) -> Vec<(&'static str, Vec<i64>)> {
        let mask = |mut v: Vec<i64>, features: usize| {
            v[valid * features..].fill(0);
            v
        };
        let mut fc = vec![0; self.gelu_raw.len() * 3072];
        for (chunk, trace) in self.gelu.traces.iter().enumerate() {
            for row in 0..valid {
                fc[row * 3072 + chunk * 1024..row * 3072 + (chunk + 1) * 1024]
                    .copy_from_slice(&trace.research_input()[row * 1024..(row + 1) * 1024]);
            }
        }
        let (ln1, qkv) = self.inner.score.research_upstream();
        let tokens = self.ln2.input.0.len();
        let head_mask = |mut v: Vec<i64>, width: usize| {
            for head in 0..12 {
                v[(head * tokens + valid) * width..(head + 1) * tokens * width].fill(0);
            }
            v
        };
        vec![
            ("ln1", mask(ln1, 768)),
            ("qkv", mask(qkv, 2304)),
            ("score", {
                let mut score = head_mask(self.inner.score_output.0.clone(), tokens);
                for h in 0..12 {
                    for row in 0..valid {
                        score[(h * tokens + row) * tokens + valid..(h * tokens + row + 1) * tokens]
                            .fill(0);
                    }
                }
                score
            }),
            ("probability", self.probabilities.clone()),
            ("context", head_mask(self.context.clone(), 64)),
            ("residual", mask(self.residual_output.clone(), 768)),
            (
                "shared-q12",
                mask(self.ln2.input.0.iter().flatten().copied().collect(), 768),
            ),
            (
                "ln2-q12",
                mask(self.ln2.output.0.iter().flatten().copied().collect(), 768),
            ),
            ("fc-q24", fc),
            (
                "projection-q26",
                mask(self.block_output.projected.clone(), 768),
            ),
            ("mlp-q12", mask(self.block_output.rounded.clone(), 768)),
        ]
    }
    pub fn research_gelu_output(&self, valid: usize) -> Vec<i64> {
        self.gelu_raw
            .iter()
            .enumerate()
            .flat_map(|(i, row)| row.iter().map(move |&v| if i < valid { v } else { 0 }))
            .collect()
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    #[serde(with = "zkie_engine::pcs::manifest_archive")]
    pcs_manifest: Vec<zkie_engine::pcs::ManifestGroup>,
    pcs_batches: Vec<zkie_engine::pcs::BatchProof>,
    bucket: usize,
    length: usize,
    identity: [u8; 32],
    inner: soft::Proof,
    attention: Option<value_proof::Proof>,
    projection: Option<projection::Proof>,
    ln2: Option<super::ln2::Proof>,
    mlp: Option<super::mlp::Proof>,
    gelu: Option<super::gelu::Proof>,
    mlp_output: Option<super::mlp::Proof>,
    block_output: Option<super::block_output::Proof>,
}
impl Proof {
    // v39 changes only archive manifest metadata; canonical serde remains unchanged.
    const WIRE_PREFIX: &'static [u8] = b"zkie-independent-proof-v39-manifest-dictionary";
    #[cfg(feature = "research-test-hooks")]
    const LEGACY_WIRE_PREFIX: &'static [u8] = b"zkie-independent-proof-v32-pcs-logup-gkr";

    /// Historical v38 transport only, isolated from the production v39 reader.
    #[cfg(feature = "research-test-hooks")]
    pub fn research_from_v38_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let payload = bytes
            .strip_prefix(b"zkie-independent-proof-v38-configured-range-strategies")
            .ok_or("v38 archive version")?;
        zkie_engine::pcs::manifest_archive::canonical(|| {
            zkie_core::pcs::whir::deferred::with_current_opening_decoding(|| {
                zkie_core::pcs::whir::layout::decode(payload)
            })
        })
    }

    /// Explicit archived-v34 reader; never a production decoder fallback.
    #[cfg(feature = "research-test-hooks")]
    pub fn research_from_v34_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let payload = bytes
            .strip_prefix(b"zkie-independent-proof-v34-isolated-opening-format")
            .ok_or("v34 archive version")?;
        zkie_core::pcs::whir::layout::canonical(|| {
            zkie_core::pcs::whir::deferred::with_current_opening_decoding(|| {
                bincode::DefaultOptions::new()
                    .with_fixint_encoding()
                    .with_limit(8 * 1024 * 1024 * 1024)
                    .reject_trailing_bytes()
                    .deserialize(payload)
                    .map_err(|_| "v34 archive decoding")
            })
        })
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_from_legacy_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let payload = bytes
            .strip_prefix(Self::LEGACY_WIRE_PREFIX)
            .ok_or("legacy proof version")?;
        zkie_core::pcs::whir::deferred::with_legacy_opening_decoding(|| {
            bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(8 * 1024 * 1024 * 1024)
                .reject_trailing_bytes()
                .deserialize(payload)
                .map_err(|_| "legacy proof decoding")
        })
    }
    /// Disjoint fixed-bincode categories; opaque Graph blobs are decoded by Graph.
    #[cfg(feature = "research-test-hooks")]
    pub fn research_serialization_sizes(
        &self,
        legacy: bool,
    ) -> Result<zkie_core::serialization_audit::Sizes, &'static str> {
        self.research_serialization_sizes_mode(legacy, !legacy)
    }
    #[cfg(feature = "research-test-hooks")]
    fn research_serialization_sizes_mode(
        &self,
        legacy: bool,
        metadata: bool,
    ) -> Result<zkie_core::serialization_audit::Sizes, &'static str> {
        use zkie_core::serialization_audit::{measure, with_legacy_receipts};
        let run = || {
            with_legacy_receipts(legacy, || {
                let decode = |bytes: &[u8]| Self::research_graph_sizes(bytes, legacy);
                let mut sizes = if legacy {
                    measure(self, Some(&decode)).map_err(|_| "model byte accounting")?
                } else {
                    let (mut sizes, layouts) = zkie_core::pcs::whir::layout::collect(|| {
                        measure(self, Some(&decode)).map_err(|_| "model byte accounting")
                    })?;
                    sizes.other += bincode::serialized_size(&layouts)
                        .map_err(|_| "dictionary accounting")?
                        + 8;
                    sizes
                };
                sizes.other += if legacy {
                    Self::LEGACY_WIRE_PREFIX.len()
                } else if metadata {
                    Self::WIRE_PREFIX.len()
                } else {
                    b"zkie-independent-proof-v38-configured-range-strategies".len()
                } as u64;
                Ok(sizes)
            })
        };
        if metadata {
            zkie_core::pcs::whir::commitment_archive::scoped(|| {
                zkie_engine::pcs::manifest_archive::scoped(run)
            })
        } else {
            zkie_core::pcs::whir::commitment_archive::canonical(|| {
                zkie_engine::pcs::manifest_archive::canonical(run)
            })
        }
    }
    #[cfg(feature = "research-test-hooks")]
    fn research_graph_sizes(
        bytes: &[u8],
        legacy: bool,
    ) -> Option<zkie_core::serialization_audit::Sizes> {
        if bytes.len() < 12 {
            return None;
        }
        let version = u32::from_le_bytes(bytes[..4].try_into().ok()?);
        type GraphProof = zkie_graph::plan::runtime::Proof;
        if legacy && (1..=10).contains(&version) {
            GraphProof::research_from_legacy_bytes(bytes)
                .ok()?
                .research_legacy_serialization_sizes()
                .ok()
        } else if !legacy && version == GraphProof::ARCHIVE_VERSION {
            GraphProof::archive_serialization_sizes(bytes).ok()
        } else if !legacy && version == GraphProof::WIRE_VERSION {
            GraphProof::from_bytes(bytes)
                .ok()?
                .serialization_sizes()
                .ok()
        } else {
            None
        }
    }

    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_residual2_skip(&mut self) {
        if let Some(p) = &mut self.block_output {
            p.wrong_skip();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_residual2_branch(&mut self) {
        if let Some(p) = &mut self.block_output {
            p.omit_branch();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_residual2_merge(&mut self) {
        if let Some(p) = &mut self.block_output {
            p.wrong_merge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_mlp_output(&mut self) {
        self.mlp_output = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_mlp_output_relation(&mut self) {
        if let Some(p) = &mut self.mlp_output {
            p.omit_relation();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_gelu_merge(&mut self) {
        if let Some(p) = &mut self.gelu {
            p.merges.pop();
        }
    }

    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_gelu_index(&mut self) {
        if let Some(p) = &mut self.gelu {
            p.chunks[0].research_wrong_index();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_gelu_rounding(&mut self) {
        if let Some(p) = &mut self.gelu {
            p.chunks[0].research_wrong_rounding();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_gelu(&mut self) {
        self.gelu = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_gelu_chunk(&mut self) {
        if let Some(p) = &mut self.gelu {
            p.chunks.pop();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_mlp(&mut self) {
        self.mlp = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_mlp_relation(&mut self) {
        if let Some(p) = &mut self.mlp {
            p.omit_relation();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_ln2(&mut self) {
        self.ln2 = None;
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
        let mut bytes = Self::WIRE_PREFIX.to_vec();
        bytes.extend(zkie_core::pcs::whir::commitment_archive::scoped(|| {
            zkie_engine::pcs::manifest_archive::scoped(|| {
                zkie_core::pcs::whir::layout::encode(self)
            })
        })?);
        Ok(bytes)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let payload = bytes
            .strip_prefix(Self::WIRE_PREFIX)
            .ok_or("bucket proof version")?;
        zkie_core::pcs::whir::deferred::with_current_opening_decoding(|| {
            zkie_core::pcs::whir::commitment_archive::scoped(|| {
                zkie_engine::pcs::manifest_archive::scoped(|| {
                    zkie_core::pcs::whir::layout::decode(payload)
                })
            })
        })
    }
}
impl Gpt2Block {
    pub fn io_contract(&self) -> IoContract {
        IoContract {
            tokens: self.bucket,
            features: crate::config::FEATURES,
            input_fraction_bits: self.residual.input_fraction,
            output_fraction_bits: self.block_output.config.target_fraction_bits,
            input_min: self.residual.input_min,
            input_max: self.residual.input_max,
            output_min: -self.block_output.bound,
            output_max: self.block_output.bound,
        }
    }
    fn frontend(&self) -> soft::View<'_> {
        let qkv = super::qkv::View::from_parts(&self.qkv, &self.ln1);
        let score = super::attention_score::View::from_parts(&self.score, qkv);
        soft::View::from_parts(&self.softmax, score)
    }

    /// Creates exactly one graph and backend, selected by request length.
    /// Build publication-scoped static groups once; requests only borrow views.
    fn publication_scope(
        &self,
    ) -> Result<zkie_core::pcs::whir::deferred::PublicationScope, &'static str> {
        let mut cache = self
            .publication_pcs
            .lock()
            .map_err(|_| "publication resources")?;
        if cache.is_none() {
            let binding = bincode::serialize(&(
                b"model-static-pcs-v2",
                super::publication::definition(&self.parameters).0,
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
        let residual = super::residual::Residual::new(bucket, &projection.op, p.ln1_precision)?;
        let ln2 = super::ln2::Component::new(
            p.ln2_gamma.clone(),
            p.ln2_beta.clone(),
            bucket,
            residual.output_fraction,
            p.ln2_precision,
            p.shared_rescale_rounding,
            p.security,
            p.pow,
            &p.resources,
        )?;
        let mlp = super::mlp::Component::new(
            bucket,
            p.ln2_precision,
            p.mlp_precision,
            p.mlp_weights.clone(),
            p.mlp_bias.clone(),
            &p.ln2_beta,
            softmax.score.value_backend(),
        )?;
        if p.gelu_precision.source_fraction_bits != p.mlp_precision.output_fraction_bits
            || i128::from(p.gelu_precision.input_abs_bound) < mlp.op.bounds().output_abs as i128
        {
            return Err("GELU upstream capacity");
        }
        let gelu = super::gelu::Component::new(
            bucket,
            p.mlp_bias.len(),
            1024,
            p.gelu_precision,
            p.gelu_table.clone(),
            mlp.padding_row(),
            softmax.score.value_backend(),
        )?;
        if p.mlp_output_precision.input_fraction_bits != p.gelu_precision.output_fraction_bits {
            return Err("MLP output input precision");
        }
        let mlp_output = super::mlp::Component::from_contract(
            bucket,
            p.mlp_output_precision,
            p.mlp_output_weights.clone(),
            p.mlp_output_bias.clone(),
            gelu.padding_row(),
            p.gelu_precision.output_abs_bound()?,
            10,
            "mlp-output-projection",
            softmax.score.value_backend(),
        )?;
        let block_output = super::block_output::Component::new(
            bucket,
            &mlp_output,
            p.ln2_precision.fx as u8,
            p.output_rescale_rounding,
            p.output_range_strategy,
            crate::config::input_min(p.ln2_precision),
            -crate::config::input_min(p.ln2_precision) - 1,
            softmax.score.value_backend(),
        )?;
        let soft::CausalSoftmaxComponent {
            state: softmax,
            score,
        } = softmax;
        let super::attention_score::AttentionScoreComponent { state: score, qkv } = score;
        let super::qkv::ProjectionComponent {
            state: qkv,
            ln: ln1,
        } = qkv;
        Ok(Self {
            publication_pcs: std::sync::Mutex::new(None),
            bucket,
            timings: std::sync::Mutex::new(Vec::new()),
            ln1,
            qkv,
            score,
            softmax,
            attention: AttentionValue::new(p.attention_value_config(bucket)?)?,
            projection,
            residual,
            ln2,
            mlp,
            gelu,
            mlp_output,
            block_output,
            parameters: p.clone(),
            approved: None,
        })
    }
    fn collect_dynamic(&self, input: &Input, w: &Witness, bind: &[u8]) -> Result<(), &'static str> {
        self.attention.collect_witnesses(
            self.frontend().score.value_backend(),
            &w.values,
            &bind,
        )?;
        self.ln1.collect_witnesses(w.inner.score.ln1_witness()?)?;
        self.block_output
            .collect_witnesses(&w.block_output, &bind)?;
        self.ln2.collect_witnesses(&w.ln2, &bind)?;
        self.gelu.collect_witnesses(&w.gelu, input.0.len(), &bind)?;
        self.frontend()
            .collect_witnesses(&w.inner, input.0.len(), &bind)?;
        Ok(())
    }
    /// Research-only grouping benchmark of the actual saved forward trace.
    #[cfg(feature = "research-test-hooks")]
    pub fn research_global_stacking(
        &self,
        input: &Input,
        output: &Output,
        w: &Witness,
        c: &Commitments,
        cap: usize,
    ) -> Result<(), &'static str> {
        use zkie_core::{pcs::whir::Scalar, OpeningVerifier};
        let bind = request_binding(input, output, c);
        let cfg = zkie_engine::pcs::PcsConfig {
            max_stacked_variables: cap,
        };
        let pcs = zkie_engine::pcs::PcsEngine::with_config(bind.clone(), cfg)?;
        let scope = pcs.enter();
        let start = std::time::Instant::now();
        self.collect_dynamic(input, w, &bind)?;
        let prepared = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        pcs.seal_registered()?;
        let commit = start.elapsed().as_secs_f64();
        let manifest = pcs.manifest()?;
        let mut statements = Vec::new();
        let start = std::time::Instant::now();
        for group in &manifest {
            for (id, rep) in &group.group.members {
                let b = self
                    .frontend()
                    .score
                    .value_backend()
                    .with_num_variables(rep.variables)
                    .map_err(|_| "benchmark domain")?;
                let (root, data) = pcs.registered_view(id)?;
                let point = vec![Scalar::new(3); rep.variables];
                let mut ctx = b.context();
                b.bind_commitment(&root, &mut ctx)
                    .map_err(|_| "benchmark root")?;
                let (proof, value) = b
                    .open(data, &point, &mut ctx)
                    .map_err(|_| "benchmark open")?;
                statements.push((b, root, point, value, proof));
            }
        }
        drop(scope);
        let (proofs, counts) = pcs.finish_prover()?;
        let opening = start.elapsed().as_secs_f64();
        let verifier = zkie_engine::pcs::PcsEngine::with_config(bind, cfg)?;
        verifier.install_manifest(&manifest)?;
        let scope = verifier.enter();
        for (b, root, point, value, proof) in statements {
            let mut ctx = b.context();
            b.bind_commitment(&root, &mut ctx)
                .map_err(|_| "benchmark bind")?;
            b.verify_opening(&root, &point, &value, &proof, &mut ctx)
                .map_err(|_| "benchmark verify")?;
        }
        drop(scope);
        verifier.finish_verifier(&proofs)?;
        eprintln!("global_component cap={cap} bucket={} prepared={prepared:.9} commit={commit:.9} opening={opening:.9} proof_bytes={} counts={counts:?}",self.bucket,bincode::serialized_size(&proofs).map_err(|_|"benchmark bytes")?);
        for g in manifest {
            eprintln!(
                "global_component_group={} members={:?} shapes={:?}",
                g.group.event,
                g.group
                    .members
                    .iter()
                    .map(|(id, r)| (&id.owner, id.part, r.variables))
                    .collect::<Vec<_>>(),
                g.group.root.shapes()
            );
        }
        Ok(())
    }
    pub fn bucket(&self) -> usize {
        self.bucket
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_mlp_output_contract(&self) -> (usize, usize, usize, i64, i128, i128) {
        let c = self.mlp_output.op.config();
        let b = self.mlp_output.op.bounds();
        (
            c.rows,
            c.input_features,
            c.output_features,
            c.input.max,
            b.accumulator_abs,
            b.output_abs,
        )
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
        self.frontend().actual_domains()
    }
    fn record(&self, name: &'static str, started: std::time::Instant) {
        self.timings
            .lock()
            .expect("block timings")
            .push((name, started.elapsed().as_nanos()));
    }
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        let mut result = self.timings.lock().expect("block timings").clone();
        result.extend(self.frontend().timings());
        result.extend(self.projection.timings());
        result.extend(self.ln2.timings());
        result.extend(self.block_output.timings());
        result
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
        let mlp = super::linear::Commitments {
            weights: mlp_weights,
            bias: mlp_bias,
            weight_data: None,
            bias_data: None,
        };
        let mlp_output = super::linear::Commitments {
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
        let gelu = super::gelu::Commitments {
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
    fn check_request(&self, input: &Input, c: &Commitments) -> Result<(), &'static str> {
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
fn request_binding(input: &Input, output: &Output, c: &Commitments) -> Vec<u8> {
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
impl Model for Gpt2Block {
    type Input = Input;
    type Output = Output;
    type Statement = Statement;
    type Witness = Witness;
    type Commitments = Commitments;
    type Proof = Proof;
    type Error = &'static str;
    fn commit(&self) -> Result<Commitments, Self::Error> {
        let _publication = self.publication_scope()?;
        let t = std::time::Instant::now();
        let table = self.frontend().prepare_exp_table()?;
        let mut graph = self.frontend().commit_reusing_exp_table(&table)?;
        self.record("commit_with_table", t);
        let projection = self.projection.commit()?;
        let ln2 = self.ln2.commit()?;
        let started = std::time::Instant::now();
        let mlp = self.mlp.commit()?;
        self.record("mlp_commit", started);
        let started = std::time::Instant::now();
        let gelu = self.gelu.commit()?;
        self.record("gelu_commit", started);
        let started = std::time::Instant::now();
        let mlp_output = self.mlp_output.commit()?;
        self.record("mlp_output_commit", started);
        let (dag, residual_node, gelu_node, shared_node, rounded_node) =
            self.parameters.bind_ln2_dag(
                self.bucket,
                self.frontend().output_projection_dag(
                    &graph,
                    self.parameters.attention_value_config(self.bucket)?,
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
                        projection: Some((
                            &self.mlp_output.op,
                            &mlp_output.weights,
                            &mlp_output.bias,
                        )),
                    },
                )?,
            )?;
        let id = identity(
            &self.parameters,
            self.bucket,
            &graph,
            &projection,
            &ln2,
            &mlp,
            &gelu,
            &mlp_output,
            dag,
        )?;
        graph.set_publication(id.0);
        Ok(Commitments {
            bucket: self.bucket,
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
            identity: id,
        })
    }
    fn request_key(&self, input: &Input, c: &Commitments) -> Result<RequestKey, Self::Error> {
        let _publication = self.publication_scope()?;
        self.check_request(input, c)?;
        self.frontend().check(&c.graph)?;
        let padded = soft::pad_input(input, self.frontend().node.config().tokens)?;
        let mut key = self
            .frontend()
            .score
            .request_fields(&padded, &c.graph.score)?;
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
        let _publication = self.publication_scope()?;
        self.check_request(input, c)?;
        self.frontend().check(&c.graph)?;
        let start = std::time::Instant::now();
        let padded = soft::pad_input(input, self.frontend().node.config().tokens)?;
        let (score_output, score) = self
            .frontend()
            .score
            .compute_component(&padded, &c.graph.score)?;
        let (output, softmax) = self.frontend().node.compute_with_length(
            &score_output.0,
            Tables {
                output: &self.frontend().output_table,
            },
            input.0.len(),
        )?;
        self.record("inference", start);
        let values = score.value_native(self.bucket)?;
        let probabilities = output.0;
        let av_start = std::time::Instant::now();
        let result = self
            .attention
            .compute(&probabilities, &values, input.0.len())?;
        self.record("attention_value_inference", av_start);
        let projection_start = std::time::Instant::now();
        let projected = self.projection.compute(&result, input.0.len())?;
        self.frontend()
            .record("output_projection_inference", projection_start);
        let residual_start = std::time::Instant::now();
        let residual_output = self.residual.compute(input, &projected)?;
        self.record("residual_inference", residual_start);
        let ln2_start = std::time::Instant::now();
        let (_ln2_output, ln2) = self.ln2.compute(&residual_output, input.0.len(), &c.ln2)?;
        self.record("ln2_inference", ln2_start);
        let started = std::time::Instant::now();
        let mlp_output = self.mlp.compute(&ln2.output.0, input.0.len())?;
        self.record("mlp_inference", started);
        let started = std::time::Instant::now();
        let raw_mlp = self.mlp.internal_output(&mlp_output, input.0.len())?;
        let (gelu_output, gelu) = self.gelu.compute(&raw_mlp, input.0.len())?;
        self.record("gelu_inference", started);
        let started = std::time::Instant::now();
        let gelu_raw = self
            .gelu
            .internal(&gelu_output, input.0.len())?
            .chunks_exact(self.parameters.mlp_bias.len())
            .map(|r| r.to_vec())
            .collect::<Vec<_>>();
        let projected_output = self.mlp_output.compute(&gelu_raw, input.0.len())?;
        self.record("mlp_output_inference", started);
        let started = std::time::Instant::now();
        let raw = self
            .mlp_output
            .internal_output(&projected_output, input.0.len())?;
        let (final_output, block_output) =
            self.block_output.compute(&ln2.input, raw, input.0.len())?;
        self.record("block_output_inference", started);
        let inner = soft::Witness {
            score_output,
            score,
            softmax,
        };
        Ok((
            Output(final_output),
            Witness {
                inner,
                probabilities,
                values,
                context: result,
                projected,
                residual_output,
                ln2,
                gelu,
                gelu_raw,
                block_output,
            },
        ))
    }
    fn prove_witness(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, Self::Error> {
        let _publication = self.publication_scope()?;
        self.check_request(input, c)?;
        let (expected, w) = execution.values();
        let bind = request_binding(input, expected, c);
        let pcs = execution
            .pcs_session_with_config(bind.clone(), self.parameters.resources.pcs_config())?;
        let pcs_scope = pcs.enter();
        let started = std::time::Instant::now();
        self.collect_dynamic(input, w, &bind)?;
        pcs.seal_registered()?;
        let pcs_manifest = pcs.manifest()?;
        self.record("global_witness_commit", started);
        let backend = self.frontend().score.value_backend();
        let started = std::time::Instant::now();
        let (block_output, projection_claims, skip_claims) = self.block_output.prove(
            &w.block_output,
            &w.ln2.input,
            &expected.0,
            input.0.len(),
            &bind,
            c.rounded_node,
        )?;
        self.record("block_output_prove", started);
        let started = std::time::Instant::now();
        let (mlp_output, gelu_claims) =
            self.mlp_output
                .prove_claims(&c.mlp_output, &w.gelu_raw, &projection_claims, &bind)?;

        self.record("mlp_output_prove", started);
        let started = std::time::Instant::now();
        let (gelu, mlp_claims) = self.gelu.prove_claims(
            &c.gelu,
            &w.gelu,
            &gelu_claims,
            input.0.len(),
            &bind,
            c.gelu_node,
        )?;
        self.record("gelu_prove", started);
        let started = std::time::Instant::now();
        let (mlp, ln2_claims) =
            self.mlp
                .prove_claims(&c.mlp, &w.ln2.output.0, &mlp_claims, &bind)?;
        self.record("mlp_prove", started);
        let ln2_start = std::time::Instant::now();
        let (ln2, residual_claim) = self.ln2.prove_claims_with_skip(
            &c.ln2,
            &w.residual_output,
            &ln2_claims,
            &w.ln2,
            &bind,
            c.residual_node,
            &skip_claims,
            c.shared_node,
        )?;
        self.record("ln2_prove", ln2_start);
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
        self.record("output_projection_prove", t);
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
        self.record("attention_value_prove", av_start);
        let v_claims = [claims.value, claims.value_range];
        let inner = self.frontend().prove_relation_virtual_with_v(
            input,
            &c.graph,
            &Output(w.probabilities.clone()),
            &w.inner,
            &v_claims,
            &bind,
            &claims.probability,
        )?;
        drop(pcs_scope);
        let pcs_started = std::time::Instant::now();
        let (pcs_batches, pcs_counts) = pcs.finish_prover()?;
        self.record("pcs_batch_prove", pcs_started);
        #[cfg(feature = "research-test-hooks")]
        eprintln!("pcs_engine_prove={pcs_counts:?}");
        #[cfg(not(feature = "research-test-hooks"))]
        let _ = pcs_counts;
        Ok(Proof {
            pcs_manifest,
            pcs_batches,
            bucket: self.bucket,
            length: input.0.len(),
            identity: c.identity.0,
            inner,
            attention: Some(attention),
            projection: Some(projection),
            ln2: Some(ln2),
            mlp: Some(mlp),
            gelu: Some(gelu),
            mlp_output: Some(mlp_output),
            block_output: Some(block_output),
        })
    }
    fn verify(&self, s: &Statement, c: &Commitments, p: &Proof) -> Result<(), Self::Error> {
        let _publication = self.publication_scope()?;
        self.check_request(&s.input, c)?;
        if self.approved != Some(c.identity)
            || p.identity != c.identity.0
            || p.bucket != self.bucket
            || p.length != s.input.0.len()
        {
            return Err("unapproved bucket proof");
        }
        let bind = request_binding(&s.input, &s.output, c);
        let pcs = zkie_engine::pcs::PcsEngine::with_config(
            bind.clone(),
            self.parameters.resources.pcs_config(),
        )?;
        pcs.install_manifest(&p.pcs_manifest)?;
        let pcs_scope = pcs.enter();
        let backend = self.frontend().score.value_backend();
        let started = std::time::Instant::now();
        let (projection_claims, skip_claims) = self.block_output.verify(
            p.block_output
                .as_ref()
                .ok_or("missing Block output proof")?,
            &s.output.0,
            s.input.0.len(),
            &bind,
            c.rounded_node,
        )?;
        self.record("block_output_verify", started);
        let started = std::time::Instant::now();
        let gelu_claims = self.mlp_output.verify_claims(
            &c.mlp_output,
            &projection_claims,
            &bind,
            p.mlp_output.as_ref().ok_or("missing MLP output proof")?,
        )?;

        self.record("mlp_output_verify", started);
        let started = std::time::Instant::now();
        let mlp_claims = self.gelu.verify_claims(
            &c.gelu,
            &gelu_claims,
            s.input.0.len(),
            &bind,
            p.gelu.as_ref().ok_or("missing GELU proof")?,
            c.gelu_node,
        )?;
        self.record("gelu_verify", started);
        let started = std::time::Instant::now();
        let ln2_claims = self.mlp.verify_claims(
            &c.mlp,
            &mlp_claims,
            &bind,
            p.mlp.as_ref().ok_or("missing MLP proof")?,
        )?;
        self.record("mlp_verify", started);
        let ln2_start = std::time::Instant::now();
        let residual_claim = self.ln2.verify_claims_with_skip(
            &c.ln2,
            &ln2_claims,
            p.ln2.as_ref().ok_or("missing ln2 proof")?,
            &bind,
            c.residual_node,
            &skip_claims,
            c.shared_node,
        )?;
        self.record("ln2_verify", ln2_start);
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
        self.record("output_projection_verify", t);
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
        self.record("attention_value_verify", av_start);
        let v_claims = [claims.value, claims.value_range];
        self.frontend().verify_relation_virtual_with_v(
            &s.input,
            &c.graph,
            &p.inner,
            &v_claims,
            &bind,
            &claims.probability,
        )?;
        drop(pcs_scope);
        let started = std::time::Instant::now();
        let counts = pcs.finish_verifier(&p.pcs_batches)?;
        self.record("pcs_batch_verify", started);
        #[cfg(feature = "research-test-hooks")]
        eprintln!("pcs_engine_verify={counts:?}");
        #[cfg(not(feature = "research-test-hooks"))]
        let _ = counts;
        Ok(())
    }
}

#[cfg(test)]
mod wire_format_tests {
    use super::*;

    // Serialization-only fixture: intentionally not a valid model proof.
    fn fixture() -> Proof {
        Proof {
            pcs_manifest: vec![],
            pcs_batches: vec![],
            bucket: 64,
            length: 60,
            identity: [0; 32],
            inner: bincode::deserialize(&[0u8; 3]).unwrap(),
            attention: None,
            projection: None,
            ln2: None,
            mlp: None,
            gelu: None,
            mlp_output: None,
            block_output: None,
        }
    }

    #[test]
    fn model_wire_round_trip_and_wrong_headers() {
        let bytes = fixture().to_bytes().unwrap();
        assert_eq!(
            Proof::from_bytes(&bytes).unwrap().to_bytes().unwrap(),
            bytes
        );
        for prefix in [
            b"zkie-independent-proof-v32-pcs-logup-gkr".as_slice(),
            b"zkie-independent-proof-v33-reconstructed-openings".as_slice(),
            b"zkie-independent-proof-v34-isolated-opening-format".as_slice(),
            b"zkie-independent-proof-v35-layout-dictionary".as_slice(),
            b"zkie-independent-proof-v37-chunk-ranges".as_slice(),
            b"zkie-independent-proof-v38-configured-range-strategies".as_slice(),
        ] {
            let mut wrong = prefix.to_vec();
            wrong.extend(bincode::serialize(&fixture()).unwrap());
            assert!(matches!(
                Proof::from_bytes(&wrong),
                Err("bucket proof version")
            ));
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert!(Proof::from_bytes(&trailing).is_err());
    }

    #[cfg(feature = "research-test-hooks")]
    #[test]
    #[ignore = "historical v34/v35 codec contract: run this preserved test at c1dca479; current v36 changes range proof schema"]
    fn saved_v34_layout_roundtrip() {
        for var in ["ZKIE_CENSUS_PROOF26", "ZKIE_CENSUS_PROOF30"] {
            let old = std::fs::read(std::env::var(var).unwrap()).unwrap();
            assert!(Proof::from_bytes(&old).is_err());
            let original = Proof::research_from_v34_bytes(&old).unwrap();
            let canonical = bincode::serialize(&original).unwrap();
            assert_eq!(
                canonical.as_slice(),
                &old[b"zkie-independent-proof-v34-isolated-opening-format".len()..]
            );
            let compact = original.to_bytes().unwrap();
            assert!(Proof::research_from_v34_bytes(&compact).is_err());
            let restored = Proof::from_bytes(&compact).unwrap();
            assert_eq!(bincode::serialize(&restored).unwrap(), canonical);
            assert_eq!(restored.to_bytes().unwrap(), compact);
            let sizes = restored.research_serialization_sizes(false).unwrap();
            assert_eq!(sizes.total(), compact.len() as u64);
            eprintln!(
                "archive_codec {var} old={} new={} sizes={}",
                old.len(),
                compact.len(),
                serde_json::to_string(&sizes).unwrap()
            );
        }
    }
    #[cfg(feature = "research-test-hooks")]
    #[test]
    fn model_v38_reader_is_explicit_and_current_reader_rejects_it() {
        let fixture = fixture();
        let mut old = b"zkie-independent-proof-v38-configured-range-strategies".to_vec();
        old.extend(zkie_core::pcs::whir::layout::encode(&fixture).unwrap());
        assert!(Proof::from_bytes(&old).is_err());
        let decoded = Proof::research_from_v38_bytes(&old).unwrap();
        assert_eq!(
            bincode::serialize(&decoded).unwrap(),
            bincode::serialize(&fixture).unwrap()
        );
        assert!(Proof::research_from_v38_bytes(&fixture.to_bytes().unwrap()).is_err());
        old.push(0);
        assert!(Proof::research_from_v38_bytes(&old).is_err());
    }

    #[cfg(feature = "research-test-hooks")]
    #[test]
    fn model_archive_entry_retains_v32_only_contract() {
        let mut old = b"zkie-independent-proof-v32-pcs-logup-gkr".to_vec();
        old.extend(bincode::serialize(&fixture()).unwrap());
        assert!(Proof::research_from_legacy_bytes(&old).is_ok());
        assert!(Proof::from_bytes(&old).is_err());
        assert!(Proof::research_from_legacy_bytes(&fixture().to_bytes().unwrap()).is_err());
        old.push(0);
        assert!(Proof::research_from_legacy_bytes(&old).is_err());
    }
}

#[cfg(all(test, feature = "research-test-hooks"))]
mod witness_census_tests;

#[cfg(all(test, feature = "research-test-hooks"))]
mod metadata_tests;

//! Unified GPT-2 Block entry point and single Model lifecycle interface.
//! Construction, publication, execution and transport remain private modules;
//! research helpers are compiled only under their existing explicit feature.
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

mod builder;
mod commitment;
mod compute;
mod prove;
mod publication;
#[cfg(feature = "research-test-hooks")]
mod research;
mod serialization;
mod types;
mod verify;

use publication::request_binding;
pub use types::{Commitments, Input, IoContract, Output, Proof, Statement, Witness};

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

    pub fn bucket(&self) -> usize {
        self.bucket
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
        self.commit_model()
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
        self.compute_model(input, c)
    }
    fn prove_witness(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, Self::Error> {
        self.prove_model(input, c, execution)
    }
    fn verify(&self, s: &Statement, c: &Commitments, p: &Proof) -> Result<(), Self::Error> {
        self.verify_model(s, c, p)
    }
}

#[cfg(test)]
mod wire_format_tests;

#[cfg(all(test, feature = "research-test-hooks"))]
mod witness_census_tests;

#[cfg(all(test, feature = "research-test-hooks"))]
mod metadata_tests;

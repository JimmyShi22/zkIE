#![allow(dead_code)]
//! Standalone Model adapters exist only in integration tests; production uses
//! one request-bound Block Model and calls component relations directly.
use std::ops::{Deref, DerefMut};
use zkie_core::pcs::whir::Parameters;
use zkie_engine::{
    execution::{context::RequestKey, resources::ExecutionResources},
    Model, ProvingInput,
};
use zkie_gpt2_124m_block::{
    config,
    model::{
        block,
        component_test_support::{
            attention_score as score, causal_softmax as soft, layer_norm as ln, qkv,
        },
    },
};
use zkie_graph::numeric::contract::ProofDagId;
pub struct Stage<T>(pub T);
impl<T> Deref for Stage<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}
impl<T> DerefMut for Stage<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}
pub type Gpt2LayerNorm = Stage<ln::LayerNormComponent>;
pub type Gpt2LnQkv = Stage<qkv::ProjectionComponent>;
pub type Gpt2AttentionScore = Stage<score::AttentionScoreComponent>;
pub type Gpt2CausalSoftmax = Stage<soft::CausalSoftmaxComponent>;
macro_rules! stage_model {
    ($stage:ty, $output:ty, $statement:ty, $witness:ty, $commitment:ty, $proof:ty, $mismatch:expr, $commit:ident, $request:ident, $compute:ident, $prove:ident, $verify:ident) => {
        impl Model for Stage<$stage> {
            type Input = block::Input;
            type Output = $output;
            type Statement = $statement;
            type Witness = $witness;
            type Commitments = $commitment;
            type Proof = $proof;
            type Error = &'static str;
            fn commit(&self) -> Result<Self::Commitments, Self::Error> {
                self.0.$commit()
            }
            fn request_key(
                &self,
                i: &Self::Input,
                c: &Self::Commitments,
            ) -> Result<RequestKey, Self::Error> {
                self.0.$request(i, c)
            }
            fn mismatched_context_error(&self) -> Option<Self::Error> {
                $mismatch
            }
            fn compute(
                &self,
                i: &Self::Input,
                c: &Self::Commitments,
            ) -> Result<(Self::Output, Self::Witness), Self::Error> {
                self.0.$compute(i, c)
            }
            fn prove_witness(
                &self,
                i: &Self::Input,
                c: &Self::Commitments,
                e: ProvingInput<'_, Self::Output, Self::Witness>,
            ) -> Result<Self::Proof, Self::Error> {
                self.0.$prove(i, c, e)
            }
            fn verify(
                &self,
                s: &Self::Statement,
                c: &Self::Commitments,
                p: &Self::Proof,
            ) -> Result<(), Self::Error> {
                self.0.$verify(s, c, p)
            }
        }
    };
}
stage_model!(
    ln::LayerNormComponent,
    ln::Output,
    ln::Statement,
    ln::Witness,
    ln::Commitments,
    ln::Proof,
    None,
    commit_static,
    request_key_for_test,
    compute_component,
    prove_witness_for_test,
    verify_for_test
);
stage_model!(
    qkv::ProjectionComponent,
    qkv::Output,
    qkv::Statement,
    qkv::Witness,
    qkv::Commitments,
    qkv::Proof,
    None,
    commit_static,
    request_fields,
    compute_component,
    prove_witness_for_test,
    verify_for_test
);
stage_model!(
    score::AttentionScoreComponent,
    score::Output,
    score::Statement,
    score::Witness,
    score::Commitments,
    score::Proof,
    None,
    commit_static,
    request_fields,
    compute_component,
    prove_witness_for_test,
    verify_for_test
);
stage_model!(
    soft::CausalSoftmaxComponent,
    block::Output,
    block::Statement,
    soft::Witness,
    soft::Commitments,
    soft::Proof,
    Some("mismatched request context"),
    commit_for_test,
    request_key_for_test,
    compute_for_test,
    prove_witness_for_test,
    verify_relation
);
impl Gpt2LayerNorm {
    pub fn new(
        g: Vec<i64>,
        b: Vec<i64>,
        p: Parameters,
        c: config::Config,
        t: usize,
    ) -> Result<Self, &'static str> {
        ln::LayerNormComponent::new(g, b, p, c, t).map(Self)
    }
    pub fn verifier(
        g: Vec<i64>,
        b: Vec<i64>,
        p: Parameters,
        c: config::Config,
        t: usize,
        d: ProofDagId,
    ) -> Result<Self, &'static str> {
        ln::LayerNormComponent::verifier(g, b, p, c, t, d).map(Self)
    }
}
impl Gpt2LnQkv {
    pub fn new_with_output_fraction(
        g: Vec<i64>,
        b: Vec<i64>,
        w: Vec<i64>,
        bias: Vec<i64>,
        t: usize,
        s: usize,
        p: usize,
        f: u8,
    ) -> Result<Self, &'static str> {
        qkv::ProjectionComponent::new_with_output_fraction(g, b, w, bias, t, s, p, f).map(Self)
    }
    pub fn verifier_with_output_fraction(
        g: Vec<i64>,
        b: Vec<i64>,
        w: Vec<i64>,
        bias: Vec<i64>,
        t: usize,
        s: usize,
        p: usize,
        d: ProofDagId,
        f: u8,
    ) -> Result<Self, &'static str> {
        qkv::ProjectionComponent::verifier_with_output_fraction(g, b, w, bias, t, s, p, d, f)
            .map(Self)
    }
}
impl Gpt2AttentionScore {
    pub fn new(
        g: Vec<i64>,
        b: Vec<i64>,
        w: Vec<i64>,
        bias: Vec<i64>,
        t: usize,
        s: usize,
        p: usize,
    ) -> Result<Self, &'static str> {
        score::AttentionScoreComponent::new(g, b, w, bias, t, s, p).map(Self)
    }
    pub fn verifier(
        g: Vec<i64>,
        b: Vec<i64>,
        w: Vec<i64>,
        bias: Vec<i64>,
        t: usize,
        s: usize,
        p: usize,
        q: ProofDagId,
        d: ProofDagId,
    ) -> Result<Self, &'static str> {
        score::AttentionScoreComponent::verifier(g, b, w, bias, t, s, p, q, d).map(Self)
    }
}
impl Gpt2CausalSoftmax {
    pub fn new(
        g: Vec<i64>,
        b: Vec<i64>,
        w: Vec<i64>,
        bias: Vec<i64>,
        t: usize,
        s: usize,
        p: usize,
        c: zkie_graph::node::op_node::causal_softmax::Config,
        table: Vec<i64>,
        r: &ExecutionResources,
    ) -> Result<Self, &'static str> {
        soft::CausalSoftmaxComponent::new(g, b, w, bias, t, s, p, c, table, r).map(Self)
    }
    pub fn verifier(
        g: Vec<i64>,
        b: Vec<i64>,
        w: Vec<i64>,
        bias: Vec<i64>,
        t: usize,
        s: usize,
        p: usize,
        c: zkie_graph::node::op_node::causal_softmax::Config,
        table: Vec<i64>,
        q: ProofDagId,
        sd: ProofDagId,
        d: ProofDagId,
        r: &ExecutionResources,
    ) -> Result<Self, &'static str> {
        soft::CausalSoftmaxComponent::verifier(g, b, w, bias, t, s, p, c, table, q, sd, d, r)
            .map(Self)
    }
}

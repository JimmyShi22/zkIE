//! Experimental reciprocal LN2 adapter. The Model must bind its identity,
//! authenticate static data and close its returned residual claim.
use super::{layer_norm, Claim, Component};
use std::collections::HashMap;
use zkie_core::pcs::whir::{Commitment, Scalar};
use zkie_graph::{
    node::op_node::layer_norm::{
        reciprocal_instance, reciprocal_tensor_commit,
        reciprocal_tensor_execute::{self, TensorTables},
        reciprocal_tensor_plan, reciprocal_tensor_proof,
        reciprocal_tensor_sources::Source,
        reciprocal_tensor_witness::{self, TensorWitness},
    },
    plan::{
        execution::{Phase, Program},
        runtime::{ComputeState, State},
    },
};
pub(crate) struct ReciprocalWitness {
    w: TensorWitness,
    tables: TensorTables,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct ReciprocalProof {
    roots: Vec<Commitment>,
    proof: reciprocal_tensor_proof::Proof,
    merge: zkie_engine::execution::claims::Reduction,
}
#[cfg(feature = "research-test-hooks")]
impl ReciprocalProof {
    pub(crate) fn research_omit_relation(&mut self) {
        self.proof.research_omit_relation();
    }
    pub(crate) fn research_omit_middle_merge(&mut self) {
        self.proof.research_omit_middle_merge();
    }
    pub(crate) fn research_omit_remainder_merge(&mut self) {
        self.proof.research_omit_remainder_merge();
    }
    pub(crate) fn research_omit_normalized_merge(&mut self) {
        self.proof.research_omit_normalized_merge();
    }
    pub(crate) fn research_omit_input_merge(&mut self) {
        self.proof.research_omit_input_merge();
    }
    pub(crate) fn research_omit_input_relation(&mut self) {
        self.proof.research_omit_input_relation();
    }
    pub(crate) fn research_wrong_root(&mut self) {
        if self.roots.len() > 1 {
            self.roots[0] = self.roots[1].clone();
        }
    }
    pub(crate) fn research_wrong_merge(&mut self) {
        self.merge = zkie_engine::execution::claims::Reduction::Direct;
    }
}
fn compute_drive(
    p: &Program<ComputeState, &'static str>,
    s: &mut ComputeState,
    phase: Phase,
) -> Result<(), &'static str> {
    zkie_engine::scheduler::serial::execute_program(p, phase, s)
        .map_err(|_| "reciprocal compute dispatch")
}
fn proof_drive<'a>(
    p: &Program<State<'a>, &'static str>,
    s: &mut State<'a>,
    phase: Phase,
) -> Result<(), &'static str> {
    zkie_engine::scheduler::serial::execute_program(p, phase, s)
        .map_err(|_| "reciprocal proof dispatch")
}
impl Component {
    fn reciprocal_plan(
        &self,
        cfg: reciprocal_instance::Config,
    ) -> Result<
        (
            reciprocal_instance::Frozen,
            reciprocal_tensor_plan::TensorPlan,
        ),
        &'static str,
    > {
        if cfg.features != 768
            || cfg.ports.x.fraction_bits != 51
            || cfg.ports.y.fraction_bits != self.config.fy as u8
            || !self.tokens.is_power_of_two()
        {
            return Err("reciprocal LN2 configuration");
        }
        let frozen = reciprocal_instance::Frozen::new(cfg)?;
        let plan = reciprocal_tensor_plan::build(&frozen, self.tokens.trailing_zeros() as u8, 8)?;
        Ok((frozen, plan))
    }
    pub(crate) fn compute_reciprocal(
        &self,
        cfg: reciprocal_instance::Config,
        residual: &[i64],
        valid: usize,
    ) -> Result<(Vec<i64>, ReciprocalWitness), &'static str> {
        let (frozen, plan) = self.reciprocal_plan(cfg)?;
        let (gamma, beta) = self.inner.affine_weights();
        let w =
            reciprocal_tensor_witness::compute(&frozen, residual, gamma, beta, self.tokens, valid)?;
        let tables =
            reciprocal_tensor_execute::compute(&plan, &w, residual, gamma, beta, compute_drive)?;
        Ok((w.output.clone(), ReciprocalWitness { w, tables }))
    }
    pub(crate) fn prove_reciprocal(
        &self,
        cfg: reciprocal_instance::Config,
        c: &layer_norm::Commitments,
        residual: &[i64],
        output: &[i64],
        valid: usize,
        w: &ReciprocalWitness,
        binding: &[u8],
        source_node: zkie_graph::NodeId,
    ) -> Result<(ReciprocalProof, Claim), &'static str> {
        let (frozen, plan) = self.reciprocal_plan(cfg)?;
        let b = self.inner.terminal_backend("x0")?;
        if output != w.w.output {
            return Err("reciprocal stale output");
        }
        let (gamma, beta) = self.inner.affine_weights();
        let mut static_data = HashMap::new();
        for k in 0..3 {
            for (source, name) in [
                (Source::Gamma(k), format!("gamma{k}")),
                (Source::Beta(k), format!("beta{k}")),
            ] {
                let (root, data) = c.static_terminal(&name)?;
                static_data.insert(
                    source,
                    (root.clone(), data.ok_or("reciprocal static data")?.clone()),
                );
            }
        }
        let committed = reciprocal_tensor_commit::prepare(
            &b,
            &plan,
            &frozen,
            &w.w,
            residual,
            gamma,
            beta,
            &static_data,
        )?;
        let claims = reciprocal_tensor_proof::public_output_claims(
            &b,
            &plan,
            &frozen,
            &committed.roots,
            binding,
            output,
            beta,
            valid,
        )?;
        let _scope = zkie_core::metrics::Scope::new("reciprocal-ln2");
        let (proof, input) = reciprocal_tensor_proof::prove(
            &b,
            &plan,
            &frozen,
            &w.w,
            &w.tables,
            residual,
            gamma,
            beta,
            &committed,
            binding,
            &claims,
            proof_drive,
        )?;
        let mut source_claims = Vec::new();
        for (k, claim) in input.into_iter().enumerate() {
            source_claims.push(self.lift(
                zkie_core::protocols::multipoint::Evaluation {
                    point: claim.point,
                    value: claim.value,
                },
                k,
            )?);
        }
        let mut table = vec![Scalar::new(0); self.tokens * 1024];
        for r in 0..self.tokens {
            for j in 0..768 {
                table[r * 1024 + j] = zkie_core::protocols::range::signed(residual[r * 768 + j]);
            }
        }
        let (claim, merge) = zkie_engine::execution::claims::prove(
            &self.source_backend()?,
            binding,
            Self::source_key(source_node),
            &source_claims,
            &table,
        )?;
        Ok((
            ReciprocalProof {
                roots: reciprocal_tensor_commit::ordered_roots(&plan, &committed.roots)?,
                proof,
                merge,
            },
            claim,
        ))
    }
    pub(crate) fn verify_reciprocal(
        &self,
        cfg: reciprocal_instance::Config,
        c: &layer_norm::Commitments,
        output: &[i64],
        valid: usize,
        proof: &ReciprocalProof,
        binding: &[u8],
        source_node: zkie_graph::NodeId,
    ) -> Result<Claim, &'static str> {
        let (frozen, plan) = self.reciprocal_plan(cfg)?;
        let b = self.inner.terminal_backend("x0")?;
        let roots = reciprocal_tensor_commit::map_roots(&plan, &proof.roots)?;
        let mut static_roots = HashMap::new();
        for k in 0..3 {
            for (source, name) in [
                (Source::Gamma(k), format!("gamma{k}")),
                (Source::Beta(k), format!("beta{k}")),
            ] {
                static_roots.insert(source, c.static_terminal(&name)?.0.clone());
            }
        }
        let (_, beta) = self.inner.affine_weights();
        let claims = reciprocal_tensor_proof::public_output_claims(
            &b, &plan, &frozen, &roots, binding, output, beta, valid,
        )?;
        let _scope = zkie_core::metrics::Scope::new("reciprocal-ln2");
        let input = reciprocal_tensor_proof::verify(
            &b,
            &plan,
            &frozen,
            &roots,
            &static_roots,
            binding,
            &claims,
            &proof.proof,
            proof_drive,
        )?;
        let mut source_claims = Vec::new();
        for (k, claim) in input.into_iter().enumerate() {
            source_claims.push(self.lift(
                zkie_core::protocols::multipoint::Evaluation {
                    point: claim.point,
                    value: claim.value,
                },
                k,
            )?);
        }
        zkie_engine::execution::claims::verify(
            &self.source_backend()?,
            binding,
            Self::source_key(source_node),
            &source_claims,
            &proof.merge,
        )
    }
}

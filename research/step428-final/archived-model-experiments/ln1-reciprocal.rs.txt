//! Experimental reciprocal instance of the shared tensor LayerNorm relation.
//! The Block binds the instance identity; public input evaluations close the
//! input claims returned by the generic tensor proof.
use super::{Commitments, Input, LayerNormComponent, Output, Proof};
use std::collections::{BTreeMap, HashMap};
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
    Claim,
};
type Evaluation = Claim<Vec<Scalar>, Scalar>;
pub(crate) struct ReciprocalWitness {
    w: TensorWitness,
    tables: TensorTables,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct ReciprocalWire {
    roots: Vec<Commitment>,
    proof: reciprocal_tensor_proof::Proof,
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
fn input_flat(input: &Input, tokens: usize) -> Result<Vec<i64>, &'static str> {
    if input.0.len() != tokens || input.0.iter().any(|r| r.len() != 768) {
        return Err("reciprocal LN1 input shape");
    }
    Ok(input.0.iter().flatten().copied().collect())
}
fn close_input(input: &[i64], tokens: usize, claims: &[Evaluation]) -> Result<(), &'static str> {
    if input.len() != tokens * 768 || claims.len() != 3 {
        return Err("reciprocal LN1 input claims");
    }
    for (k, c) in claims.iter().enumerate() {
        let actual = zkie_core::protocols::tensor::public::evaluate(&c.point, |i| {
            zkie_core::protocols::range::signed(input[(i / 256) * 768 + k * 256 + i % 256])
        })?;
        if actual != c.value {
            return Err("reciprocal LN1 input claim");
        }
    }
    Ok(())
}
impl LayerNormComponent {
    fn reciprocal_plan(
        &self,
        cfg: reciprocal_instance::Config,
        tokens: usize,
    ) -> Result<
        (
            reciprocal_instance::Frozen,
            reciprocal_tensor_plan::TensorPlan,
        ),
        &'static str,
    > {
        if cfg.features != 768
            || cfg.ports.x.fraction_bits != 12
            || cfg.ports.y.fraction_bits != 12
            || !tokens.is_power_of_two()
        {
            return Err("reciprocal LN1 config");
        }
        let f = reciprocal_instance::Frozen::new(cfg)?;
        let p = reciprocal_tensor_plan::build(&f, tokens.trailing_zeros() as u8, 8)?;
        Ok((f, p))
    }
    pub(crate) fn compute_reciprocal(
        &self,
        cfg: reciprocal_instance::Config,
        input: &Input,
        tokens: usize,
    ) -> Result<(Output, ReciprocalWitness), &'static str> {
        let (f, p) = self.reciprocal_plan(cfg, tokens)?;
        let x = input_flat(input, tokens)?;
        let w =
            reciprocal_tensor_witness::compute(&f, &x, &self.gamma, &self.beta, tokens, tokens)?;
        let tables =
            reciprocal_tensor_execute::compute(&p, &w, &x, &self.gamma, &self.beta, compute_drive)?;
        let output = Output(w.output.chunks_exact(768).map(|r| r.to_vec()).collect());
        Ok((output, ReciprocalWitness { w, tables }))
    }
    pub(crate) fn prove_reciprocal(
        &self,
        cfg: reciprocal_instance::Config,
        c: &Commitments,
        input: &Input,
        w: &ReciprocalWitness,
        binding: &[u8],
        claims: &[Vec<Evaluation>],
    ) -> Result<Proof, &'static str> {
        let tokens = input.0.len();
        let (f, p) = self.reciprocal_plan(cfg, tokens)?;
        let x = input_flat(input, tokens)?;
        let b = self.terminal_backend("x0")?;
        let mut statics = HashMap::new();
        for k in 0..3 {
            for (source, name) in [
                (Source::Gamma(k), format!("gamma{k}")),
                (Source::Beta(k), format!("beta{k}")),
            ] {
                let (root, data) = c.static_terminal(&name)?;
                statics.insert(
                    source,
                    (
                        root.clone(),
                        data.ok_or("reciprocal LN1 static data")?.clone(),
                    ),
                );
            }
        }
        let committed = reciprocal_tensor_commit::prepare(
            &b,
            &p,
            &f,
            &w.w,
            &x,
            &self.gamma,
            &self.beta,
            &statics,
        )?;
        let _scope = zkie_core::metrics::Scope::new("reciprocal-ln1");
        let (proof, input_claims) = reciprocal_tensor_proof::prove_grouped(
            &b,
            &p,
            &f,
            &w.w,
            &w.tables,
            &x,
            &self.gamma,
            &self.beta,
            &committed,
            binding,
            claims,
            proof_drive,
        )?;
        close_input(&x, tokens, &input_claims)?;
        let wire = ReciprocalWire {
            roots: reciprocal_tensor_commit::ordered_roots(&p, &committed.roots)?,
            proof,
        };
        let mut bytes = b"zkie-ln-reciprocal-graph-v1".to_vec();
        bytes.extend(bincode::serialize(&wire).map_err(|_| "reciprocal LN1 encoding")?);
        Ok(Proof {
            dag: c.dag.0,
            dynamic: BTreeMap::new(),
            ranges: Vec::new(),
            graphs: vec![bytes],
            virtual_graphs: None,
        })
    }
    pub(crate) fn verify_reciprocal(
        &self,
        cfg: reciprocal_instance::Config,
        c: &Commitments,
        input: &Input,
        proof: &Proof,
        binding: &[u8],
        claims: &[Vec<Evaluation>],
    ) -> Result<(), &'static str> {
        use bincode::Options;
        if proof.dag != c.dag.0
            || !proof.dynamic.is_empty()
            || !proof.ranges.is_empty()
            || proof.graphs.len() != 1
        {
            return Err("reciprocal LN1 proof shape");
        }
        let bytes = proof.graphs[0]
            .strip_prefix(b"zkie-ln-reciprocal-graph-v1")
            .ok_or("reciprocal LN1 version")?;
        let wire: ReciprocalWire = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(8 * 1024 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(bytes)
            .map_err(|_| "reciprocal LN1 decoding")?;
        let tokens = input.0.len();
        let (f, p) = self.reciprocal_plan(cfg, tokens)?;
        let x = input_flat(input, tokens)?;
        let b = self.terminal_backend("x0")?;
        let roots = reciprocal_tensor_commit::map_roots(&p, &wire.roots)?;
        let mut statics = HashMap::new();
        for k in 0..3 {
            for (source, name) in [
                (Source::Gamma(k), format!("gamma{k}")),
                (Source::Beta(k), format!("beta{k}")),
            ] {
                statics.insert(source, c.static_terminal(&name)?.0.clone());
            }
        }
        let _scope = zkie_core::metrics::Scope::new("reciprocal-ln1");
        let input_claims = reciprocal_tensor_proof::verify_grouped(
            &b,
            &p,
            &f,
            &roots,
            &statics,
            binding,
            claims,
            &wire.proof,
            proof_drive,
        )?;
        close_input(&x, tokens, &input_claims)
    }
}

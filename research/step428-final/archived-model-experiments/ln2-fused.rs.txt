//! Experimental fused LN2 component. The enclosing Model must bind the frozen
//! identity and close the returned residual claim against its upstream producer.
use super::{layer_norm, Claim, Component};
use std::collections::HashMap;
use zkie_core::pcs::whir::{Commitment, ProverData, Scalar};
use zkie_graph::{
    node::{
        data_node::claim_bridge,
        op_node::layer_norm::{fused_compute, fused_relation},
    },
    plan::{execution::Slot, runtime::Witness},
};

pub(crate) struct FusedWitness {
    tables: HashMap<Slot, Vec<Scalar>>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct FusedProof {
    input_roots: Vec<Commitment>,
    output_roots: Vec<Commitment>,
    row_roots: Vec<Commitment>,
    input_bridges: Vec<claim_bridge::Proof>,
    output_bridges: Vec<claim_bridge::Proof>,
    graph: Vec<u8>,
    merge: zkie_engine::execution::claims::Reduction,
}
#[cfg(feature = "research-test-hooks")]
impl FusedProof {
    pub(crate) fn research_omit_input_bridge(&mut self) {
        self.input_bridges.pop();
    }
    pub(crate) fn research_wrong_merge(&mut self) {
        self.merge = zkie_engine::execution::claims::Reduction::Direct;
    }
    pub(crate) fn research_wrong_mean_root(&mut self) {
        if self.row_roots.len() > 1 {
            self.row_roots[0] = self.row_roots[1].clone();
        }
    }
    pub(crate) fn research_wrong_divisor_root(&mut self) {
        if self.row_roots.len() > 2 {
            self.row_roots[1] = self.row_roots[2].clone();
        }
    }
    pub(crate) fn research_wrong_output_root(&mut self) {
        if !self.output_roots.is_empty() && !self.input_roots.is_empty() {
            self.output_roots[0] = self.input_roots[0].clone();
        }
    }
    pub(crate) fn research_omit_graph(&mut self) {
        self.graph.clear();
    }
}
fn field(v: i64) -> Scalar {
    zkie_core::protocols::range::signed(v)
}
fn bind(binding: &[u8], identity: [u8; 32]) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("fused request binding");
    }
    let mut b = binding.to_vec();
    b.extend_from_slice(b"fused-ln2-component-v1");
    b.extend_from_slice(&identity);
    Ok(b)
}
impl Component {
    fn checked_fused(
        &self,
        cfg: fused_relation::Config,
    ) -> Result<fused_relation::FusedPlan, &'static str> {
        if cfg.epsilon.features != 768
            || cfg.chunks != 3
            || cfg.feature_bits != 8
            || (1usize << cfg.token_bits) != self.tokens
            || cfg.input_fraction_bits != self.rescale.shift + self.config.fx as u8
            || cfg.normalized_fraction_bits != self.config.fx as u8
            || cfg.weight_fraction_bits != self.config.fg as u8
        {
            return Err("fused instance configuration");
        }
        fused_relation::build(cfg)
    }
    pub(crate) fn compute_fused(
        &self,
        cfg: fused_relation::Config,
        residual: &[i64],
        valid: usize,
    ) -> Result<(Vec<i64>, FusedWitness), &'static str> {
        let p = self.checked_fused(cfg)?;
        if valid == 0
            || valid > self.tokens
            || residual.len() != self.tokens * 768
            || residual[valid * 768..].iter().any(|&x| x != 0)
        {
            return Err("fused input shape or padding");
        }
        let (gamma, beta) = self.inner.affine_weights();
        let mut means = Vec::with_capacity(self.tokens);
        let mut divisors = Vec::with_capacity(self.tokens);
        let mut corrections = Vec::with_capacity(self.tokens);
        let mut output = Vec::with_capacity(self.tokens * 768);
        for row in residual.chunks_exact(768) {
            let w = fused_compute::compute(cfg, row, gamma, beta)?;
            means.push(field(w.mean));
            divisors.push(field(w.divisor));
            corrections.push(field(w.correction));
            output.extend(w.output);
        }
        let mut terminal: HashMap<Slot, Vec<Scalar>> = HashMap::new();
        terminal.insert(p.mean, means);
        terminal.insert(p.divisor, divisors);
        terminal.insert(p.correction, corrections);
        for chunk in 0..3 {
            let pack = |source: &[i64]| -> Vec<Scalar> {
                (0..self.tokens)
                    .flat_map(|r| {
                        source[r * 768 + chunk * 256..r * 768 + (chunk + 1) * 256]
                            .iter()
                            .copied()
                            .map(field)
                    })
                    .collect()
            };
            terminal.insert(p.inputs[chunk], pack(residual));
            terminal.insert(p.outputs[chunk], pack(&output));
            terminal.insert(
                p.gammas[chunk],
                gamma[chunk * 256..(chunk + 1) * 256]
                    .iter()
                    .copied()
                    .map(field)
                    .collect(),
            );
            terminal.insert(
                p.betas[chunk],
                beta[chunk * 256..(chunk + 1) * 256]
                    .iter()
                    .copied()
                    .map(field)
                    .collect(),
            );
        }
        let args: Vec<_> = terminal.iter().map(|(&s, v)| (s, v.as_slice())).collect();
        let tables = p
            .plan
            .compute_from_terminals(&args, |program, state, phase| {
                zkie_engine::scheduler::serial::execute_program(program, phase, state)
                    .map_err(|_| "fused dispatch")
            })?;
        if tables[&p.root].iter().any(|&x| x != Scalar::new(0)) {
            return Err("fused relation");
        }
        output[valid * 768..].fill(0);
        Ok((output, FusedWitness { tables }))
    }
    pub(crate) fn prove_fused(
        &self,
        cfg: fused_relation::Config,
        c: &layer_norm::Commitments,
        residual: &[i64],
        output: &[i64],
        valid: usize,
        witness: &FusedWitness,
        binding: &[u8],
        source_node: zkie_graph::NodeId,
    ) -> Result<(FusedProof, Claim), &'static str> {
        let p = self.checked_fused(cfg)?;
        let binding = bind(binding, p.frozen_identity()?)?;
        if residual.len() != self.tokens * 768
            || output.len() != self.tokens * 768
            || valid == 0
            || valid > self.tokens
            || output[valid * 768..].iter().any(|&x| x != 0)
            || residual[valid * 768..].iter().any(|&x| x != 0)
        {
            return Err("fused request shape");
        }
        let b = self.inner.terminal_backend("x0")?;
        let rb = self.inner.terminal_backend("a")?;
        let mut roots = HashMap::new();
        let mut opens: HashMap<Slot, ProverData> = HashMap::new();
        for slot in [p.mean, p.divisor, p.correction] {
            let mut values = witness
                .tables
                .get(&slot)
                .ok_or("fused row witness")?
                .clone();
            values.resize(1usize << rb.num_variables(), Scalar::new(0));
            let (root, data) = rb
                .commit(&values, &mut rb.context())
                .map_err(|_| "fused row commit")?;
            roots.insert(slot, root);
            opens.insert(slot, data);
        }
        for chunk in 0..3 {
            for (slot, name) in [
                (p.gammas[chunk], format!("gamma{chunk}")),
                (p.betas[chunk], format!("beta{chunk}")),
            ] {
                let (root, data) = c.static_terminal(&name)?;
                roots.insert(slot, root.clone());
                opens.insert(slot, data.ok_or("fused static opening data")?.clone());
            }
            for (slot, is_output) in [(p.inputs[chunk], false), (p.outputs[chunk], true)] {
                let values = witness.tables.get(&slot).ok_or("fused tensor witness")?;
                for r in 0..self.tokens {
                    for j in 0..256 {
                        let k = r * 768 + chunk * 256 + j;
                        let expected = if is_output {
                            if r < valid {
                                output[k]
                            } else {
                                self.beta[chunk * 256 + j]
                            }
                        } else {
                            residual[k]
                        };
                        if values[r * 256 + j] != field(expected) {
                            return Err("fused stale witness");
                        }
                    }
                }
                let (root, data) = b
                    .commit(values, &mut b.context())
                    .map_err(|_| "fused tensor commit")?;
                roots.insert(slot, root);
                opens.insert(slot, data);
            }
        }
        let mut input_bridges = Vec::new();
        let mut output_bridges = Vec::new();
        let mut source_claims = Vec::new();
        for chunk in 0..3 {
            let s = p.inputs[chunk];
            let (claim, proof) =
                claim_bridge::prove(&b, &roots[&s], opens[&s].clone(), &binding, chunk as u64)?;
            source_claims.push(self.lift(claim, chunk)?);
            input_bridges.push(proof);
            let s = p.outputs[chunk];
            let (_, proof) = claim_bridge::prove(
                &b,
                &roots[&s],
                opens[&s].clone(),
                &binding,
                3 + chunk as u64,
            )?;
            output_bridges.push(proof);
        }
        let input_roots = p.inputs.iter().map(|s| roots[s].clone()).collect();
        let output_roots = p.outputs.iter().map(|s| roots[s].clone()).collect();
        let row_roots = [p.mean, p.divisor, p.correction]
            .iter()
            .map(|s| roots[s].clone())
            .collect();
        let root = witness
            .tables
            .get(&p.root)
            .ok_or("fused root witness")?
            .clone();
        if root.iter().any(|&x| x != Scalar::new(0)) {
            return Err("fused root");
        }
        let tables = witness
            .tables
            .iter()
            .map(|(&s, v)| (s, v.as_slice()))
            .collect();
        let graph = p
            .plan
            .prove(
                &b,
                &roots,
                Witness {
                    tables,
                    openings: opens,
                },
                &root,
                |program, state, phase| {
                    zkie_engine::scheduler::serial::execute_program(program, phase, state)
                        .map_err(|_| "fused dispatch")
                },
            )?
            .to_bytes()?;
        let mut table = vec![Scalar::new(0); self.tokens * 1024];
        for r in 0..self.tokens {
            for j in 0..768 {
                table[r * 1024 + j] = field(residual[r * 768 + j]);
            }
        }
        let (claim, merge) = zkie_engine::execution::claims::prove(
            &self.source_backend()?,
            &binding,
            Self::source_key(source_node),
            &source_claims,
            &table,
        )?;
        Ok((
            FusedProof {
                input_roots,
                output_roots,
                row_roots,
                input_bridges,
                output_bridges,
                graph,
                merge,
            },
            claim,
        ))
    }
    pub(crate) fn verify_fused(
        &self,
        cfg: fused_relation::Config,
        c: &layer_norm::Commitments,
        output: &[i64],
        valid: usize,
        proof: &FusedProof,
        binding: &[u8],
        source_node: zkie_graph::NodeId,
    ) -> Result<Claim, &'static str> {
        let p = self.checked_fused(cfg)?;
        let binding = bind(binding, p.frozen_identity()?)?;
        if valid == 0
            || valid > self.tokens
            || output.len() != self.tokens * 768
            || output[valid * 768..].iter().any(|&x| x != 0)
            || proof.input_roots.len() != 3
            || proof.output_roots.len() != 3
            || proof.row_roots.len() != 3
            || proof.input_bridges.len() != 3
            || proof.output_bridges.len() != 3
        {
            return Err("fused proof shape");
        }
        let b = self.inner.terminal_backend("x0")?;
        let mut roots = HashMap::new();
        for (slot, root) in [p.mean, p.divisor, p.correction]
            .into_iter()
            .zip(&proof.row_roots)
        {
            roots.insert(slot, root.clone());
        }
        let mut source_claims = Vec::new();
        for chunk in 0..3 {
            for (slot, name) in [
                (p.gammas[chunk], format!("gamma{chunk}")),
                (p.betas[chunk], format!("beta{chunk}")),
            ] {
                roots.insert(slot, c.static_terminal(&name)?.0.clone());
            }
            roots.insert(p.inputs[chunk], proof.input_roots[chunk].clone());
            roots.insert(p.outputs[chunk], proof.output_roots[chunk].clone());
            let input = claim_bridge::verify(
                &b,
                &proof.input_roots[chunk],
                &binding,
                chunk as u64,
                &proof.input_bridges[chunk],
            )?;
            source_claims.push(self.lift(input, chunk)?);
            let y = claim_bridge::verify(
                &b,
                &proof.output_roots[chunk],
                &binding,
                3 + chunk as u64,
                &proof.output_bridges[chunk],
            )?;
            let expected = zkie_core::protocols::tensor::public::evaluate(&y.point, |i| {
                let r = i / 256;
                let j = chunk * 256 + i % 256;
                field(if r < valid {
                    output[r * 768 + j]
                } else {
                    self.beta[j]
                })
            })?;
            if y.value != expected {
                return Err("fused public output");
            }
        }
        let graph = zkie_graph::plan::runtime::Proof::from_bytes(&proof.graph)?;
        let zero = vec![Scalar::new(0); self.tokens * 256];
        p.plan
            .verify(&b, &roots, &zero, &graph, |program, state, phase| {
                zkie_engine::scheduler::serial::execute_program(program, phase, state)
                    .map_err(|_| "fused dispatch")
            })?;
        zkie_engine::execution::claims::verify(
            &self.source_backend()?,
            &binding,
            Self::source_key(source_node),
            &source_claims,
            &proof.merge,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::protocols::division::{constant_floor, wide_floor};
    use zkie_graph::node::op_node::layer_norm::bounded_epsilon;
    fn config() -> fused_relation::Config {
        fused_relation::Config {
            chunks: 3,
            feature_bits: 8,
            token_bits: 4,
            division: wide_floor::Config {
                numerator_min: -(1 << 58),
                numerator_bits: 59,
                quotient_min: -(1 << 17),
                quotient_bits: 18,
                product_min: -(1 << 59),
                product_bits: 60,
                denominator_min: 1 << 30,
                denominator_max: (3 << 44) - 1,
            },
            epsilon: bounded_epsilon::Config {
                features: 768,
                epsilon_numerator: 1,
                epsilon_denominator: 100000,
                divisor_fraction_bits: 39,
                correction_fraction_bits: 20,
                output_fraction_bits: 24,
                divisor_bits: 46,
                correction_bits: 27,
                limb_bits: 24,
                constant: 50518489208477310,
            },
            output_floor: constant_floor::Config {
                shift: 12,
                numerator_min: -(1 << 31),
                numerator_bits: 32,
                quotient_min: -(1 << 19),
                quotient_bits: 20,
            },
            input_fraction_bits: 51,
            normalized_fraction_bits: 12,
            weight_fraction_bits: 12,
            weight_bits: 14,
            output_bits: 21,
            mean_bits: 58,
            normalization_tolerance: 1 << 23,
        }
    }
    #[test]
    fn fused_component_bound_claims_roundtrip() {
        let resources = zkie_engine::execution::resources::ExecutionResources::new(1).unwrap();
        let m = Component::new(
            vec![4096; 768],
            vec![0; 768],
            16,
            51,
            crate::config::ln2_q12_config(),
            32,
            10,
            &resources,
        )
        .unwrap();
        let c = m.commit().unwrap();
        let residual = vec![0; 16 * 768];
        let (output, w) = m.compute_fused(config(), &residual, 15).unwrap();
        let (p, claim) = m
            .prove_fused(
                config(),
                &c,
                &residual,
                &output,
                15,
                &w,
                b"request",
                zkie_graph::NodeId(123),
            )
            .unwrap();
        let p: FusedProof = bincode::deserialize(&bincode::serialize(&p).unwrap()).unwrap();
        let verified = m
            .verify_fused(
                config(),
                &c.public(),
                &output,
                15,
                &p,
                b"request",
                zkie_graph::NodeId(123),
            )
            .unwrap();
        assert_eq!(claim, verified);
        assert_eq!(claim.value, Scalar::new(0));
        let mut wrong = output.clone();
        wrong[0] = 1;
        assert!(m
            .verify_fused(
                config(),
                &c.public(),
                &wrong,
                15,
                &p,
                b"request",
                zkie_graph::NodeId(123)
            )
            .is_err());
        assert!(m
            .verify_fused(
                config(),
                &c.public(),
                &output,
                15,
                &p,
                b"other",
                zkie_graph::NodeId(123)
            )
            .is_err());
        let mut changed = config();
        changed.normalization_tolerance += 1;
        assert!(m
            .verify_fused(
                changed,
                &c.public(),
                &output,
                15,
                &p,
                b"request",
                zkie_graph::NodeId(123)
            )
            .is_err());
    }
}

//! Internal LN2 computation using an explicitly checked fixed-point conversion.
use super::{block::Input, layer_norm};
use crate::config::Config;
use zkie_core::pcs::whir::Parameters;
use zkie_graph::node::op_node::rescale::{configured as rescale, linked};

pub(crate) struct Component {
    tokens: usize,
    config: Config,
    pub(crate) inner: layer_norm::LayerNormComponent,
    pub(crate) rescale: rescale::Config,
    timings: std::sync::Mutex<Vec<(&'static str, u128)>>,
}
pub(crate) struct Witness {
    pub(crate) input: Input,
    pub(crate) output: layer_norm::Output,
    pub(crate) inner: layer_norm::Witness,
    conversions: Vec<rescale::Witness>,
}
impl Component {
    pub(crate) fn new(
        gamma: Vec<i64>,
        beta: Vec<i64>,
        tokens: usize,
        residual_fraction_bits: u8,
        config: Config,
        rounding: zkie_core::protocols::division::constant_floor::Rounding,
        security_bits: usize,
        pow_bits: usize,
        resources: &zkie_engine::execution::resources::ExecutionResources,
    ) -> Result<Self, &'static str> {
        crate::config::validate_layer_norm(config, 768)?;
        let target = u8::try_from(config.fx).map_err(|_| "ln2 precision")?;
        let min = crate::config::input_min(config);
        let mut rescale = rescale::Config::new(
            residual_fraction_bits,
            target,
            min,
            crate::config::input_width(config),
            rounding,
        )?;
        rescale.range_strategy = config.range_strategy;
        let lanes = tokens.checked_mul(256).ok_or("ln2 shape")?;
        if !lanes.is_power_of_two() {
            return Err("ln2 shape");
        }
        let params = Parameters {
            version: 1,
            num_variables: lanes.trailing_zeros() as usize,
            security_bits,
            pow_bits,
        };
        let mut inner =
            layer_norm::LayerNormComponent::new(gamma, beta.clone(), params, config, tokens)?;
        inner.static_role = "ln2";
        inner.set_execution_resources(resources);
        inner.enable_virtual_inputs()?;
        Ok(Self {
            tokens,
            config,
            inner,
            rescale,
            timings: std::sync::Mutex::new(Vec::new()),
        })
    }
    pub(crate) fn approve(
        &mut self,
        gamma: Vec<i64>,
        beta: Vec<i64>,
        security_bits: usize,
        pow_bits: usize,
        resources: &zkie_engine::execution::resources::ExecutionResources,
        dag: zkie_graph::numeric::contract::ProofDagId,
    ) -> Result<(), &'static str> {
        let lanes = self.tokens.checked_mul(256).ok_or("ln2 shape")?;
        let params = Parameters {
            version: 1,
            num_variables: lanes.trailing_zeros() as usize,
            security_bits,
            pow_bits,
        };
        self.inner = layer_norm::LayerNormComponent::verifier(
            gamma,
            beta,
            params,
            self.config,
            self.tokens,
            dag,
        )?;
        self.inner.static_role = "ln2";
        self.inner.set_execution_resources(resources);
        self.inner.enable_virtual_inputs()?;
        Ok(())
    }
    pub(crate) fn commit(&self) -> Result<layer_norm::Commitments, &'static str> {
        self.inner.commit_static()
    }
    pub(crate) fn compute(
        &self,
        residual: &[i64],
        valid: usize,
        commitments: &layer_norm::Commitments,
    ) -> Result<(Vec<i64>, Witness), &'static str> {
        let layout = self.inner.layout();
        let features = layout.chunks * layout.features_per_chunk;
        if valid == 0
            || valid > self.tokens
            || residual.len() != self.tokens * features
            || residual[valid * features..].iter().any(|x| *x != 0)
        {
            return Err("ln2 residual shape or padding");
        }
        let start = std::time::Instant::now();
        let mut conversions = Vec::new();
        let mut quotient = vec![vec![0; features]; self.tokens];
        for chunk in 0..layout.chunks {
            let values = linked::chunk_values(
                residual,
                self.tokens,
                features,
                layout.features_per_chunk,
                chunk,
            )?;
            let w = rescale::compute(&values, self.rescale)?;
            for row in 0..self.tokens {
                for col in 0..layout.features_per_chunk {
                    quotient[row][chunk * layout.features_per_chunk + col] =
                        w.quotient()[row * layout.features_per_chunk + col];
                }
            }
            conversions.push(w);
        }
        self.record("ln2_rescale_inference", start);
        let input = Input(quotient);
        let start = std::time::Instant::now();
        let (output, inner) = self.inner.compute_component(&input, commitments)?;
        self.record("ln2_relation_inference", start);
        let mut public: Vec<i64> = output.0.iter().flatten().copied().collect();
        public[valid * features..].fill(0);
        Ok((
            public,
            Witness {
                input,
                output,
                inner,
                conversions,
            },
        ))
    }
    pub(crate) fn timings(&self) -> Vec<(&'static str, u128)> {
        self.timings.lock().expect("ln2 timings").clone()
    }
    fn record(&self, name: &'static str, started: std::time::Instant) {
        self.timings
            .lock()
            .expect("ln2 timings")
            .push((name, started.elapsed().as_nanos()));
    }
    pub(crate) fn precision(&self) -> Config {
        self.config
    }
}

// LN input is shared by its consumers and the nearest (ties toward +infinity) relation. The outer caller must
// close the returned residual claim against its producer.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Proof {
    ln: layer_norm::Proof,
    conversions: Vec<RescaleProof>,
    merge: zkie_engine::execution::claims::Reduction,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct RescaleProof {
    proof: rescale::Proof,
    quotient_merge: zkie_engine::execution::claims::Reduction,
}

#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub(crate) fn research_wrong_merge(&mut self) {
        self.merge = zkie_engine::execution::claims::Reduction::Direct;
    }
    pub(crate) fn research_omit_floor(&mut self) {
        self.conversions.pop();
    }
    pub(crate) fn research_wrong_remainder(&mut self) {
        if self.conversions.len() > 1 {
            self.conversions.swap(0, 1);
        }
    }
    pub(crate) fn research_wrong_input_root(&mut self) {
        if let Some(f) = self.conversions.first_mut() {
            f.quotient_merge = zkie_engine::execution::claims::Reduction::Direct;
        }
    }
    pub(crate) fn research_wrong_aux(&mut self, name: &str) {
        self.ln.research_wrong_aux(name);
    }
}
type Claim = zkie_graph::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>;
impl Component {
    fn output_claims(
        &self,
        output: &[i64],
        valid: usize,
        binding: &[u8],
    ) -> Result<Vec<Vec<Claim>>, &'static str> {
        use zkie_core::{pcs::whir::Scalar, Transcript};
        let layout = self.inner.layout();
        let features = layout.chunks * layout.features_per_chunk;
        if binding.is_empty()
            || valid == 0
            || valid > self.tokens
            || output.len() != self.tokens * features
            || output[valid * features..].iter().any(|x| *x != 0)
        {
            return Err("ln2 output or binding");
        }
        let backend = self.inner.terminal_backend("x0")?;
        let mut ctx = backend.context();
        ctx.append(b"ln2-public-output-v1", binding);
        ctx.append(b"length", &(valid as u64).to_le_bytes());
        for value in output {
            ctx.append(b"output", &value.to_le_bytes());
        }
        let mut all = Vec::new();
        for chunk in 0..layout.chunks {
            ctx.append(b"chunk", &(chunk as u64).to_le_bytes());
            let point: Vec<Scalar> = (0..backend.num_variables())
                .map(|_| ctx.challenge(b"output-point"))
                .collect();
            let mut table = Vec::with_capacity(self.tokens * layout.features_per_chunk);
            for row in 0..self.tokens {
                for f in chunk * layout.features_per_chunk..(chunk + 1) * layout.features_per_chunk
                {
                    let value = if row < valid {
                        output[row * features + f]
                    } else {
                        self.inner.affine_weights().1[f]
                    };
                    table.push(zkie_core::protocols::range::signed(value));
                }
            }
            let value = zkie_core::protocols::tensor::public::evaluate(&point, |i| table[i])?;
            all.push(vec![Claim { point, value }]);
        }
        Ok(all)
    }
    fn lift(
        &self,
        local: zkie_core::protocols::multipoint::Evaluation,
        chunk: usize,
    ) -> Result<Claim, &'static str> {
        let layout = self.inner.layout();
        linked::lift_chunk_claim(
            local,
            self.tokens,
            layout.chunks * layout.features_per_chunk,
            layout.features_per_chunk,
            chunk,
        )
    }
    fn source_key(node: zkie_graph::NodeId) -> zkie_engine::execution::claims::PolynomialKey {
        zkie_engine::execution::claims::PolynomialKey { node, chunk: 0 }
    }
    fn source_backend(&self) -> Result<zkie_core::pcs::whir::Backend, &'static str> {
        let layout = self.inner.layout();
        let chunk_bits = layout.chunks.next_power_of_two().trailing_zeros() as usize;
        self.inner
            .terminal_backend("x0")?
            .with_num_variables(
                usize::from(layout.feature_bits)
                    + chunk_bits
                    + self.tokens.trailing_zeros() as usize,
            )
            .map_err(|_| "ln2 source backend")
    }
    fn virtual_binding(
        binding: &[u8],
        conversions: impl Iterator<Item = Vec<u8>>,
    ) -> Result<Vec<u8>, &'static str> {
        if binding.is_empty() {
            return Err("ln2 binding");
        }
        let mut result = binding.to_vec();
        result.extend_from_slice(b"ln2-rescale-offset-virtual-quotient-v2");
        for bytes in conversions {
            result.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            result.extend_from_slice(&bytes);
        }
        Ok(result)
    }
    fn prepared_binding(
        binding: &[u8],
        conversions: &[rescale::Prepared],
    ) -> Result<Vec<u8>, &'static str> {
        let entries = conversions
            .iter()
            .map(|f| bincode::serialize(&f.proof).map_err(|_| "ln2 binding encoding"))
            .collect::<Result<Vec<_>, _>>()?;
        Self::virtual_binding(binding, entries.into_iter())
    }
    fn proof_binding(
        binding: &[u8],
        conversions: &[RescaleProof],
    ) -> Result<Vec<u8>, &'static str> {
        let entries = conversions
            .iter()
            .map(|f| bincode::serialize(&f.proof.prepared).map_err(|_| "ln2 binding encoding"))
            .collect::<Result<Vec<_>, _>>()?;
        Self::virtual_binding(binding, entries.into_iter())
    }
    pub(crate) fn prove_linked(
        &self,
        c: &layer_norm::Commitments,
        residual: &[i64],
        output: &[i64],
        valid: usize,
        witness: &Witness,
        binding: &[u8],
        source_node: zkie_graph::NodeId,
    ) -> Result<(Proof, Claim), &'static str> {
        let claims = self.output_claims(output, valid, binding)?;
        self.prove_claims(c, residual, &claims, witness, binding, source_node)
    }
    pub(crate) fn prove_claims(
        &self,
        c: &layer_norm::Commitments,
        residual: &[i64],
        claims: &Vec<Vec<Claim>>,
        witness: &Witness,
        binding: &[u8],
        source_node: zkie_graph::NodeId,
    ) -> Result<(Proof, Claim), &'static str> {
        self.prove_claims_with_skip(
            c,
            residual,
            claims,
            witness,
            binding,
            source_node,
            &[],
            source_node,
        )
    }
    pub(crate) fn collect_witnesses(
        &self,
        w: &Witness,
        binding: &[u8],
    ) -> Result<(), &'static str> {
        let backend = self.inner.terminal_backend("x0")?;
        if w.conversions.len() != self.inner.layout().chunks {
            return Err("LN2 conversion trace");
        }
        for (chunk, conversion) in w.conversions.iter().enumerate() {
            rescale::collect_witnesses(
                &backend,
                self.rescale,
                conversion,
                &linked::chunk_binding(binding, chunk)?,
            )?;
        }
        self.inner.collect_witnesses(&w.inner)?;
        Ok(())
    }
    pub(crate) fn prove_claims_with_skip(
        &self,
        c: &layer_norm::Commitments,
        residual: &[i64],
        claims: &Vec<Vec<Claim>>,
        witness: &Witness,
        binding: &[u8],
        source_node: zkie_graph::NodeId,
        skip: &[Vec<Claim>],
        shared_node: zkie_graph::NodeId,
    ) -> Result<(Proof, Claim), &'static str> {
        let layout = self.inner.layout();
        let features = layout.chunks * layout.features_per_chunk;
        if residual.len() != self.tokens * features {
            return Err("ln2 residual shape");
        }
        let _scope = zkie_core::metrics::Scope::new("ln2");
        if self.rescale.quotient_min != crate::config::input_min(self.config)
            || self.rescale.quotient_bits != crate::config::input_width(self.config)
        {
            return Err("rescale quotient range");
        }
        let backend = self.inner.terminal_backend("x0")?;
        let mut prepared = Vec::new();
        let mut range_claims = Vec::new();
        let mut quotients = Vec::new();
        let start = std::time::Instant::now();
        for chunk in 0..layout.chunks {
            let w = witness
                .conversions
                .get(chunk)
                .ok_or("missing rescale witness")?;
            let b = linked::chunk_binding(binding, chunk)?;
            let (p, range_claim) = rescale::prepare(&backend, self.rescale, w, &b)?;
            quotients.push(w.quotient());
            prepared.push(p);
            range_claims.push(range_claim);
        }
        self.record("ln2_rescale_range_prove", start);
        let scope = Self::prepared_binding(binding, &prepared)?;
        let start = std::time::Instant::now();
        let (ln, pending) =
            self.inner
                .prove_virtual_output(&witness.input, c, &witness.inner, &claims, &scope)?;
        self.record("ln2_relation_prove", start);
        let start = std::time::Instant::now();
        let mut shared_merge_ns = 0u128;
        let mut conversions = Vec::new();
        let mut source_claims = Vec::new();
        if pending.len() != layout.chunks {
            return Err("ln2 pending claim count");
        }
        for (chunk, ((p, range_claim), values)) in prepared
            .into_iter()
            .zip(range_claims)
            .zip(quotients)
            .enumerate()
        {
            let b = linked::chunk_binding(binding, chunk)?;
            let mut consumers = pending[chunk].clone();
            if !skip.is_empty() {
                if skip.len() != layout.chunks {
                    return Err("shared input claim shape");
                }
                consumers.extend(skip[chunk].clone());
            }
            consumers.push(Claim {
                point: range_claim.point,
                value: range_claim.value,
            });
            let table: Vec<_> = values
                .iter()
                .copied()
                .map(zkie_core::protocols::range::signed)
                .collect();
            let key = zkie_engine::execution::claims::PolynomialKey {
                node: shared_node,
                chunk,
            };
            let merge_started = std::time::Instant::now();
            let (claim, quotient_merge) =
                zkie_engine::execution::claims::prove(&backend, &scope, key, &consumers, &table)?;
            shared_merge_ns += merge_started.elapsed().as_nanos();
            let (proof, source) = rescale::prove(&backend, self.rescale, p, &claim, &b)?;
            source_claims.push(linked::lift_chunk_claim(
                zkie_core::protocols::multipoint::Evaluation {
                    point: source.point,
                    value: source.value,
                },
                self.tokens,
                features,
                layout.features_per_chunk,
                chunk,
            )?);
            conversions.push(RescaleProof {
                proof,
                quotient_merge,
            });
        }
        self.timings
            .lock()
            .expect("ln2 timings")
            .push(("shared_x12_consumer_merge_prove", shared_merge_ns));
        let table = linked::padded_scalar_table(residual, self.tokens, features);
        let (claim, merge) = zkie_engine::execution::claims::prove(
            &self.source_backend()?,
            binding,
            Self::source_key(source_node),
            &source_claims,
            &table,
        )?;
        self.record("ln2_rescale_prove_including_merge", start);
        Ok((
            Proof {
                ln,
                conversions,
                merge,
            },
            claim,
        ))
    }
    pub(crate) fn verify_linked(
        &self,
        c: &layer_norm::Commitments,
        output: &[i64],
        valid: usize,
        proof: &Proof,
        binding: &[u8],
        source_node: zkie_graph::NodeId,
    ) -> Result<Claim, &'static str> {
        let claims = self.output_claims(output, valid, binding)?;
        self.verify_claims(c, &claims, proof, binding, source_node)
    }
    pub(crate) fn verify_claims(
        &self,
        c: &layer_norm::Commitments,
        claims: &Vec<Vec<Claim>>,
        proof: &Proof,
        binding: &[u8],
        source_node: zkie_graph::NodeId,
    ) -> Result<Claim, &'static str> {
        self.verify_claims_with_skip(c, claims, proof, binding, source_node, &[], source_node)
    }
    pub(crate) fn verify_claims_with_skip(
        &self,
        c: &layer_norm::Commitments,
        claims: &Vec<Vec<Claim>>,
        proof: &Proof,
        binding: &[u8],
        source_node: zkie_graph::NodeId,
        skip: &[Vec<Claim>],
        shared_node: zkie_graph::NodeId,
    ) -> Result<Claim, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("ln2");
        let start = std::time::Instant::now();
        let layout = self.inner.layout();
        let features = layout.chunks * layout.features_per_chunk;
        if proof.conversions.len() != layout.chunks {
            return Err("ln2 floor count");
        }
        let backend = self.inner.terminal_backend("x0")?;
        if self.rescale.quotient_min != crate::config::input_min(self.config)
            || self.rescale.quotient_bits != crate::config::input_width(self.config)
        {
            return Err("rescale quotient range");
        }
        let scope = Self::proof_binding(binding, &proof.conversions)?;
        let pending = self
            .inner
            .verify_virtual_output(c, &proof.ln, &claims, &scope)?;
        if pending.len() != layout.chunks {
            return Err("ln2 pending claim count");
        }
        self.record("ln2_relation_verify", start);
        let start = std::time::Instant::now();
        let mut source_claims = Vec::new();
        let mut shared_merge_ns = 0u128;
        for (chunk, floor) in proof.conversions.iter().enumerate() {
            let b = linked::chunk_binding(binding, chunk)?;
            let range = rescale::verify_ranges(&backend, self.rescale, &floor.proof, &b)?;
            let mut consumers = pending[chunk].clone();
            if !skip.is_empty() {
                if skip.len() != layout.chunks {
                    return Err("shared input claim shape");
                }
                consumers.extend(skip[chunk].clone());
            }
            consumers.push(Claim {
                point: range.point,
                value: range.value,
            });
            let key = zkie_engine::execution::claims::PolynomialKey {
                node: shared_node,
                chunk,
            };
            let merge_started = std::time::Instant::now();
            let quotient = zkie_engine::execution::claims::verify(
                &backend,
                &scope,
                key,
                &consumers,
                &floor.quotient_merge,
            )?;
            shared_merge_ns += merge_started.elapsed().as_nanos();
            let source = rescale::verify(&backend, self.rescale, &floor.proof, &quotient, &b)?;
            source_claims.push(linked::lift_chunk_claim(
                zkie_core::protocols::multipoint::Evaluation {
                    point: source.point,
                    value: source.value,
                },
                self.tokens,
                features,
                layout.features_per_chunk,
                chunk,
            )?);
        }
        self.timings
            .lock()
            .expect("ln2 timings")
            .push(("shared_x12_consumer_merge_verify", shared_merge_ns));
        self.record("ln2_rescale_verify_before_merge", start);
        let start = std::time::Instant::now();
        let claim = zkie_engine::execution::claims::verify(
            &self.source_backend()?,
            binding,
            Self::source_key(source_node),
            &source_claims,
            &proof.merge,
        )?;
        self.record("ln2_residual_merge_verify", start);
        Ok(claim)
    }
}

#[cfg(test)]
mod tests;

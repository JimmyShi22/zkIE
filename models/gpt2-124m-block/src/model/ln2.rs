//! Internal LN2 computation using an explicitly checked fixed-point conversion.
use super::{block::Input, layer_norm};
use crate::config::Config;
use zkie_core::{pcs::whir::Parameters, protocols::division::constant_floor};
use zkie_graph::node::op_node::rescale::{linked, Conversion};

pub(crate) struct Component {
    tokens: usize,
    config: Config,
    beta: Vec<i64>,
    pub(crate) inner: layer_norm::LayerNormComponent,
    pub(crate) rescale: constant_floor::Config,
    timings: std::sync::Mutex<Vec<(&'static str, u128)>>,
}
pub(crate) struct Witness {
    pub(crate) input: Input,
    pub(crate) output: layer_norm::Output,
    pub(crate) inner: layer_norm::Witness,
    pub(crate) remainder: Vec<i64>,
}
impl Component {
    pub(crate) fn new(
        gamma: Vec<i64>,
        beta: Vec<i64>,
        tokens: usize,
        residual_fraction_bits: u8,
        config: Config,
        security_bits: usize,
        pow_bits: usize,
        resources: &zkie_engine::execution::resources::ExecutionResources,
    ) -> Result<Self, &'static str> {
        crate::config::validate_layer_norm(config, 768)?;
        let target = u8::try_from(config.fx).map_err(|_| "ln2 precision")?;
        let min = crate::config::input_min(config);
        let Conversion::FloorDown(rescale) = Conversion::checked_floor_down(
            residual_fraction_bits,
            target,
            min,
            crate::config::input_width(config),
        )?
        else {
            return Err("ln2 rescale");
        };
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
        inner.set_execution_resources(resources);
        inner.enable_virtual_inputs()?;
        Ok(Self {
            tokens,
            config,
            beta,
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
        let w = linked::compute(residual, self.rescale)?;
        self.record("ln2_rescale_inference", start);
        let input = Input(
            w.quotient
                .chunks_exact(features)
                .map(|x| x.to_vec())
                .collect(),
        );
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
                remainder: w.remainder,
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

// LN input roots are reused by the floor relation. The outer caller must
// close the returned residual claim against its producer.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Proof {
    ln: layer_norm::Proof,
    floors: Vec<FloorProof>,
    merge: zkie_engine::execution::claims::Reduction,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct FloorProof {
    proof: linked::VirtualQuotientProof,
    quotient_merge: zkie_engine::execution::claims::Reduction,
}

#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub(crate) fn research_wrong_merge(&mut self) {
        self.merge = zkie_engine::execution::claims::Reduction::Direct;
    }
    pub(crate) fn research_omit_floor(&mut self) {
        self.floors.pop();
    }
    pub(crate) fn research_wrong_remainder(&mut self) {
        if self.floors.len() > 1 {
            self.floors[0].proof.remainder = self.floors[1].proof.remainder.clone();
        }
    }
    pub(crate) fn research_wrong_input_root(&mut self) {
        if let Some(f) = self.floors.first_mut() {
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
                        self.beta[f]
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
        floors: impl Iterator<Item = Vec<u8>>,
    ) -> Result<Vec<u8>, &'static str> {
        if binding.is_empty() {
            return Err("ln2 binding");
        }
        let mut result = binding.to_vec();
        result.extend_from_slice(b"ln2-virtual-quotient-v1");
        for bytes in floors {
            result.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            result.extend_from_slice(&bytes);
        }
        Ok(result)
    }
    fn prepared_binding(
        binding: &[u8],
        floors: &[linked::VirtualQuotientPrepared],
    ) -> Result<Vec<u8>, &'static str> {
        let entries = floors
            .iter()
            .map(|f| {
                bincode::serialize(&(&f.remainder, &f.quotient_range, &f.remainder_range))
                    .map_err(|_| "ln2 binding encoding")
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::virtual_binding(binding, entries.into_iter())
    }
    fn proof_binding(binding: &[u8], floors: &[FloorProof]) -> Result<Vec<u8>, &'static str> {
        let entries = floors
            .iter()
            .map(|f| {
                bincode::serialize(&(
                    &f.proof.remainder,
                    &f.proof.quotient_range,
                    &f.proof.remainder_range,
                ))
                .map_err(|_| "ln2 binding encoding")
            })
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
        let layout = self.inner.layout();
        let features = layout.chunks * layout.features_per_chunk;
        if residual.len() != self.tokens * features {
            return Err("ln2 residual shape");
        }
        let claims = self.output_claims(output, valid, binding)?;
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
            let values = linked::chunk_values(
                residual,
                self.tokens,
                features,
                layout.features_per_chunk,
                chunk,
            )?;
            let w = linked::compute(&values, self.rescale)?;
            let b = linked::chunk_binding(binding, chunk)?;
            let (p, range_claim) =
                linked::prepare_virtual_quotient(&backend, self.rescale, &w, &b)?;
            quotients.push(w.quotient);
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
        let mut floors = Vec::new();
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
                node: source_node,
                chunk,
            };
            let (claim, quotient_merge) =
                zkie_engine::execution::claims::prove(&backend, &scope, key, &consumers, &table)?;
            let (proof, source) =
                linked::prove_virtual_quotient_opening(&backend, self.rescale, p, &claim, &b)?;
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
            floors.push(FloorProof {
                proof,
                quotient_merge,
            });
        }
        let padded_features = features.next_power_of_two();
        let mut table = vec![zkie_core::pcs::whir::Scalar::new(0); self.tokens * padded_features];
        for row in 0..self.tokens {
            for col in 0..features {
                table[row * padded_features + col] =
                    zkie_core::protocols::range::signed(residual[row * features + col]);
            }
        }
        let (claim, merge) = zkie_engine::execution::claims::prove(
            &self.source_backend()?,
            binding,
            Self::source_key(source_node),
            &source_claims,
            &table,
        )?;
        self.record("ln2_rescale_prove_including_merge", start);
        Ok((Proof { ln, floors, merge }, claim))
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
        let _scope = zkie_core::metrics::Scope::new("ln2");
        let start = std::time::Instant::now();
        let layout = self.inner.layout();
        let features = layout.chunks * layout.features_per_chunk;
        if proof.floors.len() != layout.chunks {
            return Err("ln2 floor count");
        }
        let claims = self.output_claims(output, valid, binding)?;
        let backend = self.inner.terminal_backend("x0")?;
        if self.rescale.quotient_min != crate::config::input_min(self.config)
            || self.rescale.quotient_bits != crate::config::input_width(self.config)
        {
            return Err("rescale quotient range");
        }
        let scope = Self::proof_binding(binding, &proof.floors)?;
        let pending = self
            .inner
            .verify_virtual_output(c, &proof.ln, &claims, &scope)?;
        if pending.len() != layout.chunks {
            return Err("ln2 pending claim count");
        }
        self.record("ln2_relation_verify", start);
        let start = std::time::Instant::now();
        let mut source_claims = Vec::new();
        for (chunk, floor) in proof.floors.iter().enumerate() {
            let b = linked::chunk_binding(binding, chunk)?;
            let range =
                linked::verify_virtual_quotient_ranges(&backend, self.rescale, &floor.proof, &b)?;
            let mut consumers = pending[chunk].clone();
            consumers.push(Claim {
                point: range.point,
                value: range.value,
            });
            let key = zkie_engine::execution::claims::PolynomialKey {
                node: source_node,
                chunk,
            };
            let quotient = zkie_engine::execution::claims::verify(
                &backend,
                &scope,
                key,
                &consumers,
                &floor.quotient_merge,
            )?;
            let source = linked::verify_virtual_quotient_opening(
                &backend,
                self.rescale,
                &floor.proof,
                &quotient,
                &b,
            )?;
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
mod tests {
    use super::*;
    use crate::config::ln2_q12_config;
    fn read(path: &std::path::Path) -> Vec<i64> {
        std::fs::read(path)
            .unwrap()
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    #[test]
    #[ignore = "requires GPT-2 fixtures"]
    fn real_residual_to_ln2_component_matches_integer_reference() {
        let dir = std::path::PathBuf::from(std::env::var("ZKIE_LN2_NUMERIC").unwrap());
        let residual = read(std::path::Path::new(
            &std::env::var("ZKIE_REFERENCE60").unwrap(),
        ));
        let resources = crate::config::execution::ExecutionConfig { pcs_threads: 16 }
            .resources()
            .unwrap();
        let m = Component::new(
            read(&dir.join("gamma-q12.i64le")),
            read(&dir.join("beta-q12.i64le")),
            64,
            51,
            ln2_q12_config(),
            32,
            10,
            &resources,
        )
        .unwrap();
        assert_eq!(m.rescale.shift, 39);
        assert_eq!(m.precision().input_bits, 19);
        let c = m.commit().unwrap();
        let (out, w) = m.compute(&residual, 60, &c).unwrap();
        assert_eq!(out, read(&dir.join("output-q12.i64le")));
        assert_eq!(w.input.0.len(), 64);
        assert_eq!(w.output.0.len(), 64);
        assert_eq!(w.remainder.len(), 64 * 768);
        assert!(w.remainder.iter().all(|r| *r >= 0 && *r < (1i64 << 39)));
        let mut bad = residual.clone();
        bad[0] = 1i64 << 57;
        assert!(m.compute(&bad, 60, &c).is_err());
        bad = residual;
        bad[60 * 768] = 1;
        assert!(m.compute(&bad, 60, &c).is_err());
    }
    #[test]
    #[ignore = "requires GPT-2 fixtures; component proof only"]
    fn real_ln2_component_proof_matches_integer_reference() {
        use zkie_core::pcs::whir::{Parameters, Scalar};
        use zkie_core::protocols::tensor::public::evaluate;
        let dir = std::path::PathBuf::from(std::env::var("ZKIE_LN2_NUMERIC").unwrap());
        let residual = read(std::path::Path::new(
            &std::env::var("ZKIE_REFERENCE60").unwrap(),
        ));
        let gamma = read(&dir.join("gamma-q12.i64le"));
        let beta = read(&dir.join("beta-q12.i64le"));
        let resources = crate::config::execution::ExecutionConfig { pcs_threads: 16 }
            .resources()
            .unwrap();
        let m = Component::new(
            gamma.clone(),
            beta.clone(),
            64,
            51,
            ln2_q12_config(),
            32,
            10,
            &resources,
        )
        .unwrap();
        let c = m.commit().unwrap();
        let (out, w) = m.compute(&residual, 60, &c).unwrap();
        assert_eq!(out, read(&dir.join("output-q12.i64le")));
        let claims: Vec<Vec<zkie_graph::Claim<Vec<Scalar>, Scalar>>> = (0..3)
            .map(|chunk| {
                let table: Vec<_> = w
                    .output
                    .0
                    .iter()
                    .flat_map(|row| row[chunk * 256..(chunk + 1) * 256].iter().copied())
                    .map(zkie_core::protocols::range::signed)
                    .collect();
                let point: Vec<_> = (0..14)
                    .map(|i| Scalar::new((i + 2 + chunk) as u64))
                    .collect();
                let value = evaluate(&point, |i| table[i]).unwrap();
                vec![zkie_graph::Claim { point, value }]
            })
            .collect();
        let proof = m
            .inner
            .prove_output_witness(&w.input, &c, &w.inner, &claims)
            .unwrap();
        let params = Parameters {
            version: 1,
            num_variables: 14,
            security_bits: 32,
            pow_bits: 10,
        };
        let mut verifier = layer_norm::LayerNormComponent::verifier(
            gamma,
            beta,
            params,
            ln2_q12_config(),
            64,
            c.dag_id(),
        )
        .unwrap();
        verifier.set_execution_resources(&resources);
        verifier.enable_virtual_inputs().unwrap();
        verifier
            .verify_output_claims(&w.input, &c.public(), &proof, &claims)
            .unwrap();
        let mut wrong = claims;
        wrong[0][0].value += Scalar::new(1);
        assert!(verifier
            .verify_output_claims(&w.input, &c.public(), &proof, &wrong)
            .is_err());
    }
    #[test]
    #[ignore = "requires GPT-2 fixtures; intermediate linked component proof only"]
    fn ln2_floor_linked_component_produces_residual_claim() {
        use zkie_core::pcs::whir::{Parameters, Scalar};
        let dir = std::path::PathBuf::from(std::env::var("ZKIE_LN2_NUMERIC").unwrap());
        let residual = read(std::path::Path::new(
            &std::env::var("ZKIE_REFERENCE60").unwrap(),
        ));
        let gamma = read(&dir.join("gamma-q12.i64le"));
        let beta = read(&dir.join("beta-q12.i64le"));
        let resources = crate::config::execution::ExecutionConfig { pcs_threads: 16 }
            .resources()
            .unwrap();
        let m = Component::new(
            gamma.clone(),
            beta.clone(),
            64,
            51,
            ln2_q12_config(),
            32,
            10,
            &resources,
        )
        .unwrap();
        let c = m.commit().unwrap();
        let (out, w) = m.compute(&residual, 60, &c).unwrap();
        let (mut proof, claim) = m
            .prove_linked(
                &c,
                &residual,
                &out,
                60,
                &w,
                b"step428-test-request",
                zkie_graph::NodeId(0),
            )
            .unwrap();
        let params = Parameters {
            version: 1,
            num_variables: 14,
            security_bits: 32,
            pow_bits: 10,
        };
        let mut verifier = Component::new(
            gamma.clone(),
            beta.clone(),
            64,
            51,
            ln2_q12_config(),
            32,
            10,
            &resources,
        )
        .unwrap();
        verifier.inner = layer_norm::LayerNormComponent::verifier(
            gamma,
            beta,
            params,
            ln2_q12_config(),
            64,
            c.dag_id(),
        )
        .unwrap();
        verifier.inner.set_execution_resources(&resources);
        verifier.inner.enable_virtual_inputs().unwrap();
        let checked = verifier
            .verify_linked(
                &c.public(),
                &out,
                60,
                &proof,
                b"step428-test-request",
                zkie_graph::NodeId(0),
            )
            .unwrap();
        assert_eq!(checked.point, claim.point);
        assert_eq!(checked.value, claim.value);
        let actual = zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| {
            let row = i / 1024;
            let col = i % 1024;
            if col < 768 {
                zkie_core::protocols::range::signed(residual[row * 768 + col])
            } else {
                Scalar::new(0)
            }
        })
        .unwrap();
        assert_eq!(actual, claim.value);
        assert!(verifier
            .verify_linked(
                &c.public(),
                &out,
                60,
                &proof,
                b"other-request",
                zkie_graph::NodeId(0)
            )
            .is_err());
        let mut bad = out.clone();
        bad[0] += 1;
        assert!(verifier
            .verify_linked(
                &c.public(),
                &bad,
                60,
                &proof,
                b"step428-test-request",
                zkie_graph::NodeId(0)
            )
            .is_err());
        proof.floors.pop();
        assert!(verifier
            .verify_linked(
                &c.public(),
                &out,
                60,
                &proof,
                b"step428-test-request",
                zkie_graph::NodeId(0)
            )
            .is_err());
    }
    #[test]
    fn ln2_extreme_range_component_proof_and_rejection() {
        let resources = crate::config::execution::ExecutionConfig { pcs_threads: 1 }
            .resources()
            .unwrap();
        let gamma = vec![4096; 768];
        let beta = vec![0; 768];
        let m = Component::new(
            gamma.clone(),
            beta.clone(),
            16,
            51,
            ln2_q12_config(),
            32,
            10,
            &resources,
        )
        .unwrap();
        let c = m.commit().unwrap();
        let residual: Vec<i64> = (0..16 * 768)
            .map(|i| {
                if i % 2 == 0 {
                    -(1i64 << 57)
                } else {
                    (1i64 << 57) - 1
                }
            })
            .collect();
        let (out, w) = m.compute(&residual, 16, &c).unwrap();
        let (proof, source) = m
            .prove_linked(
                &c,
                &residual,
                &out,
                16,
                &w,
                b"ln2-extreme",
                zkie_graph::NodeId(0),
            )
            .unwrap();
        let mut v = Component::new(
            gamma.clone(),
            beta.clone(),
            16,
            51,
            ln2_q12_config(),
            32,
            10,
            &resources,
        )
        .unwrap();
        v.approve(gamma, beta, 32, 10, &resources, c.dag_id())
            .unwrap();
        let checked = v
            .verify_linked(
                &c.public(),
                &out,
                16,
                &proof,
                b"ln2-extreme",
                zkie_graph::NodeId(0),
            )
            .unwrap();
        assert_eq!(source.point, checked.point);
        assert_eq!(source.value, checked.value);
        let mut bad = residual;
        bad[0] = 1i64 << 57;
        assert!(m.compute(&bad, 16, &c).is_err());
    }
}

//! GPT-2 Block 0: LN1 followed by fused QKV, with virtual hidden-state claims.
use super::block::Input;
use super::layer_norm::{
    Commitments as LnCommitments, LayerNormComponent, Output as LnOutput, Proof as LnProof,
    Witness as LnWitness,
};
use crate::{config, graph};
use sha2::{Digest, Sha256};
use std::sync::Mutex;
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, Scalar};
use zkie_engine::{
    execution::context::{Context, RequestKey},
    ProvingInput,
};
use zkie_graph::node::op_node::linear::proof::{
    CommittedBias, CommittedWeights, NaturalVirtualProof, VirtualProof,
};
use zkie_graph::node::op_node::linear::{Config as LinearConfig, Linear, Range};
use zkie_graph::numeric::contract::ProofDagId;

use crate::config::{BACKEND_VARIABLES, INPUT_CHUNK_BITS};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
pub struct Witness {
    ln_output: LnOutput,
    ln: Option<LnWitness>,
    accumulators: Vec<i64>,
}
impl Witness {
    pub(crate) fn ln1_witness(&self) -> Result<&LnWitness, &'static str> {
        self.ln.as_ref().ok_or("LN1 trace missing")
    }
}
#[cfg(feature = "research-test-hooks")]
impl Witness {
    pub(super) fn research_ln1(&self) -> Vec<i64> {
        self.ln_output.0.iter().flatten().copied().collect()
    }
}
pub(crate) struct PreparedWeights {
    data: std::sync::Arc<CommittedWeights>,
    digest: [u8; 32],
    variables: usize,
    security: usize,
    pow: usize,
}
pub struct Commitments {
    ln: LnCommitments,
    weights: Vec<Commitment>,
    bias: Vec<Commitment>,
    private: Option<std::sync::Arc<CommittedWeights>>,
    bias_private: Option<CommittedBias>,
    dag: ProofDagId,
}
impl Commitments {
    pub(crate) fn encode_public(&self) -> Result<Vec<u8>, &'static str> {
        bincode::serialize(&(self.ln.encode_public()?, &self.weights, &self.bias))
            .map_err(|_| "qkv public encoding")
    }

    pub fn dag_id(&self) -> ProofDagId {
        self.dag
    }
    pub fn public(&self) -> Self {
        Self {
            ln: self.ln.public(),
            weights: self.weights.clone(),
            bias: self.bias.clone(),
            private: None,
            bias_private: None,
            dag: self.dag,
        }
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
enum ProjectionProof {
    Requantized(VirtualProof),
    Natural(NaturalVirtualProof),
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ln: LnProof,
    linear: ProjectionProof,
}
impl Proof {
    #[cfg(feature = "research-test-hooks")]
    pub fn omit_linear_chunk(&mut self) {
        match &mut self.linear {
            ProjectionProof::Requantized(p) => p.omit_last_chunk(),
            ProjectionProof::Natural(p) => p.omit_last_chunk(),
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn omit_ln_graph(&mut self) -> Result<(), &'static str> {
        self.ln.omit_graph()
    }
    pub fn component_sizes(&self) -> Result<(usize, usize), &'static str> {
        let linear = match &self.linear {
            ProjectionProof::Requantized(p) => p.to_bytes()?.len(),
            ProjectionProof::Natural(p) => p.to_bytes()?.len(),
        };
        Ok((self.ln.to_bytes()?.len(), linear))
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        match &self.linear {
            ProjectionProof::Requantized(p) => {
                let mut out = b"zkie-qkv-requantized-native-bias-v2".to_vec();
                out.extend(bincode::serialize(&(&self.ln, p)).map_err(|_| "qkv proof encode")?);
                Ok(out)
            }
            ProjectionProof::Natural(p) => {
                let mut out = b"zkie-qkv-natural-native-bias-v2".to_vec();
                out.extend(bincode::serialize(&(&self.ln, p)).map_err(|_| "qkv proof encode")?);
                Ok(out)
            }
        }
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let options = || {
            bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(8 * 1024 * 1024 * 1024)
                .reject_trailing_bytes()
        };
        if let Some(data) = bytes.strip_prefix(b"zkie-qkv-natural-native-bias-v2") {
            let (ln, linear): (LnProof, NaturalVirtualProof) = options()
                .deserialize(data)
                .map_err(|_| "qkv natural proof decode")?;
            Ok(Self {
                ln,
                linear: ProjectionProof::Natural(linear),
            })
        } else if let Some(data) = bytes.strip_prefix(b"zkie-qkv-requantized-native-bias-v2") {
            let (ln, linear): (LnProof, VirtualProof) = options()
                .deserialize(data)
                .map_err(|_| "qkv proof decode")?;
            Ok(Self {
                ln,
                linear: ProjectionProof::Requantized(linear),
            })
        } else {
            Err("qkv proof version")
        }
    }
}

/// Local operator state. No upstream component is owned here.
pub struct State {
    gamma: Vec<i64>,
    beta: Vec<i64>,
    weights: Vec<i64>,
    bias: Vec<i64>,
    linear: Linear,
    backend: Backend,
    tokens: usize,
    security_bits: usize,
    pow_bits: usize,
    weight_digest: [u8; 32],
    approved: Option<ProofDagId>,
    timings: Mutex<Vec<(&'static str, u128)>>,
}
/// Construction bundle, consumed into the Block's flat component ownership.
/// Standalone component tests may retain this bundle.
pub struct ProjectionComponent {
    pub(crate) ln: LayerNormComponent,
    pub(crate) state: State,
}
impl std::ops::Deref for ProjectionComponent {
    type Target = State;
    fn deref(&self) -> &State {
        &self.state
    }
}
impl std::ops::DerefMut for ProjectionComponent {
    fn deref_mut(&mut self) -> &mut State {
        &mut self.state
    }
}
/// Borrowed composition context. Dependencies have the Block's lifetime.
pub struct View<'a> {
    pub(super) ln: &'a LayerNormComponent,
    state: &'a State,
}
impl<'a> std::ops::Deref for View<'a> {
    type Target = State;
    fn deref(&self) -> &State {
        self.state
    }
}
impl<'a> View<'a> {
    pub(crate) fn from_parts(state: &'a State, ln: &'a LayerNormComponent) -> Self {
        Self { state, ln }
    }
}
impl ProjectionComponent {
    pub(crate) fn approve(&mut self, dag: ProofDagId) {
        self.approved = Some(dag);
    }
    pub(crate) fn view(&self) -> View<'_> {
        View::from_parts(&self.state, &self.ln)
    }
}

fn signed(v: i64) -> Scalar {
    if v < 0 {
        Scalar::new(0) - Scalar::new(v.unsigned_abs())
    } else {
        Scalar::new(v as u64)
    }
}
fn route_virtual(
    claims: Vec<Vec<zkie_graph::Claim<Vec<Scalar>, Scalar>>>,
) -> Result<Vec<Vec<zkie_graph::Claim<Vec<Scalar>, Scalar>>>, &'static str> {
    let node = zkie_graph::node::data_node::DataNode::<Commitment>::new(
        zkie_graph::DataKind::Virtual,
        None,
    )
    .map_err(|_| "virtual hidden node")?;
    claims
        .into_iter()
        .map(|group| {
            group
                .iter()
                .map(|claim| {
                    node.forward_virtual(claim)
                        .map_err(|_| "virtual hidden claim")
                })
                .collect()
        })
        .collect()
}
fn range(values: &[i64]) -> Result<Range, &'static str> {
    Ok(Range {
        min: *values.iter().min().ok_or("empty parameter")?,
        max: *values.iter().max().ok_or("empty parameter")?,
    })
}
fn values_hash(weights: &[i64], bias: &[i64]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"gpt2-qkv-static-values-v1");
    for v in weights.iter().chain(bias) {
        h.update(v.to_le_bytes());
    }
    h.finalize().into()
}
impl ProjectionComponent {
    pub fn set_execution_resources(
        &mut self,
        resources: &zkie_engine::execution::resources::ExecutionResources,
    ) {
        self.ln.set_execution_resources(resources);
        self.backend.set_execution_pool(resources.pool());
    }

    pub fn new(
        gamma: Vec<i64>,
        beta: Vec<i64>,
        weights: Vec<i64>,
        bias: Vec<i64>,
        tokens: usize,
        security_bits: usize,
        pow_bits: usize,
    ) -> Result<Self, &'static str> {
        Self::new_with_output_fraction(
            gamma,
            beta,
            weights,
            bias,
            tokens,
            security_bits,
            pow_bits,
            12,
        )
    }
    pub fn new_with_output_fraction(
        gamma: Vec<i64>,
        beta: Vec<i64>,
        weights: Vec<i64>,
        bias: Vec<i64>,
        tokens: usize,
        security_bits: usize,
        pow_bits: usize,
        output_fraction_bits: u8,
    ) -> Result<Self, &'static str> {
        if output_fraction_bits != 12 && output_fraction_bits != 24 {
            return Err("unsupported qkv output precision");
        }
        let factor = 1i64
            .checked_shl(u32::from(output_fraction_bits - 12))
            .ok_or("bias scale")?;
        let bias: Vec<i64> = bias
            .into_iter()
            .map(|value| value.checked_mul(factor).ok_or("bias scale overflow"))
            .collect::<Result<_, _>>()?;
        if !tokens.is_power_of_two()
            || !(2..=1024).contains(&tokens)
            || weights.len() != 768 * 2304
            || bias.len() != 2304
        {
            return Err("qkv shape");
        }
        let ln_params = Parameters {
            version: 1,
            num_variables: (tokens * 256).trailing_zeros() as usize,
            security_bits,
            pow_bits,
        };
        let ln = LayerNormComponent::new(
            gamma.clone(),
            beta.clone(),
            ln_params,
            config::q12_config(),
            tokens,
        )?;
        let floor = config::floor_config(config::q12_config())?;
        let bound = (1i64
            .checked_shl((floor.quotient_bits - 1) as u32)
            .ok_or("ln bound")?)
        .checked_add(4096i64 << (config::q12_config().fg - 8))
        .ok_or("ln bound")?;
        let linear = Linear::new(LinearConfig {
            rows: tokens,
            input_features: 768,
            output_features: 2304,
            input_fraction_bits: 12,
            weight_fraction_bits: 12,
            output_fraction_bits,
            quality_budget_numerator: 1,
            quality_budget_denominator: 64,
            input: Range {
                min: -bound,
                max: bound,
            },
            weight: range(&weights)?,
            bias: range(&bias)?,
        })?;
        let backend = zkie_engine::execution::resources::serial_backend(
            Backend::new(Parameters {
                version: 1,
                num_variables: BACKEND_VARIABLES,
                security_bits,
                pow_bits,
            })
            .map_err(|_| "qkv backend")?,
        )?;
        let weight_digest = values_hash(&weights, &bias);
        Ok(Self {
            ln,
            state: State {
                gamma,
                beta,
                weights,
                bias,
                linear,
                backend,
                tokens,
                security_bits,
                pow_bits,
                weight_digest,
                approved: None,
                timings: Mutex::new(Vec::new()),
            },
        })
    }
    pub fn verifier(
        gamma: Vec<i64>,
        beta: Vec<i64>,
        weights: Vec<i64>,
        bias: Vec<i64>,
        tokens: usize,
        security_bits: usize,
        pow_bits: usize,
        approved: ProofDagId,
    ) -> Result<Self, &'static str> {
        let mut m = Self::new(gamma, beta, weights, bias, tokens, security_bits, pow_bits)?;
        m.approved = Some(approved);
        Ok(m)
    }
    pub fn verifier_with_output_fraction(
        gamma: Vec<i64>,
        beta: Vec<i64>,
        weights: Vec<i64>,
        bias: Vec<i64>,
        tokens: usize,
        security_bits: usize,
        pow_bits: usize,
        approved: ProofDagId,
        output_fraction_bits: u8,
    ) -> Result<Self, &'static str> {
        let mut model = Self::new_with_output_fraction(
            gamma,
            beta,
            weights,
            bias,
            tokens,
            security_bits,
            pow_bits,
            output_fraction_bits,
        )?;
        model.approved = Some(approved);
        Ok(model)
    }
    pub(crate) fn enable_virtual_ln_inputs(&mut self) -> Result<(), &'static str> {
        self.ln.enable_virtual_inputs()
    }
    /// Configure this LN instance before model commitment.
    pub(crate) fn set_ln_precision(&mut self, config: config::Config) -> Result<(), &'static str> {
        config::validate_layer_norm(config, 768)?;
        let mut linear = self.linear.config();
        if config.fy != u32::from(linear.input_fraction_bits) {
            return Err("LN to QKV precision");
        }
        if self.ln.precision() == config {
            return Ok(());
        }
        let floor = config::floor_config(config)?;
        let bound = (1i64
            .checked_shl(u32::from(floor.quotient_bits - 1))
            .ok_or("ln bound")?)
        .checked_add(4096i64.checked_shl(config.fg - 8).ok_or("ln bound")?)
        .ok_or("ln bound")?;
        linear.input = Range {
            min: -bound,
            max: bound,
        };
        let linear = Linear::new(linear)?;
        let params = Parameters {
            version: 1,
            num_variables: (self.tokens * 256).trailing_zeros() as usize,
            security_bits: self.security_bits,
            pow_bits: self.pow_bits,
        };
        let mut ln = LayerNormComponent::new(
            self.gamma.clone(),
            self.beta.clone(),
            params,
            config,
            self.tokens,
        )?;
        ln.inherit_execution_resources(&self.ln);
        self.linear = linear;
        self.ln = ln;
        Ok(())
    }

    #[cfg(feature = "component-test-support")]
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        self.view().timings()
    }
}
impl<'a> View<'a> {
    pub(crate) fn decode_public(&self, bytes: &[u8]) -> Result<Commitments, &'static str> {
        use bincode::Options;
        let (ln, weights, bias): (Vec<u8>, Vec<Commitment>, Vec<Commitment>) =
            bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(1 << 30)
                .reject_trailing_bytes()
                .deserialize(bytes)
                .map_err(|_| "qkv public decoding")?;
        let ln = self.ln.decode_public(&ln)?;
        let dag = self.dag(&ln, &weights, &bias)?;
        Ok(Commitments {
            ln,
            weights,
            bias,
            private: None,
            bias_private: None,
            dag,
        })
    }
    pub(crate) fn prepare_weights(&self) -> Result<PreparedWeights, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("static-weights");
        Ok(PreparedWeights {
            data: std::sync::Arc::new(self.linear.commit_weights_named(
                &self.backend,
                &self.weights,
                b"qkv/weights",
            )?),
            digest: self.weight_digest,
            variables: self.backend.num_variables(),
            security: self.security_bits,
            pow: self.pow_bits,
        })
    }
    pub(crate) fn collect_static(&self) -> Result<(), &'static str> {
        self.linear
            .collect_static(&self.backend, &self.weights, &self.bias, b"qkv")
    }
    pub(crate) fn commit_reusing_weights(
        &self,
        w: &PreparedWeights,
    ) -> Result<Commitments, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("static-qkv");
        if w.digest != self.weight_digest
            || w.variables != self.backend.num_variables()
            || w.security != self.security_bits
            || w.pow != self.pow_bits
        {
            return Err("incompatible shared QKV weights");
        }
        let t = std::time::Instant::now();
        let ln = self.ln.commit_static()?;
        self.record("ln_commit", t);
        let t = std::time::Instant::now();
        let weights = w.data.roots.clone();
        let bias_data = self
            .linear
            .commit_bias_named(&self.backend, &self.bias, b"qkv/bias")?;
        let bias = bias_data.roots.clone();
        self.record("linear_commit", t);
        let dag = self.dag(&ln, &weights, &bias)?;
        Ok(Commitments {
            ln,
            weights,
            bias,
            private: Some(w.data.clone()),
            bias_private: Some(bias_data),
            dag,
        })
    }
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        self.timings.lock().expect("timings").clone()
    }
    fn record(&self, name: &'static str, t: std::time::Instant) {
        self.timings
            .lock()
            .expect("timings")
            .push((name, t.elapsed().as_nanos()));
    }
    fn record_pcs_delta(&self, names: [&'static str; 6], before: [(u64, u64); 3]) {
        let delta = zkie_engine::metrics::timing::pcs_delta(
            before,
            zkie_engine::metrics::timing::pcs_counters(),
        );
        let mut result = self.timings.lock().expect("timings");
        for (i, (count, nanos)) in delta.into_iter().enumerate() {
            result.push((names[i * 2], u128::from(count)));
            result.push((names[i * 2 + 1], u128::from(nanos)));
        }
    }
    pub(crate) fn compiled_spec(
        &self,
        ln: &LnCommitments,
        weights: &[Commitment],
        bias: &[Commitment],
    ) -> Result<zkie_graph::numeric::contract::CompiledSpec, &'static str> {
        graph::qkv::compiled_spec(
            &self.linear,
            self.tokens,
            self.weight_digest,
            self.security_bits,
            self.pow_bits,
            ln.dag_id(),
            weights,
            bias,
        )
    }
    fn dag(
        &self,
        ln: &LnCommitments,
        weights: &[Commitment],
        bias: &[Commitment],
    ) -> Result<ProofDagId, &'static str> {
        self.compiled_spec(ln, weights, bias)?
            .id()
            .map_err(|_| "qkv dag")
    }
    pub(crate) fn compiled_spec_for(
        &self,
        c: &Commitments,
    ) -> Result<zkie_graph::numeric::contract::CompiledSpec, &'static str> {
        self.check(c)?;
        self.compiled_spec(&c.ln, &c.weights, &c.bias)
    }
    fn check(&self, c: &Commitments) -> Result<(), &'static str> {
        if c.dag != self.dag(&c.ln, &c.weights, &c.bias)? {
            return Err("qkv identity");
        }
        Ok(())
    }
    fn binding(&self, c: &Commitments, input: &Input, output: &Output) -> Vec<u8> {
        let mut h = Sha256::new();
        h.update(b"gpt2-ln-qkv-request-v1");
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
}
impl ProjectionComponent {
    #[cfg(feature = "component-test-support")]
    pub fn commit_static(&self) -> Result<Commitments, &'static str> {
        self.view().commit_static()
    }

    #[cfg(feature = "component-test-support")]
    pub fn request_fields(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<RequestKey, &'static str> {
        self.view().request_fields(input, c)
    }

    #[cfg(feature = "component-test-support")]
    pub fn compute_component(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<(Output, Witness), &'static str> {
        self.view().compute_component(input, c)
    }

    #[doc(hidden)]
    #[cfg(feature = "component-test-support")]
    pub fn prove_witness_for_test(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, &'static str> {
        self.view().prove_witness_for_test(input, c, execution)
    }

    #[doc(hidden)]
    #[cfg(feature = "component-test-support")]
    pub fn verify_for_test(
        &self,
        statement: &Statement,
        c: &Commitments,
        proof: &Proof,
    ) -> Result<(), &'static str> {
        self.view().verify_for_test(statement, c, proof)
    }
}
impl<'a> View<'a> {
    pub fn commit_static(&self) -> Result<Commitments, &'static str> {
        let weights = self.prepare_weights()?;
        self.commit_reusing_weights(&weights)
    }
    pub fn request_fields(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<RequestKey, &'static str> {
        self.check(c)?;
        if input.0.len() != self.tokens || input.0.iter().any(|x| x.len() != 768) {
            return Err("qkv input shape");
        }
        let mut bytes = Vec::new();
        for row in &input.0 {
            for v in row {
                bytes.extend(v.to_le_bytes());
            }
        }
        Ok(RequestKey {
            dag: c.dag,
            static_commitments: bincode::serialize(&(&c.weights, &c.bias))
                .map_err(|_| "qkv roots")?,
            input: bytes,
            parameters: Vec::new(),
            randomness: Vec::new(),
            segment_state: Vec::new(),
        })
    }
    pub fn compute_component(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<(Output, Witness), &'static str> {
        self.check(c)?;
        let t = std::time::Instant::now();
        let (ln_output, ln_witness) = self.ln.compute_component(input, &c.ln)?;
        self.record("ln_inference", t);
        let flat: Vec<_> = ln_output.0.iter().flatten().copied().collect();
        let t = std::time::Instant::now();
        let (output, accumulators) =
            self.linear
                .compute_with_witness(&flat, &self.weights, &self.bias)?;
        self.record("linear_inference", t);
        Ok((
            Output(output),
            Witness {
                ln_output,
                ln: Some(ln_witness),
                accumulators,
            },
        ))
    }
    #[doc(hidden)]
    pub fn prove_witness_for_test(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, &'static str> {
        self.check(c)?;
        let (output, witness) = execution.values();
        let h = &witness.ln_output;
        let chunk_width = 1usize << INPUT_CHUNK_BITS;
        let chunk_count = self.linear.config().input_features / chunk_width;
        let mut chunks = vec![Vec::with_capacity(self.tokens * chunk_width); chunk_count];
        for row in &h.0 {
            for (i, chunk) in chunks.iter_mut().enumerate() {
                chunk.extend(
                    row[i * chunk_width..(i + 1) * chunk_width]
                        .iter()
                        .copied()
                        .map(signed),
                );
            }
        }
        let t = std::time::Instant::now();
        let weights = c.private.as_ref().ok_or("qkv static data")?;
        let bias = c.bias_private.as_ref().ok_or("qkv bias data")?;
        let binding = self.binding(c, input, output);
        let (linear, claims) = if self.linear.bounds().right_shift == 0 {
            let (p, claims) = self.linear.prove_natural_virtual(
                &self.backend,
                weights,
                bias,
                &output.0,
                &witness.accumulators,
                &binding,
                INPUT_CHUNK_BITS,
                &chunks,
            )?;
            (ProjectionProof::Natural(p), claims)
        } else {
            let (p, claims) = self.linear.prove_virtual(
                &self.backend,
                weights,
                bias,
                &output.0,
                &witness.accumulators,
                &binding,
                INPUT_CHUNK_BITS,
                &chunks,
            )?;
            (ProjectionProof::Requantized(p), claims)
        };
        self.record("linear_prove", t);
        let claims = route_virtual(claims)?;
        let t = std::time::Instant::now();
        let ln = self.ln.prove_output_witness(
            input,
            &c.ln,
            witness.ln.as_ref().ok_or("legacy LN witness")?,
            &claims,
        )?;
        self.record("ln_prove", t);
        Ok(Proof { ln, linear })
    }
    #[doc(hidden)]
    pub fn verify_for_test(
        &self,
        statement: &Statement,
        c: &Commitments,
        proof: &Proof,
    ) -> Result<(), &'static str> {
        self.check(c)?;
        if self.approved != Some(c.dag) {
            return Err("unapproved qkv dag");
        }
        let t = std::time::Instant::now();
        let binding = self.binding(c, &statement.input, &statement.output);
        let claims = match (&proof.linear, self.linear.bounds().right_shift) {
            (ProjectionProof::Natural(p), 0) => self.linear.verify_natural_virtual(
                &self.backend,
                &c.weights,
                &self.bias,
                &c.bias,
                &statement.output.0,
                &binding,
                INPUT_CHUNK_BITS,
                p,
            )?,
            (ProjectionProof::Requantized(p), shift) if shift > 0 => self.linear.verify_virtual(
                &self.backend,
                &c.weights,
                &self.bias,
                &c.bias,
                &statement.output.0,
                &binding,
                INPUT_CHUNK_BITS,
                p,
            )?,
            _ => return Err("qkv proof precision"),
        };
        self.record("linear_verify", t);
        let claims = route_virtual(claims)?;
        let ln_params = Parameters {
            version: 1,
            num_variables: (self.tokens * 256).trailing_zeros() as usize,
            security_bits: self.security_bits,
            pow_bits: self.pow_bits,
        };
        let mut verifier = LayerNormComponent::verifier(
            self.gamma.clone(),
            self.beta.clone(),
            ln_params,
            self.ln.precision(),
            self.tokens,
            c.ln.dag_id(),
        )?;
        verifier.inherit_execution_resources(&self.ln);
        let t = std::time::Instant::now();
        verifier.verify_output_claims(&statement.input, &c.ln, &proof.ln, &claims)?;
        self.record("ln_verify", t);
        Ok(())
    }
}

impl ProjectionComponent {
    /// Open downstream claims at the exact fused-projection output points.
    /// The ordinary QKV proof must also be verified to authenticate the roots.
    pub fn prove_output_claims(
        &self,
        output: &Output,
        proof: &Proof,
        binding: &[u8],
        claims: &[zkie_graph::node::op_node::linear::proof::OutputClaim],
    ) -> Result<zkie_graph::node::op_node::linear::proof::OutputClaimOpenings, &'static str> {
        self.view()
            .prove_output_claims(output, proof, binding, claims)
    }

    pub fn verify_output_claims(
        &self,
        proof: &Proof,
        binding: &[u8],
        claims: &[zkie_graph::node::op_node::linear::proof::OutputClaim],
        openings: &zkie_graph::node::op_node::linear::proof::OutputClaimOpenings,
    ) -> Result<(), &'static str> {
        self.view()
            .verify_output_claims(proof, binding, claims, openings)
    }
}
impl<'a> View<'a> {
    /// Open downstream claims at the exact fused-projection output points.
    /// The ordinary QKV proof must also be verified to authenticate the roots.
    pub fn prove_output_claims(
        &self,
        output: &Output,
        proof: &Proof,
        binding: &[u8],
        claims: &[zkie_graph::node::op_node::linear::proof::OutputClaim],
    ) -> Result<zkie_graph::node::op_node::linear::proof::OutputClaimOpenings, &'static str> {
        let ProjectionProof::Natural(p) = &proof.linear else {
            return Err("output claims require natural qkv");
        };
        self.linear
            .prove_natural_output_claims(&self.backend, &output.0, p, binding, claims)
    }
    pub fn verify_output_claims(
        &self,
        proof: &Proof,
        binding: &[u8],
        claims: &[zkie_graph::node::op_node::linear::proof::OutputClaim],
        openings: &zkie_graph::node::op_node::linear::proof::OutputClaimOpenings,
    ) -> Result<(), &'static str> {
        let ProjectionProof::Natural(p) = &proof.linear else {
            return Err("output claims require natural qkv");
        };
        self.linear
            .verify_natural_output_claims(&self.backend, p, binding, claims, openings)
    }
}

impl Proof {
    /// Commitments for the natural-precision intermediate; values remain private.
    pub fn private_output_roots(&self) -> Result<Vec<Commitment>, &'static str> {
        match &self.linear {
            ProjectionProof::Natural(p) => Ok(p.output_roots()),
            _ => Err("natural qkv required"),
        }
    }
}
impl ProjectionComponent {
    /// Prove the projection with a committed, non-public output. Every
    /// downstream claim must subsequently be authenticated to these roots.
    #[cfg(feature = "component-test-support")]
    pub fn prove_private(
        &self,
        input: &Input,
        c: &Commitments,
        ctx: &Context<Output, Witness>,
    ) -> Result<Proof, &'static str> {
        self.view().prove_private(input, c, ctx)
    }

    #[cfg(feature = "component-test-support")]
    pub fn verify_private(
        &self,
        input: &Input,
        c: &Commitments,
        proof: &Proof,
    ) -> Result<(), &'static str> {
        self.view().verify_private(input, c, proof)
    }
}
impl<'a> View<'a> {
    fn private_binding(
        &self,
        c: &Commitments,
        input: &Input,
        roots: &[Commitment],
    ) -> Result<Vec<u8>, &'static str> {
        let mut h = Sha256::new();
        h.update(b"gpt2-ln-qkv-private-request-v1");
        h.update(c.dag.0);
        h.update((input.0.len() as u64).to_le_bytes());
        for row in &input.0 {
            h.update((row.len() as u64).to_le_bytes());
            for v in row {
                h.update(v.to_le_bytes());
            }
        }
        h.update(bincode::serialize(roots).map_err(|_| "qkv roots encoding")?);
        Ok(h.finalize().to_vec())
    }
    /// Prove the projection with a committed, non-public output. Every
    /// downstream claim must subsequently be authenticated to these roots.
    pub fn prove_private(
        &self,
        input: &Input,
        c: &Commitments,
        ctx: &Context<Output, Witness>,
    ) -> Result<Proof, &'static str> {
        self.check(c)?;
        if self.linear.bounds().right_shift != 0 {
            return Err("private qkv precision");
        }
        let (output, witness) = ctx
            .for_request(&self.request_fields(input, c)?)
            .ok_or("qkv context")?;
        let roots = self.linear.natural_output_roots(&self.backend, &output.0)?;
        let binding = self.private_binding(c, input, &roots)?;
        let h = &witness.ln_output;
        let width = 1usize << INPUT_CHUNK_BITS;
        let count = self.linear.config().input_features / width;
        let mut chunks = vec![Vec::with_capacity(self.tokens * width); count];
        for row in &h.0 {
            for (i, chunk) in chunks.iter_mut().enumerate() {
                chunk.extend(row[i * width..(i + 1) * width].iter().copied().map(signed));
            }
        }
        let (linear, claims) = self.linear.prove_natural_virtual(
            &self.backend,
            c.private.as_ref().ok_or("qkv static data")?,
            c.bias_private.as_ref().ok_or("qkv bias data")?,
            &output.0,
            &witness.accumulators,
            &binding,
            INPUT_CHUNK_BITS,
            &chunks,
        )?;
        if linear.output_roots() != roots {
            return Err("private qkv output roots");
        }
        let ln = self.ln.prove_output_witness(
            input,
            &c.ln,
            witness.ln.as_ref().ok_or("legacy LN witness")?,
            &route_virtual(claims)?,
        )?;
        Ok(Proof {
            ln,
            linear: ProjectionProof::Natural(linear),
        })
    }
    pub fn verify_private(
        &self,
        input: &Input,
        c: &Commitments,
        proof: &Proof,
    ) -> Result<(), &'static str> {
        self.check(c)?;
        if self.approved != Some(c.dag) {
            return Err("unapproved qkv dag");
        }
        let ProjectionProof::Natural(linear) = &proof.linear else {
            return Err("private qkv precision");
        };
        let roots = linear.output_roots();
        let binding = self.private_binding(c, input, &roots)?;
        let claims = self.linear.verify_natural_virtual_private(
            &self.backend,
            &c.weights,
            &self.bias,
            &c.bias,
            &binding,
            INPUT_CHUNK_BITS,
            linear,
        )?;
        let params = Parameters {
            version: 1,
            num_variables: (self.tokens * 256).trailing_zeros() as usize,
            security_bits: self.security_bits,
            pow_bits: self.pow_bits,
        };
        let mut verifier = LayerNormComponent::verifier(
            self.gamma.clone(),
            self.beta.clone(),
            params,
            self.ln.precision(),
            self.tokens,
            c.ln.dag_id(),
        )?;
        verifier.inherit_execution_resources(&self.ln);
        verifier.verify_output_claims(input, &c.ln, &proof.ln, &route_virtual(claims)?)
    }
}

/// Complete reduction of requested projection claims into the LN producer.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct DirectProof {
    ln: LnProof,
    linear: Vec<zkie_graph::node::op_node::linear::proof::DirectClaimProof>,
}
impl ProjectionComponent {}
impl<'a> View<'a> {
    pub(crate) fn output_chunk_table(
        &self,
        output: &Output,
        chunk: usize,
    ) -> Result<Vec<Scalar>, &'static str> {
        self.linear
            .output_chunk_table(&self.backend, &output.0, chunk)
    }
    pub(crate) fn prove_direct(
        &self,
        input: &Input,
        c: &Commitments,
        witness: &Witness,
        binding: &[u8],
        claims: &[zkie_graph::node::op_node::linear::proof::OutputClaim],
    ) -> Result<DirectProof, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("qkv");
        self.check(c)?;
        if claims.is_empty() || self.linear.bounds().right_shift != 0 {
            return Err("direct qkv claims");
        }
        let h = &witness.ln_output;
        let width = 1usize << INPUT_CHUNK_BITS;
        let count = self.linear.config().input_features / width;
        let mut chunks = vec![Vec::with_capacity(self.tokens * width); count];
        for row in &h.0 {
            for (i, chunk) in chunks.iter_mut().enumerate() {
                chunk.extend(row[i * width..(i + 1) * width].iter().copied().map(signed));
            }
        }
        let mut returned = vec![Vec::new(); count];
        let mut linear = Vec::new();
        let linear_start = std::time::Instant::now();
        let linear_pcs = zkie_engine::metrics::timing::pcs_counters();
        for claim in claims {
            let (p, cs) = self.linear.prove_direct_claim(
                &self.backend,
                c.private.as_ref().ok_or("qkv static data")?,
                c.bias_private.as_ref().ok_or("qkv bias data")?,
                binding,
                INPUT_CHUNK_BITS,
                &chunks,
                claim,
            )?;
            if cs.len() != count {
                return Err("qkv input claims");
            }
            for (v, x) in returned.iter_mut().zip(cs) {
                v.push(x);
            }
            linear.push(p);
        }
        self.record("qkv_direct_linear_prove", linear_start);
        self.record_pcs_delta(
            [
                "qkv_prove_commit_count",
                "qkv_prove_commit_ns",
                "qkv_prove_open_count",
                "qkv_prove_open_ns",
                "qkv_prove_verify_open_count",
                "qkv_prove_verify_open_ns",
            ],
            linear_pcs,
        );
        let ln_start = std::time::Instant::now();
        let ln_pcs = zkie_engine::metrics::timing::pcs_counters();
        let ln_claims = route_virtual(returned)?;
        let ln = self.ln.prove_output_witness(
            input,
            &c.ln,
            witness.ln.as_ref().ok_or("LN1 witness")?,
            &ln_claims,
        )?;
        self.record("qkv_direct_ln_prove", ln_start);
        self.record_pcs_delta(
            [
                "ln_prove_commit_count",
                "ln_prove_commit_ns",
                "ln_prove_open_count",
                "ln_prove_open_ns",
                "ln_prove_verify_open_count",
                "ln_prove_verify_open_ns",
            ],
            ln_pcs,
        );
        Ok(DirectProof { ln, linear })
    }
    pub(crate) fn verify_direct(
        &self,
        input: &Input,
        c: &Commitments,
        binding: &[u8],
        claims: &[zkie_graph::node::op_node::linear::proof::OutputClaim],
        proof: &DirectProof,
    ) -> Result<(), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("qkv");
        self.check(c)?;
        if self.approved != Some(c.dag) || claims.is_empty() || claims.len() != proof.linear.len() {
            return Err("direct qkv claims");
        }
        let count = self.linear.config().input_features / (1usize << INPUT_CHUNK_BITS);
        let mut returned = vec![Vec::new(); count];
        let linear_start = std::time::Instant::now();
        let linear_pcs = zkie_engine::metrics::timing::pcs_counters();
        for (claim, p) in claims.iter().zip(&proof.linear) {
            let cs = self.linear.verify_direct_claim(
                &self.backend,
                &c.weights,
                &c.bias,
                binding,
                INPUT_CHUNK_BITS,
                claim,
                p,
            )?;
            if cs.len() != count {
                return Err("qkv input claims");
            }
            for (v, x) in returned.iter_mut().zip(cs) {
                v.push(x);
            }
        }
        self.record("qkv_direct_linear_verify", linear_start);
        self.record_pcs_delta(
            [
                "qkv_verify_commit_count",
                "qkv_verify_commit_ns",
                "qkv_verify_open_count",
                "qkv_verify_open_ns",
                "qkv_verify_verify_open_count",
                "qkv_verify_verify_open_ns",
            ],
            linear_pcs,
        );
        let params = Parameters {
            version: 1,
            num_variables: (self.tokens * 256).trailing_zeros() as usize,
            security_bits: self.security_bits,
            pow_bits: self.pow_bits,
        };
        let mut verifier = LayerNormComponent::verifier(
            self.gamma.clone(),
            self.beta.clone(),
            params,
            self.ln.precision(),
            self.tokens,
            c.ln.dag_id(),
        )?;
        verifier.inherit_execution_resources(&self.ln);
        let ln_start = std::time::Instant::now();
        let ln_pcs = zkie_engine::metrics::timing::pcs_counters();
        let ln_claims = route_virtual(returned)?;
        let result = verifier.verify_output_claims(input, &c.ln, &proof.ln, &ln_claims);
        self.record("qkv_direct_ln_verify", ln_start);
        self.record_pcs_delta(
            [
                "ln_verify_commit_count",
                "ln_verify_commit_ns",
                "ln_verify_open_count",
                "ln_verify_open_ns",
                "ln_verify_verify_open_count",
                "ln_verify_verify_open_ns",
            ],
            ln_pcs,
        );
        result
    }
}
#[cfg(feature = "research-test-hooks")]
impl DirectProof {
    pub fn omit_linear(&mut self) {
        self.linear.pop();
    }
    pub fn swap_bias_openings(&mut self) {
        if self.linear.len() >= 2 {
            let (a, b) = self.linear.split_at_mut(1);
            a[0].swap_bias_opening(&mut b[0]);
        }
    }
    pub fn omit_ln(&mut self) -> Result<(), &'static str> {
        self.ln.omit_graph()
    }
}

impl State {
    pub(crate) fn approve_identity(&mut self, dag: ProofDagId) {
        self.approved = Some(dag);
    }
}

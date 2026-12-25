//! GPT-2 Block 0: LN1 followed by fused QKV, with virtual hidden-state claims.
use super::{
    Commitments as LnCommitments, Gpt2LayerNorm, Input, Output as LnOutput, Proof as LnProof,
    Witness as LnWitness,
};
use crate::{config, graph};
use sha2::{Digest, Sha256};
use std::sync::Mutex;
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, Scalar};
use zkie_engine::{
    execution::context::{Context, RequestKey},
    Model, ProvingInput,
};
use zkie_graph::node::op_node::linear::proof::{
    CommittedBias, CommittedWeights, NaturalVirtualProof, VirtualProof,
};
use zkie_graph::node::op_node::linear::{Config as LinearConfig, Linear, Range};
use zkie_graph::numeric::contract::ProofDagId;

const INPUT_CHUNK_BITS: usize = 8;
const BACKEND_VARIABLES: usize = 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
pub struct Witness {
    ln: Context<LnOutput, LnWitness>,
    accumulators: Vec<i64>,
}
pub struct Commitments {
    ln: LnCommitments,
    weights: Vec<Commitment>,
    bias: Vec<Commitment>,
    private: Option<CommittedWeights>,
    bias_private: Option<CommittedBias>,
    dag: ProofDagId,
}
impl Commitments {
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
                bincode::serialize(&(&self.ln, p)).map_err(|_| "qkv proof encode")
            }
            ProjectionProof::Natural(p) => {
                let mut out = b"zkie-qkv-natural-v1".to_vec();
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
        if let Some(data) = bytes.strip_prefix(b"zkie-qkv-natural-v1") {
            let (ln, linear): (LnProof, NaturalVirtualProof) = options()
                .deserialize(data)
                .map_err(|_| "qkv natural proof decode")?;
            Ok(Self {
                ln,
                linear: ProjectionProof::Natural(linear),
            })
        } else {
            let (ln, linear): (LnProof, VirtualProof) = options()
                .deserialize(bytes)
                .map_err(|_| "qkv proof decode")?;
            Ok(Self {
                ln,
                linear: ProjectionProof::Requantized(linear),
            })
        }
    }
}
pub struct Gpt2LnQkv {
    ln: Gpt2LayerNorm,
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
impl Gpt2LnQkv {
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
            || !(2..=64).contains(&tokens)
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
        let ln = Gpt2LayerNorm::new(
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
        let backend = Backend::new(Parameters {
            version: 1,
            num_variables: BACKEND_VARIABLES,
            security_bits,
            pow_bits,
        })
        .map_err(|_| "qkv backend")?;
        let weight_digest = values_hash(&weights, &bias);
        Ok(Self {
            ln,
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
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        self.timings.lock().expect("timings").clone()
    }
    fn record(&self, name: &'static str, t: std::time::Instant) {
        self.timings
            .lock()
            .expect("timings")
            .push((name, t.elapsed().as_nanos()));
    }
    pub(crate) fn compiled_spec(
        &self,
        ln: &LnCommitments,
        weights: &[Commitment],
        bias: &[Commitment],
    ) -> Result<zkie_graph::numeric::contract::CompiledSpec, &'static str> {
        use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
        use zkie_graph::numeric::contract::{
            CompiledSpec, Conversion, DataSource, DataSpec, ErrorBudget, NumericPort, Rounding,
        };
        use zkie_graph::port::ComputeRole;
        use zkie_graph::{EdgeKind, NodeId};

        let topology = graph::qkv_topology()?;
        let graph = &topology.graph;
        let cfg = self.linear.config();
        let ln_cfg = config::q12_config();
        let ln_parameter_limit = 4096i64 << (ln_cfg.fg - 8);
        let b_limit = (1i64 << config::b_width(ln_cfg)) - 1;
        let output_limit =
            i64::try_from(self.linear.bounds().output_abs).map_err(|_| "linear output range")?;
        let node_shape = |node: NodeId| -> Result<(Vec<u64>, u8, i64, i64), &'static str> {
            let tokens = self.tokens as u64;
            let value = if node == topology.output {
                (
                    vec![tokens, cfg.output_features as u64],
                    cfg.output_fraction_bits,
                    -output_limit,
                    output_limit,
                )
            } else if node == topology.hidden {
                (
                    vec![tokens, cfg.input_features as u64],
                    cfg.input_fraction_bits,
                    cfg.input.min,
                    cfg.input.max,
                )
            } else if node == topology.x || node == topology.a {
                (
                    vec![tokens, if node == topology.x { 768 } else { 1 }],
                    ln_cfg.fx as u8,
                    config::input_min(ln_cfg),
                    -config::input_min(ln_cfg) - 1,
                )
            } else if node == topology.b {
                (vec![tokens, 1], ln_cfg.fb as u8, 0, b_limit)
            } else if node == topology.gamma {
                (
                    vec![768],
                    ln_cfg.fg as u8,
                    -ln_parameter_limit,
                    ln_parameter_limit,
                )
            } else if node == topology.beta {
                (
                    vec![768],
                    ln_cfg.fy as u8,
                    -ln_parameter_limit,
                    ln_parameter_limit,
                )
            } else if node == topology.weight {
                (
                    vec![cfg.input_features as u64, cfg.output_features as u64],
                    cfg.weight_fraction_bits,
                    cfg.weight.min,
                    cfg.weight.max,
                )
            } else if node == topology.bias {
                (
                    vec![cfg.output_features as u64],
                    cfg.output_fraction_bits,
                    cfg.bias.min,
                    cfg.bias.max,
                )
            } else {
                return Err("unknown qkv tensor");
            };
            Ok(value)
        };
        let width = |lo: i64, hi: i64, fraction: u8| -> Result<u8, &'static str> {
            (fraction.saturating_add(1)..=63)
                .find(|bits| {
                    let limit = 1i128 << (bits - 1);
                    i128::from(lo) >= -limit && i128::from(hi) < limit
                })
                .ok_or("qkv numeric width")
        };
        let mut data_nodes = Vec::new();
        for node in [
            topology.output,
            topology.hidden,
            topology.x,
            topology.gamma,
            topology.beta,
            topology.a,
            topology.b,
            topology.weight,
            topology.bias,
        ] {
            let (shape, fraction_bits, min, max) = node_shape(node)?;
            let source = if node == topology.output || node == topology.hidden {
                let producer_port = graph
                    .numeric_bindings()
                    .find(|binding| binding.data == node && binding.role == ComputeRole::Write)
                    .ok_or("qkv producer")?
                    .op_port
                    .0 as u64;
                DataSource::Virtual { producer_port }
            } else if [
                topology.gamma,
                topology.beta,
                topology.weight,
                topology.bias,
            ]
            .contains(&node)
            {
                DataSource::Static
            } else {
                DataSource::Dynamic
            };
            data_nodes.push(DataSpec {
                node: node.0 as u64,
                source,
                valid_shape: shape.clone(),
                shape,
                encoding: "row-major-fixed-tensor-v1".into(),
                total_bits: width(min, max, fraction_bits)?,
                fraction_bits,
                zero_point: 0,
                min,
                max,
                rounding: Rounding::Exact,
            });
        }
        let mut ports = Vec::new();
        for edge in graph.edges().filter(|edge| edge.kind == EdgeKind::Claim) {
            let binding = graph
                .numeric_bindings()
                .find(|binding| binding.op_port == edge.from || binding.op_port == edge.to)
                .ok_or("qkv numeric binding")?;
            let data = data_nodes
                .iter()
                .find(|data| data.node == binding.data.0 as u64)
                .ok_or("qkv numeric data")?;
            for id in [edge.from, edge.to] {
                let port = graph.port(id).ok_or("qkv port")?;
                ports.push(NumericPort {
                    node: port.node.0 as u64,
                    port: id.0 as u64,
                    shape: data.shape.clone(),
                    valid_shape: data.valid_shape.clone(),
                    encoding: data.encoding.clone(),
                    min: data.min,
                    max: data.max,
                    total_bits: data.total_bits,
                    fraction_bits: data.fraction_bits,
                    zero_point: 0,
                    rounding: Rounding::Exact,
                    conversion: Conversion::Identity,
                    budget: ErrorBudget {
                        reference: "native GPT-2 FP32".into(),
                        metric: "absolute error".into(),
                        aggregation: "element".into(),
                        domain:
                            "instance design target; sample validation is not a universal bound"
                                .into(),
                        numerator: if binding.data == topology.output {
                            cfg.quality_budget_numerator
                        } else {
                            1
                        },
                        denominator: if binding.data == topology.output {
                            cfg.quality_budget_denominator
                        } else {
                            1
                        },
                        worst_case: false,
                    },
                    evidence: "instance configuration and deterministic relation".into(),
                });
            }
        }
        let parameters = vec![
            ("rows".into(), Parameter::Unsigned(cfg.rows as u64)),
            (
                "inputs".into(),
                Parameter::Unsigned(cfg.input_features as u64),
            ),
            (
                "outputs".into(),
                Parameter::Unsigned(cfg.output_features as u64),
            ),
            (
                "input_fraction".into(),
                Parameter::Unsigned(cfg.input_fraction_bits as u64),
            ),
            (
                "weight_fraction".into(),
                Parameter::Unsigned(cfg.weight_fraction_bits as u64),
            ),
            (
                "output_fraction".into(),
                Parameter::Unsigned(cfg.output_fraction_bits as u64),
            ),
            ("input_min".into(), Parameter::Signed(cfg.input.min)),
            ("input_max".into(), Parameter::Signed(cfg.input.max)),
            ("weight_min".into(), Parameter::Signed(cfg.weight.min)),
            ("weight_max".into(), Parameter::Signed(cfg.weight.max)),
            ("bias_min".into(), Parameter::Signed(cfg.bias.min)),
            ("bias_max".into(), Parameter::Signed(cfg.bias.max)),
            (
                "quality_num".into(),
                Parameter::Unsigned(cfg.quality_budget_numerator),
            ),
            (
                "quality_den".into(),
                Parameter::Unsigned(cfg.quality_budget_denominator),
            ),
            (
                "rescale_shift".into(),
                Parameter::Unsigned(self.linear.bounds().right_shift as u64),
            ),
            (
                "input_chunk_bits".into(),
                Parameter::Unsigned(INPUT_CHUNK_BITS as u64),
            ),
            (
                "backend_variables".into(),
                Parameter::Unsigned(BACKEND_VARIABLES as u64),
            ),
        ];
        let node_configs = FrozenNodeConfigs::compile(vec![
            NodeConfig {
                instance: topology.ln.0 as u64,
                relation: "layer-norm-q12".into(),
                parameters: vec![("rows".into(), Parameter::Unsigned(self.tokens as u64))],
            },
            NodeConfig {
                instance: topology.linear.0 as u64,
                relation: "tensor-linear-floor".into(),
                parameters,
            },
        ])
        .map_err(|_| "qkv frozen nodes")?;
        let mut model = b"gpt2-ln-fused-qkv-v2".to_vec();
        model.extend(ln.dag_id().0);
        model.extend(self.weight_digest);
        model.extend((self.security_bits as u64).to_le_bytes());
        model.extend((self.pow_bits as u64).to_le_bytes());
        let spec = CompiledSpec {
            approved_graph: graph.canonical_topology(),
            model,
            relation_versions: b"layernorm-v1;linear-matrix-floor-bias-v1".to_vec(),
            static_commitments: bincode::serialize(&(weights, bias)).map_err(|_| "qkv roots")?,
            rules: if cfg.output_fraction_bits == 24 {
                b"row-major;qkv-concatenated;weight-rne;bias-rne;natural-output-v1".to_vec()
            } else {
                b"row-major;qkv-concatenated;weight-rne;bias-rne;rescale-floor".to_vec()
            },
            node_configs,
            data_nodes,
            ports,
        };
        graph
            .validate_numeric_ports(&spec)
            .map_err(|_| "qkv numeric ports")?;
        Ok(spec)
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
impl Model for Gpt2LnQkv {
    type Input = Input;
    type Statement = Statement;
    type Output = Output;
    type Witness = Witness;
    type Commitments = Commitments;
    type Proof = Proof;
    type Error = &'static str;
    fn commit(&self) -> Result<Commitments, Self::Error> {
        let t = std::time::Instant::now();
        let ln = self.ln.commit()?;
        self.record("ln_commit", t);
        let t = std::time::Instant::now();
        let data = self.linear.commit_weights(&self.backend, &self.weights)?;
        let weights = data.roots.clone();
        let bias_data = self.linear.commit_bias(&self.backend, &self.bias)?;
        let bias = bias_data.roots.clone();
        self.record("linear_commit", t);
        let dag = self.dag(&ln, &weights, &bias)?;
        Ok(Commitments {
            ln,
            weights,
            bias,
            private: Some(data),
            bias_private: Some(bias_data),
            dag,
        })
    }
    fn request_key(&self, input: &Input, c: &Commitments) -> Result<RequestKey, Self::Error> {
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
    fn compute(&self, input: &Input, c: &Commitments) -> Result<(Output, Witness), Self::Error> {
        self.check(c)?;
        let t = std::time::Instant::now();
        let ctx = self.ln.inference(input, &c.ln)?;
        self.record("ln_inference", t);
        let (h, _) = ctx
            .for_request(&self.ln.request_key(input, &c.ln)?)
            .ok_or("ln context")?;
        let flat: Vec<_> = h.0.iter().flatten().copied().collect();
        let t = std::time::Instant::now();
        let (output, accumulators) =
            self.linear
                .compute_with_witness(&flat, &self.weights, &self.bias)?;
        self.record("linear_inference", t);
        Ok((
            Output(output),
            Witness {
                ln: ctx,
                accumulators,
            },
        ))
    }
    fn prove_witness(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, Self::Error> {
        self.check(c)?;
        let (output, witness) = execution.values();
        let (h, _) = witness
            .ln
            .for_request(&self.ln.request_key(input, &c.ln)?)
            .ok_or("ln context")?;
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
        let ln = self
            .ln
            .prove_output_claims(input, &c.ln, &witness.ln, &claims)?;
        self.record("ln_prove", t);
        Ok(Proof { ln, linear })
    }
    fn verify(
        &self,
        statement: &Statement,
        c: &Commitments,
        proof: &Proof,
    ) -> Result<(), Self::Error> {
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
        let verifier = Gpt2LayerNorm::verifier(
            self.gamma.clone(),
            self.beta.clone(),
            ln_params,
            config::q12_config(),
            self.tokens,
            c.ln.dag_id(),
        )?;
        let t = std::time::Instant::now();
        verifier.verify_output_claims(&statement.input, &c.ln, &proof.ln, &claims)?;
        self.record("ln_verify", t);
        Ok(())
    }
}

impl Gpt2LnQkv {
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
impl Gpt2LnQkv {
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
            .for_request(&self.request_key(input, c)?)
            .ok_or("qkv context")?;
        let roots = self.linear.natural_output_roots(&self.backend, &output.0)?;
        let binding = self.private_binding(c, input, &roots)?;
        let (h, _) = witness
            .ln
            .for_request(&self.ln.request_key(input, &c.ln)?)
            .ok_or("ln context")?;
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
        let ln = self
            .ln
            .prove_output_claims(input, &c.ln, &witness.ln, &route_virtual(claims)?)?;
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
        let verifier = Gpt2LayerNorm::verifier(
            self.gamma.clone(),
            self.beta.clone(),
            params,
            config::q12_config(),
            self.tokens,
            c.ln.dag_id(),
        )?;
        verifier.verify_output_claims(input, &c.ln, &proof.ln, &route_virtual(claims)?)
    }
}

/// Complete reduction of requested projection claims into the LN producer.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct DirectProof {
    ln: LnProof,
    linear: Vec<zkie_graph::node::op_node::linear::proof::DirectClaimProof>,
}
impl Gpt2LnQkv {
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
        ctx: &Context<Output, Witness>,
        binding: &[u8],
        claims: &[zkie_graph::node::op_node::linear::proof::OutputClaim],
    ) -> Result<DirectProof, &'static str> {
        self.check(c)?;
        if claims.is_empty() || self.linear.bounds().right_shift != 0 {
            return Err("direct qkv claims");
        }
        let (_, witness) = ctx
            .for_request(&self.request_key(input, c)?)
            .ok_or("qkv context")?;
        let (h, _) = witness
            .ln
            .for_request(&self.ln.request_key(input, &c.ln)?)
            .ok_or("ln context")?;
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
        let ln =
            self.ln
                .prove_output_claims(input, &c.ln, &witness.ln, &route_virtual(returned)?)?;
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
        self.check(c)?;
        if self.approved != Some(c.dag) || claims.is_empty() || claims.len() != proof.linear.len() {
            return Err("direct qkv claims");
        }
        let count = self.linear.config().input_features / (1usize << INPUT_CHUNK_BITS);
        let mut returned = vec![Vec::new(); count];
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
        let params = Parameters {
            version: 1,
            num_variables: (self.tokens * 256).trailing_zeros() as usize,
            security_bits: self.security_bits,
            pow_bits: self.pow_bits,
        };
        let verifier = Gpt2LayerNorm::verifier(
            self.gamma.clone(),
            self.beta.clone(),
            params,
            config::q12_config(),
            self.tokens,
            c.ln.dag_id(),
        )?;
        verifier.verify_output_claims(input, &c.ln, &proof.ln, &route_virtual(returned)?)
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

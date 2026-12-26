//! Output projection composition; reusable relations live in Graph and Core.
use std::sync::Arc;
use zkie_core::pcs::whir::{Backend, Commitment, Scalar};
use zkie_core::protocols::division::constant_floor as floor;
use zkie_graph::node::data_node::tensor_view::{self, BlockedLayout, BlockedOpenings};
use zkie_graph::node::op_node::batched_matmul::proof::TensorClaim;
use zkie_graph::node::op_node::linear::proof::{
    CommittedBias, CommittedWeights, NaturalVirtualProof,
};
use zkie_graph::node::op_node::linear::{Config, Linear, Range};

pub(crate) struct Component {
    pub op: Linear,
    pub precision: crate::config::precision::OutputProjectionPrecision,
    backend: Backend,
    source_backend: Backend,
    tokens: usize,
    weights: Vec<i64>,
    bias: Vec<i64>,
    floor: floor::Config,
}
pub(crate) struct Commitments {
    pub weights: Vec<Commitment>,
    pub bias: Vec<Commitment>,
    pub weight_data: Option<Arc<CommittedWeights>>,
    pub bias_data: Option<CommittedBias>,
}
impl Commitments {
    pub fn public(&self) -> Self {
        Self {
            weights: self.weights.clone(),
            bias: self.bias.clone(),
            weight_data: None,
            bias_data: None,
        }
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Proof {
    roots: floor::VirtualRoots,
    floor: floor::VirtualProof,
    linear: NaturalVirtualProof,
    views: BlockedOpenings,
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_floor(&mut self) {
        std::mem::swap(&mut self.roots.quotient, &mut self.roots.remainder);
    }
    pub fn research_omit_view(&mut self) {
        self.views.research_omit_one();
    }
    pub fn research_omit_linear(&mut self) {
        self.linear.omit_last_chunk();
    }
}
fn projection_binding(
    binding: &[u8],
    roots: &floor::VirtualRoots,
) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("projection binding");
    }
    let mut out = binding.to_vec();
    out.extend_from_slice(b"projection-rescale-roots-v1");
    out.extend(
        bincode::serialize(&(&roots.quotient, &roots.remainder))
            .map_err(|_| "projection roots encoding")?,
    );
    Ok(out)
}
impl Component {
    pub fn new(
        tokens: usize,
        tolerance: u64,
        upstream: zkie_graph::node::op_node::attention_value::Config,
        precision: crate::config::precision::OutputProjectionPrecision,
        weights: Vec<i64>,
        bias: Vec<i64>,
        source_backend: &Backend,
    ) -> Result<Self, &'static str> {
        if ![16, 64, 512].contains(&tokens)
            || weights.len() != 768 * 768
            || bias.len() != 768
            || upstream.tokens != tokens
            || upstream.heads != 12
            || upstream.head_dimension != 64
        {
            return Err("output projection shape");
        }
        let expected = crate::config::precision::output_projection_q51();
        if precision.context_fraction_bits != expected.context_fraction_bits
            || precision.rescale_shift != expected.rescale_shift
            || precision.weight_fraction_bits != expected.weight_fraction_bits
            || precision.output_fraction_bits != expected.output_fraction_bits
            || precision.numerator_bits != expected.numerator_bits
            || precision.quotient_bits != expected.quotient_bits
            || precision.quality_budget_denominator == 0
            || upstream.probability_range.min < 0
            || upstream.probability_fraction_bits != 20
            || upstream.value_fraction_bits != 24
        {
            return Err("unsupported output projection precision");
        }
        let v_bound = i128::from(upstream.value_range.min)
            .abs()
            .max(i128::from(upstream.value_range.max).abs());
        let raw = ((1i128 << upstream.probability_fraction_bits) + i128::from(tolerance))
            .checked_mul(v_bound)
            .ok_or("context bound")?;
        let scale = 1i128 << precision.rescale_shift;
        let bound = i64::try_from((raw + scale - 1) / scale).map_err(|_| "context bound")?;
        let range = |values: &[i64]| -> Result<Range, &'static str> {
            Ok(Range {
                min: *values.iter().min().ok_or("empty static")?,
                max: *values.iter().max().ok_or("empty static")?,
            })
        };
        let cfg = Config {
            rows: tokens,
            input_features: 768,
            output_features: 768,
            input_fraction_bits: precision.context_fraction_bits - precision.rescale_shift,
            weight_fraction_bits: precision.weight_fraction_bits,
            output_fraction_bits: precision.output_fraction_bits,
            quality_budget_numerator: precision.quality_budget_numerator,
            quality_budget_denominator: precision.quality_budget_denominator,
            input: Range {
                min: -bound,
                max: bound,
            },
            weight: range(&weights)?,
            bias: range(&bias)?,
        };
        let op = Linear::new_with_static_parameters(cfg, &weights, &bias)?;
        let floor = floor::Config {
            shift: precision.rescale_shift,
            numerator_min: -(1i64 << (precision.numerator_bits - 1)),
            numerator_bits: precision.numerator_bits,
            quotient_min: -(1i64 << (precision.quotient_bits - 1)),
            quotient_bits: precision.quotient_bits,
        };
        floor.validate()?;
        if !floor.numerator_range_implied()? {
            return Err("output floor bound");
        }
        let backend = source_backend
            .with_num_variables(20)
            .map_err(|_| "projection backend")?;
        Ok(Self {
            op,
            precision,
            backend,
            source_backend: source_backend
                .with_num_variables(source_backend.num_variables())
                .map_err(|_| "source backend")?,
            tokens,
            weights,
            bias,
            floor,
        })
    }
    pub fn commit(&self) -> Result<Commitments, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("static-output-projection");
        let w = Arc::new(self.op.commit_weights(&self.backend, &self.weights)?);
        let b = self.op.commit_bias(&self.backend, &self.bias)?;
        Ok(Commitments {
            weights: w.roots.clone(),
            bias: b.roots.clone(),
            weight_data: Some(w),
            bias_data: Some(b),
        })
    }
    pub fn check_static(&self, c: &Commitments) -> Result<(), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("verify-projection-static");
        let w = self.op.commit_weights(&self.backend, &self.weights)?;
        let b = self.op.commit_bias(&self.backend, &self.bias)?;
        if w.roots != c.weights || b.roots != c.bias {
            return Err("output projection static commitment");
        }
        Ok(())
    }
    fn layout(&self) -> BlockedLayout {
        BlockedLayout {
            feature: 64,
            rows: self.tokens,
            batches: 16,
            block_batches: 4,
        }
    }
    fn padded_context(&self, context: &[i64]) -> Result<Vec<i64>, &'static str> {
        if context.len() != 12 * self.tokens * 64 {
            return Err("context shape");
        }
        let mut out = context.to_vec();
        out.resize(16 * self.tokens * 64, 0);
        Ok(out)
    }
    fn input(&self, quotient: &[i64]) -> Result<Vec<i64>, &'static str> {
        if quotient.len() != 16 * self.tokens * 64 {
            return Err("context quotient shape");
        }
        let mut out = Vec::with_capacity(self.tokens * 768);
        for t in 0..self.tokens {
            for h in 0..12 {
                out.extend_from_slice(
                    &quotient[(h * self.tokens + t) * 64..(h * self.tokens + t + 1) * 64],
                );
            }
        }
        Ok(out)
    }
    fn chunks(&self, input: &[i64]) -> Vec<Vec<Scalar>> {
        let mut out = vec![Vec::with_capacity(self.tokens * 256); 3];
        for row in input.chunks_exact(768) {
            for i in 0..3 {
                out[i].extend(
                    row[i * 256..(i + 1) * 256]
                        .iter()
                        .copied()
                        .map(zkie_core::protocols::range::signed),
                );
            }
        }
        out
    }
    pub fn compute(&self, context: &[i64], valid: usize) -> Result<Vec<i64>, &'static str> {
        if valid == 0 || valid > self.tokens {
            return Err("projection length");
        }
        let witness = floor::compute(&self.padded_context(context)?, self.floor)?;
        let input = self.input(&witness.quotient)?;
        let mut out = self.op.compute(&input, &self.weights, &self.bias)?;
        out[valid * 768..].fill(0);
        Ok(out)
    }
    fn internal_output(&self, output: &[i64], valid: usize) -> Result<Vec<i64>, &'static str> {
        if valid == 0
            || valid > self.tokens
            || output.len() != self.tokens * 768
            || output[valid * 768..].iter().any(|&v| v != 0)
        {
            return Err("projection output or padding");
        }
        let mut internal = output.to_vec();
        for row in internal[valid * 768..].chunks_exact_mut(768) {
            row.copy_from_slice(&self.bias);
        }
        Ok(internal)
    }
    pub fn prove(
        &self,
        c: &Commitments,
        context: &[i64],
        output: &[i64],
        valid: usize,
        binding: &[u8],
    ) -> Result<(Proof, TensorClaim), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("output-projection");
        let w = floor::compute(&self.padded_context(context)?, self.floor)?;
        let input = self.input(&w.quotient)?;
        let (actual, acc) = self
            .op
            .compute_with_witness(&input, &self.weights, &self.bias)?;
        let internal = self.internal_output(output, valid)?;
        if actual != internal {
            return Err("projection output mismatch");
        }
        let (roots, data) = floor::commit_virtual(&self.source_backend, &w)?;
        let (floor_proof, claim) = zkie_graph::node::op_node::linear::rescaling::prove_virtual(
            &self.source_backend,
            self.floor,
            &roots,
            &data,
            &w,
            binding,
        )?;
        let downstream = projection_binding(binding, &roots)?;
        let (linear, claims) = self.op.prove_natural_virtual(
            &self.backend,
            c.weight_data.as_ref().ok_or("projection weights")?,
            c.bias_data.as_ref().ok_or("projection bias")?,
            &internal,
            &acc,
            &downstream,
            8,
            &self.chunks(&input),
        )?;
        if claims.len() != 3 {
            return Err("projection claim chunks");
        }
        let views = tensor_view::prove_blocked_openings(
            &self.source_backend,
            &roots.quotient,
            &data.quotient,
            self.layout(),
            &claims,
            &downstream,
        )?;
        Ok((
            Proof {
                roots,
                floor: floor_proof,
                linear,
                views,
            },
            TensorClaim {
                point: claim.point,
                value: claim.value,
            },
        ))
    }
    pub fn verify(
        &self,
        c: &Commitments,
        output: &[i64],
        valid: usize,
        binding: &[u8],
        proof: &Proof,
    ) -> Result<TensorClaim, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("output-projection");
        let internal = self.internal_output(output, valid)?;
        let downstream = projection_binding(binding, &proof.roots)?;
        let claims = self.op.verify_natural_virtual(
            &self.backend,
            &c.weights,
            &self.bias,
            &c.bias,
            &internal,
            &downstream,
            8,
            &proof.linear,
        )?;
        if claims.len() != 3 {
            return Err("projection claim chunks");
        }
        tensor_view::verify_blocked_openings(
            &self.source_backend,
            &proof.roots.quotient,
            self.layout(),
            &claims,
            &downstream,
            &proof.views,
        )?;
        let claim = zkie_graph::node::op_node::linear::rescaling::verify_virtual(
            &self.source_backend,
            self.floor,
            &proof.roots,
            &proof.floor,
            binding,
        )?;
        Ok(TensorClaim {
            point: claim.point,
            value: claim.value,
        })
    }
}

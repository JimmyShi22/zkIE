//! Output projection composition; reusable relations live in Graph and Core.
use std::sync::Arc;
use zkie_core::pcs::whir::{Backend, Scalar};
use zkie_core::protocols::division::constant_floor as floor;
use zkie_graph::node::data_node::tensor_view::{self, BlockedLayout};
use zkie_graph::node::op_node::batched_matmul::proof::TensorClaim;
use zkie_graph::node::op_node::linear::proof::DirectClaimProof;
use zkie_graph::node::op_node::linear::{Config, Linear, Range};
use zkie_graph::node::op_node::rescale::relation as rescaling;

pub(crate) struct Component {
    pub op: Linear,
    pub precision: crate::config::precision::OutputProjectionPrecision,
    backend: Backend,
    source_backend: Backend,
    tokens: usize,
    weights: Vec<i64>,
    bias: Vec<i64>,
    floor: Option<floor::Config>,
    timings: std::sync::Mutex<Vec<(&'static str, u128)>>,
    #[cfg(feature = "research-test-hooks")]
    omit_residual_x: bool,
}
pub(crate) use super::linear::Commitments;
#[derive(serde::Serialize, serde::Deserialize)]
enum SourceProof {
    Floor {
        proof: rescaling::VirtualQuotientProof,
        reduction: zkie_engine::execution::claims::Reduction,
    },
    Direct {
        reduction: zkie_engine::execution::claims::Reduction,
    },
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Proof {
    source: SourceProof,
    linear: Vec<DirectClaimProof>,
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_floor(&mut self) {
        match &mut self.source {
            SourceProof::Floor { proof, .. } => {
                proof.value += Scalar::new(1);
            }
            SourceProof::Direct { .. } => {
                self.linear.clear();
            }
        }
    }
    pub fn research_omit_view(&mut self) {
        match &mut self.source {
            SourceProof::Floor { reduction, .. } => {
                *reduction = zkie_engine::execution::claims::Reduction::Direct
            }
            SourceProof::Direct { reduction } => {
                *reduction = zkie_engine::execution::claims::Reduction::Direct
            }
        }
    }
    pub fn research_omit_linear(&mut self) {
        self.linear.pop();
    }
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
        let mut candidates = vec![
            crate::config::precision::output_projection_q51(),
            crate::config::precision::output_projection_q51_q7(),
            crate::config::precision::output_projection_natural(
                upstream.probability_fraction_bits,
            )?,
        ];
        for c in &mut candidates {
            c.quality_budget_numerator = precision.quality_budget_numerator;
            c.quality_budget_denominator = precision.quality_budget_denominator;
        }
        if !candidates.contains(&precision)
            || precision.quality_budget_denominator == 0
            || upstream.probability_range.min < 0
            || precision.context_fraction_bits != upstream.probability_fraction_bits + 24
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
        let floor = if precision.rescale_shift == 0 {
            None
        } else {
            let f = floor::Config {
                offset: 0,
                shift: precision.rescale_shift,
                numerator_min: -(1i64 << (precision.numerator_bits - 1)),
                numerator_bits: precision.numerator_bits,
                range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
                quotient_min: -(1i64 << (precision.quotient_bits - 1)),
                quotient_bits: precision.quotient_bits,
            };
            f.validate()?;
            if !f.numerator_range_implied()? {
                return Err("output floor bound");
            }
            Some(f)
        };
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
            timings: std::sync::Mutex::new(Vec::new()),
            #[cfg(feature = "research-test-hooks")]
            omit_residual_x: false,
        })
    }
    pub fn collect_static(&self) -> Result<(), &'static str> {
        self.op.collect_static(
            &self.backend,
            &self.weights,
            &self.bias,
            b"attention-output",
        )
    }
    pub fn commit(&self) -> Result<Commitments, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("static-output-projection");
        let w = Arc::new(self.op.commit_weights_named(
            &self.backend,
            &self.weights,
            b"attention-output/weights",
        )?);
        let b = self
            .op
            .commit_bias_named(&self.backend, &self.bias, b"attention-output/bias")?;
        Ok(Commitments {
            weights: w.roots.clone(),
            bias: b.roots.clone(),
            weight_data: Some(w),
            bias_data: Some(b),
        })
    }
    pub fn check_static(&self, c: &Commitments) -> Result<(), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("verify-projection-static");
        let w = self.op.commit_weights_named(
            &self.backend,
            &self.weights,
            b"attention-output/weights",
        )?;
        let b = self
            .op
            .commit_bias_named(&self.backend, &self.bias, b"attention-output/bias")?;
        if w.roots != c.weights || b.roots != c.bias {
            return Err("output projection static commitment");
        }
        Ok(())
    }
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        self.timings.lock().expect("projection timings").clone()
    }
    fn record(&self, name: &'static str, started: std::time::Instant) {
        self.timings
            .lock()
            .expect("projection timings")
            .push((name, started.elapsed().as_nanos()));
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
    fn compute_view(&self, values: &[i64]) -> Result<(Vec<i64>, Vec<i64>), &'static str> {
        if values.len() != 16 * self.tokens * 64 {
            return Err("context view shape");
        }
        self.op.compute_with_view(
            self.tokens,
            768,
            |row, feature| values[((feature / 64) * self.tokens + row) * 64 + feature % 64],
            &self.weights,
            &self.bias,
        )
    }
    fn chunks(&self, values: &[i64]) -> Result<Vec<Vec<Scalar>>, &'static str> {
        if values.len() != 16 * self.tokens * 64 {
            return Err("context view shape");
        }
        let mut chunks = vec![Vec::with_capacity(self.tokens * 256); 3];
        for row in 0..self.tokens {
            for (block, chunk) in chunks.iter_mut().enumerate() {
                for h in 0..4 {
                    let start = ((block * 4 + h) * self.tokens + row) * 64;
                    chunk.extend(
                        values[start..start + 64]
                            .iter()
                            .copied()
                            .map(zkie_core::protocols::range::signed),
                    );
                }
            }
        }
        Ok(chunks)
    }
    pub fn compute(&self, context: &[i64], valid: usize) -> Result<Vec<i64>, &'static str> {
        if valid == 0 || valid > self.tokens {
            return Err("projection length");
        }
        let padded = self.padded_context(context)?;
        let values = match self.floor {
            Some(cfg) => floor::compute(&padded, cfg)?.quotient,
            None => padded,
        };
        let mut out = self.compute_view(&values)?.0;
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
    fn residual_claim(
        &self,
        residual: &super::residual::Residual,
        input: &super::block::Input,
        output: &[i64],
        valid: usize,
        binding: &[u8],
    ) -> Result<zkie_graph::node::op_node::linear::proof::OutputClaim, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("residual-add");
        use zkie_core::pcs::whir::GoldilocksSumcheckField as F;
        use zkie_graph::node::op_node::add::relation::AddNode;
        residual.check_public(input, output)?;
        let shift = residual
            .output_fraction
            .checked_sub(residual.input_fraction)
            .ok_or("residual precision")?;
        if residual.output_fraction != self.op.config().output_fraction_bits
            || 1u64.checked_shl(u32::from(shift)) != Some(residual.scale)
        {
            return Err("residual frozen precision");
        }
        if input.0.len() != valid || input.0.iter().any(|row| row.len() != 768) {
            return Err("residual public input");
        }
        // The Linear relation covers padded rows before output masking. Its
        // padded value is the public bias; the residual input there is zero.
        let internal = self.internal_output(output, valid)?;
        let mut claim = self
            .op
            .public_output_claim(&self.backend, &internal, binding, 0)?;
        let mut x = vec![0i64; self.tokens * 768];
        for (row, values) in input.0.iter().enumerate() {
            x[row * 768..(row + 1) * 768].copy_from_slice(values);
        }
        let table = self.op.output_chunk_table(&self.backend, &x, 0)?;
        let value = zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| table[i])?;
        let y = zkie_graph::Claim {
            point: claim.point.clone(),
            value: claim.value,
        };
        let x = zkie_graph::Claim {
            point: claim.point.clone(),
            value,
        };
        claim.value = AddNode::reduce_scaled_public::<F>(&y, &x, &Scalar::new(residual.scale))
            .map_err(|_| "residual claim")?
            .value;
        Ok(claim)
    }
    #[cfg(feature = "research-test-hooks")]
    pub(crate) fn research_omit_residual_input(&mut self) {
        self.omit_residual_x = true;
    }
    fn residual_claim_linked(
        &self,
        residual: &super::residual::Residual,
        input: &super::block::Input,
        valid: usize,
        claim: &zkie_graph::Claim<Vec<Scalar>, Scalar>,
    ) -> Result<zkie_graph::node::op_node::linear::proof::OutputClaim, &'static str> {
        use zkie_core::pcs::whir::GoldilocksSumcheckField as F;
        use zkie_graph::node::op_node::add::relation::AddNode;
        let shift = residual
            .output_fraction
            .checked_sub(residual.input_fraction)
            .ok_or("residual precision")?;
        if input.0.len() != valid
            || valid == 0
            || valid > self.tokens
            || residual.output_fraction != self.op.config().output_fraction_bits
            || 1u64.checked_shl(u32::from(shift)) != Some(residual.scale)
            || input.0.iter().any(|r| {
                r.len() != 768
                    || r.iter()
                        .any(|v| *v < residual.input_min || *v > residual.input_max)
            })
        {
            return Err("residual linked input");
        }
        let mut x = vec![0i64; self.tokens * 768];
        let mut pad_bias = vec![0i64; self.tokens * 768];
        for (row, values) in input.0.iter().enumerate() {
            x[row * 768..(row + 1) * 768].copy_from_slice(values);
        }
        for row in valid..self.tokens {
            pad_bias[row * 768..(row + 1) * 768].copy_from_slice(&self.bias);
        }
        let xt = self.op.output_chunk_table(&self.backend, &x, 0)?;
        let bt = self.op.output_chunk_table(&self.backend, &pad_bias, 0)?;
        if claim.point.len() != xt.len().trailing_zeros() as usize {
            return Err("residual claim shape");
        }
        let xv = zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| xt[i])?;
        #[cfg(feature = "research-test-hooks")]
        let xv = if self.omit_residual_x {
            Scalar::new(0)
        } else {
            xv
        };
        let bv = zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| bt[i])?;
        let xclaim = zkie_graph::Claim {
            point: claim.point.clone(),
            value: xv,
        };
        let reduced =
            AddNode::reduce_scaled_public::<F>(claim, &xclaim, &Scalar::new(residual.scale))
                .map_err(|_| "residual claim")?;
        Ok(zkie_graph::node::op_node::linear::proof::OutputClaim {
            chunk: 0,
            point: reduced.point,
            value: reduced.value + bv,
        })
    }

    pub fn prove(
        &self,
        c: &Commitments,
        context: &[i64],
        projected: &[i64],
        residual: &super::residual::Residual,
        input: &super::block::Input,
        output: &[i64],
        valid: usize,
        binding: &[u8],
        linked_residual: Option<&zkie_graph::Claim<Vec<Scalar>, Scalar>>,
    ) -> Result<(Proof, TensorClaim), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("output-projection");
        let padded = self.padded_context(context)?;
        let witness = match self.floor {
            Some(cfg) => Some(floor::compute(&padded, cfg)?),
            None => None,
        };
        let values = witness
            .as_ref()
            .map_or(padded.as_slice(), |w| w.quotient.as_slice());
        let (actual, _acc) = self.compute_view(values)?;
        let internal = self.internal_output(projected, valid)?;
        if actual != internal || residual.compute(input, projected)? != output {
            return Err("projection or residual output mismatch");
        }
        let floor_state = if let (Some(cfg), Some(w)) = (self.floor, witness.as_ref()) {
            Some(rescaling::prepare_virtual_quotient(
                &self.source_backend,
                cfg,
                w,
                binding,
            )?)
        } else {
            None
        };
        let downstream = match &floor_state {
            Some((prepared, _)) => rescaling::virtual_quotient_binding(
                binding,
                self.floor.ok_or("projection rescale configuration")?,
                &prepared.proof,
            )?,
            None => {
                let mut v = binding.to_vec();
                v.extend_from_slice(b"projection-direct-context-v1");
                v
            }
        };
        let residual_start = std::time::Instant::now();
        let output_claim = if let Some(claim) = linked_residual {
            self.residual_claim_linked(residual, input, valid, claim)?
        } else {
            self.residual_claim(residual, input, output, valid, &downstream)?
        };
        self.record("residual_claim_prove", residual_start);
        let (direct, returned) = self.op.prove_direct_claim(
            &self.backend,
            c.weight_data.as_ref().ok_or("projection weights")?,
            c.bias_data.as_ref().ok_or("projection bias")?,
            &downstream,
            8,
            &self.chunks(values)?,
            &output_claim,
        )?;
        let linear = vec![direct];
        let claims: Vec<Vec<_>> = returned.into_iter().map(|claim| vec![claim]).collect();
        if claims.len() != 3 {
            return Err("projection claim chunks");
        }
        let mut mapped = self.map_claims(&claims)?;
        let (source, source_claim) = if let Some((prepared, range_claim)) = floor_state {
            mapped.push(zkie_graph::Claim {
                point: range_claim.point,
                value: range_claim.value,
            });
            let table: Vec<_> = values
                .iter()
                .copied()
                .map(zkie_core::protocols::range::signed)
                .collect();
            let (claim, reduction) = zkie_engine::execution::claims::prove(
                &self.source_backend,
                &downstream,
                self.source_key(),
                &mapped,
                &table,
            )?;
            let (proof, source_claim) = rescaling::prove_virtual_quotient_opening(
                &self.source_backend,
                self.floor.ok_or("floor config")?,
                prepared,
                &claim,
                binding,
            )?;
            (
                SourceProof::Floor { proof, reduction },
                TensorClaim {
                    point: source_claim.point,
                    value: source_claim.value,
                },
            )
        } else {
            let table: Vec<_> = padded
                .iter()
                .copied()
                .map(zkie_core::protocols::range::signed)
                .collect();
            let (claim, reduction) = zkie_engine::execution::claims::prove(
                &self.source_backend,
                &downstream,
                self.source_key(),
                &mapped,
                &table,
            )?;
            (
                SourceProof::Direct { reduction },
                TensorClaim {
                    point: claim.point,
                    value: claim.value,
                },
            )
        };
        Ok((Proof { source, linear }, source_claim))
    }
    fn source_key(&self) -> zkie_engine::execution::claims::PolynomialKey {
        zkie_engine::execution::claims::PolynomialKey {
            node: zkie_graph::NodeId(0),
            chunk: 0,
        }
    }
    fn map_claims(
        &self,
        groups: &[Vec<zkie_graph::Claim<Vec<Scalar>, Scalar>>],
    ) -> Result<Vec<zkie_graph::Claim<Vec<Scalar>, Scalar>>, &'static str> {
        let l = self.layout();
        let mut mapped = Vec::new();
        for (block, claims) in groups.iter().enumerate() {
            for claim in claims {
                mapped.push(tensor_view::blocked_axis_slice(
                    claim,
                    l.feature,
                    l.rows,
                    l.batches,
                    l.block_batches,
                    block,
                )?);
            }
        }
        Ok(mapped)
    }
    pub fn verify(
        &self,
        c: &Commitments,
        residual: &super::residual::Residual,
        input: &super::block::Input,
        output: &[i64],
        valid: usize,
        binding: &[u8],
        proof: &Proof,
        linked_residual: Option<&zkie_graph::Claim<Vec<Scalar>, Scalar>>,
    ) -> Result<TensorClaim, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("output-projection");
        let downstream = match &proof.source {
            SourceProof::Floor { proof, .. } if self.floor.is_some() => {
                rescaling::virtual_quotient_binding(
                    binding,
                    self.floor.ok_or("projection rescale configuration")?,
                    &proof.prepared,
                )?
            }
            SourceProof::Direct { .. } if self.floor.is_none() => {
                let mut v = binding.to_vec();
                v.extend_from_slice(b"projection-direct-context-v1");
                v
            }
            _ => return Err("projection source precision"),
        };
        if proof.linear.len() != 1 {
            return Err("projection direct proof count");
        }
        let residual_start = std::time::Instant::now();
        let output_claim = if let Some(claim) = linked_residual {
            self.residual_claim_linked(residual, input, valid, claim)?
        } else {
            self.residual_claim(residual, input, output, valid, &downstream)?
        };
        self.record("residual_claim_verify", residual_start);
        let returned = self.op.verify_direct_claim(
            &self.backend,
            &c.weights,
            &c.bias,
            &downstream,
            8,
            &output_claim,
            &proof.linear[0],
        )?;
        let claims: Vec<Vec<_>> = returned.into_iter().map(|claim| vec![claim]).collect();
        if claims.len() != 3 {
            return Err("projection claim chunks");
        }
        match &proof.source {
            SourceProof::Floor { proof, reduction } => {
                let cfg = self.floor.ok_or("floor config")?;
                let range_claim = rescaling::verify_virtual_quotient_ranges(
                    &self.source_backend,
                    cfg,
                    proof,
                    binding,
                )?;
                let mut mapped = self.map_claims(&claims)?;
                mapped.push(zkie_graph::Claim {
                    point: range_claim.point,
                    value: range_claim.value,
                });
                let claim = zkie_engine::execution::claims::verify(
                    &self.source_backend,
                    &downstream,
                    self.source_key(),
                    &mapped,
                    reduction,
                )?;
                let source = rescaling::verify_virtual_quotient_opening(
                    &self.source_backend,
                    cfg,
                    proof,
                    &claim,
                    binding,
                )?;
                Ok(TensorClaim {
                    point: source.point,
                    value: source.value,
                })
            }
            SourceProof::Direct { reduction } => {
                let mapped = self.map_claims(&claims)?;
                let claim = zkie_engine::execution::claims::verify(
                    &self.source_backend,
                    &downstream,
                    self.source_key(),
                    &mapped,
                    reduction,
                )?;
                Ok(TensorClaim {
                    point: claim.point,
                    value: claim.value,
                })
            }
        }
    }
}

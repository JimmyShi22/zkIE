//! Tensor contraction and value range obligations. The returned claims must
//! be bound to the actual probability and value producer tensors.
use super::AttentionValue;
use crate::node::data_node::{tensor_view, GraphBoundary};
use crate::node::op_node::batched_matmul::proof::{TensorClaim, VirtualTensorProof};
use zkie_core::pcs::whir::{Backend, Commitment};
use zkie_core::protocols::range;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    product: VirtualTensorProof,
    value_range: Option<range::strategy::VirtualProof>,
}
pub struct Claims {
    pub probability: TensorClaim,
    pub value: TensorClaim,
    pub value_range: TensorClaim,
}
fn width(op: &AttentionValue) -> Result<u8, &'static str> {
    let r = op.config().value_range;
    for bits in 2..=62u8 {
        if r.min == -(1i64 << (bits - 1)) && r.max == (1i64 << (bits - 1)) - 1 {
            return Ok(bits);
        }
    }
    Err("attention value signed range")
}
fn native_value_claim(op: &AttentionValue, c: TensorClaim) -> Result<TensorClaim, &'static str> {
    let cfg = op.config();
    let source = tensor_view::swap_minor_axes(
        &crate::Claim {
            point: c.point,
            value: c.value,
        },
        cfg.tokens,
        cfg.head_dimension,
    )?;
    Ok(TensorClaim {
        point: source.point,
        value: source.value,
    })
}
fn scope(base: &[u8]) -> Result<Vec<u8>, &'static str> {
    if base.is_empty() {
        return Err("attention value binding");
    }
    let mut result = base.to_vec();
    result.extend_from_slice(b"attention-value-range-v1");
    Ok(result)
}
impl AttentionValue {
    pub fn prove_tensor(
        &self,
        output_backend: &Backend,
        value_backend: &Backend,
        probabilities: &[i64],
        values: &[i64],
        output: &[i64],
        valid_length: usize,
        binding: &[u8],
    ) -> Result<(Proof, Claims), &'static str> {
        let output_claim = self
            .matmul()
            .public_output_claim(output_backend, output, binding)?;
        self.prove_tensor_virtual_output(
            output_backend,
            value_backend,
            probabilities,
            values,
            output,
            valid_length,
            binding,
            &output_claim,
        )
    }
    /// Route the claimed Context evaluation to P and V without committing Context.
    pub fn prove_tensor_virtual_output(
        &self,
        output_backend: &Backend,
        value_backend: &Backend,
        probabilities: &[i64],
        values: &[i64],
        output: &[i64],
        valid_length: usize,
        binding: &[u8],
        output_claim: &TensorClaim,
    ) -> Result<(Proof, Claims), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("attention-value");
        if self.compute(probabilities, values, valid_length)? != output {
            return Err("attention value output mismatch");
        }
        let right = self.matmul().transpose_right(values)?;
        let (product, probability, value) = self.matmul().prove_tensor_virtual(
            output_backend,
            probabilities,
            &right,
            output_claim,
            binding,
        )?;
        let cfg = self.config();
        let lanes = cfg
            .heads
            .next_power_of_two()
            .checked_mul(cfg.tokens)
            .and_then(|x| x.checked_mul(cfg.head_dimension))
            .ok_or("attention value range shape")?;
        if (1usize.checked_shl(value_backend.num_variables() as u32)) != Some(lanes)
            || values.len() != cfg.heads * cfg.tokens * cfg.head_dimension
        {
            return Err("attention value range shape");
        }
        let mut padded = values.to_vec();
        padded.resize(lanes, 0);
        let bind = scope(binding)?;
        let bits = width(self)?;
        let (proof, range_claim) = self.config().range_strategy.prove_virtual(
            &GraphBoundary,
            value_backend,
            &padded,
            cfg.value_range.min,
            bits,
            &bind,
        )?;
        Ok((
            Proof {
                product,
                value_range: Some(proof),
            },
            Claims {
                probability,
                value: native_value_claim(self, value)?,
                value_range: TensorClaim {
                    point: range_claim.point,
                    value: range_claim.value,
                },
            },
        ))
    }
    pub fn verify_tensor(
        &self,
        output_backend: &Backend,
        value_backend: &Backend,
        output: &[i64],
        binding: &[u8],
        proof: &Proof,
    ) -> Result<Claims, &'static str> {
        let output_claim = self
            .matmul()
            .public_output_claim(output_backend, output, binding)?;
        self.verify_tensor_virtual_output(
            output_backend,
            value_backend,
            binding,
            proof,
            &output_claim,
        )
    }
    /// Verify a Context claim supplied by the downstream relation.
    pub fn verify_tensor_virtual_output(
        &self,
        output_backend: &Backend,
        value_backend: &Backend,
        binding: &[u8],
        proof: &Proof,
        output_claim: &TensorClaim,
    ) -> Result<Claims, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("attention-value");
        let (probability, value) = self.matmul().verify_tensor_virtual(
            output_backend,
            output_claim,
            binding,
            &proof.product,
        )?;
        let cfg = self.config();
        let bind = scope(binding)?;
        let bits = width(self)?;
        let range_proof = proof
            .value_range
            .as_ref()
            .ok_or("missing attention value range")?;
        let range_claim = self.config().range_strategy.verify_virtual(
            &GraphBoundary,
            value_backend,
            cfg.value_range.min,
            bits,
            range_proof,
            &bind,
        )?;
        Ok(Claims {
            probability,
            value: native_value_claim(self, value)?,
            value_range: TensorClaim {
                point: range_claim.point,
                value: range_claim.value,
            },
        })
    }
}

fn probability_context(
    backend: &Backend,
    root: &Commitment,
    claim: &TensorClaim,
    binding: &[u8],
) -> Result<zkie_core::pcs::whir::Context, &'static str> {
    use zkie_core::Transcript;
    if binding.is_empty() || claim.point.len() != backend.num_variables() {
        return Err("attention probability claim shape");
    }
    let mut ctx = backend.context();
    ctx.append(b"attention-value-probability-claim-v1", binding);
    backend
        .bind_commitment(root, &mut ctx)
        .map_err(|_| "probability commitment")?;
    ctx.append(
        b"point",
        &bincode::serialize(&claim.point).map_err(|_| "probability point")?,
    );
    ctx.append(
        b"value",
        &bincode::serialize(&claim.value).map_err(|_| "probability value")?,
    );
    Ok(ctx)
}
pub fn open_probability(
    backend: &Backend,
    root: &Commitment,
    data: zkie_core::pcs::whir::ProverData,
    claim: &TensorClaim,
    binding: &[u8],
) -> Result<zkie_core::pcs::whir::Opening, &'static str> {
    use zkie_core::protocols::opening::{OpeningBoundary, OpeningRole};
    let mut ctx = probability_context(backend, root, claim, binding)?;
    let (opening, value) = GraphBoundary.open(
        backend,
        OpeningRole::Dynamic,
        root,
        data,
        &claim.point,
        &mut ctx,
    )?;
    if value != claim.value {
        return Err("attention probability claim mismatch");
    }
    Ok(opening)
}
pub fn verify_probability(
    backend: &Backend,
    root: &Commitment,
    claim: &TensorClaim,
    binding: &[u8],
    opening: &zkie_core::pcs::whir::Opening,
) -> Result<(), &'static str> {
    use zkie_core::protocols::opening::{OpeningBoundary, OpeningRole};
    let mut ctx = probability_context(backend, root, claim, binding)?;
    GraphBoundary.verify(
        backend,
        OpeningRole::Dynamic,
        root,
        &claim.point,
        &claim.value,
        opening,
        &mut ctx,
    )
}

#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_omit_value_range(&mut self) {
        self.value_range = None;
    }
}

impl AttentionValue {
    pub fn collect_witnesses(
        &self,
        b: &Backend,
        values: &[i64],
        binding: &[u8],
    ) -> Result<(), &'static str> {
        let cfg = self.config();
        if values.len() != cfg.heads * cfg.tokens * cfg.head_dimension {
            return Err("value preparation shape");
        }
        let mut padded = values.to_vec();
        padded.resize(1usize << b.num_variables(), 0);
        self.config().range_strategy.register_virtual(
            b,
            &padded,
            cfg.value_range.min,
            width(self)?,
            &scope(binding)?,
        )
    }
}

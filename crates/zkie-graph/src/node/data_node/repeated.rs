//! Graph opening adapter for shared static repeated tensor encodings.
use super::GraphBoundary;
pub use core::Proof;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData};
use zkie_core::protocols::tensor::repeated_prefix as core;
#[allow(clippy::too_many_arguments)]
pub fn prove(
    compact: &Backend,
    tensor: &Backend,
    source: &Commitment,
    target: &Commitment,
    source_data: &ProverData,
    target_data: &ProverData,
    repeat_bits: usize,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    core::prove(
        &GraphBoundary,
        compact,
        tensor,
        source,
        target,
        source_data,
        target_data,
        repeat_bits,
        binding,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn verify(
    compact: &Backend,
    tensor: &Backend,
    source: &Commitment,
    target: &Commitment,
    repeat_bits: usize,
    binding: &[u8],
    proof: &Proof,
) -> Result<(), &'static str> {
    core::verify(
        &GraphBoundary,
        compact,
        tensor,
        source,
        target,
        repeat_bits,
        binding,
        proof,
    )
}

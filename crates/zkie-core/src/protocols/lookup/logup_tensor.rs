//! Shape-parameterized indexed lookup. Callers must independently constrain
//! valid table indices and padding, and bind all roots to the surrounding graph.
use super::logup_indexed::{self as core, Encoding};
pub use super::logup_indexed::{Data, Proof, Roots};
use crate::pcs::whir::{Backend, Scalar};
use crate::protocols::opening::OpeningBoundary;

pub fn prove(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    roots: &Roots,
    data: &Data,
    indices: &[usize],
    values: &[Scalar],
    table: &[Scalar],
) -> Result<Proof, &'static str> {
    core::prove_inner(
        boundary,
        backend,
        roots,
        data,
        indices,
        values,
        table,
        Encoding::Tensor,
    )
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    roots: &Roots,
    proof: &Proof,
) -> Result<(), &'static str> {
    core::verify_inner(boundary, backend, roots, proof, Encoding::Tensor)
}

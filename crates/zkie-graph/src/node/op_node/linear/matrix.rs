//! Graph-owned DataNode opening adapter for the field matrix relation.
use crate::node::data_node::GraphBoundary;
pub use matrix::{Data, Proof, Shape, Statement};
use zkie_core::pcs::whir::{Backend, Scalar};
use zkie_core::protocols::arithmetic::matrix;

pub fn prove(
    b: &Backend,
    s: &Statement,
    d: &Data,
    input: &[Scalar],
    weight: &[Scalar],
) -> Result<Proof, &'static str> {
    matrix::prove(&GraphBoundary, b, s, d, input, weight)
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    matrix::verify(&GraphBoundary, b, s, p)
}

/// The returned input claims are not yet authenticated; route them upstream.
pub fn prove_virtual(
    b: &Backend,
    s: &matrix::virtual_input::Statement,
    d: &matrix::virtual_input::Data,
    inputs: &[Vec<Scalar>],
    weights: &[Scalar],
) -> Result<
    (
        matrix::virtual_input::Proof,
        Vec<matrix::virtual_input::InputClaim>,
    ),
    &'static str,
> {
    matrix::virtual_input::prove(&GraphBoundary, b, s, d, inputs, weights)
}

/// The returned input claims must be closed against their producing nodes.
pub fn verify_virtual(
    b: &Backend,
    s: &matrix::virtual_input::Statement,
    p: &matrix::virtual_input::Proof,
) -> Result<Vec<matrix::virtual_input::InputClaim>, &'static str> {
    matrix::virtual_input::verify(&GraphBoundary, b, s, p)
}

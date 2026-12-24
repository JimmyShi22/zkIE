//! Graph opening adapter for the fixed-size dot product protocol.
use crate::node::data_node::GraphBoundary;
pub use core::{Data, Proof, Statement};
use zkie_core::pcs::whir::{Backend, Scalar};
use zkie_core::protocols::arithmetic::dot_product as core;
pub fn prove(
    b: &Backend,
    s: &Statement,
    d: &Data,
    l: &[Scalar],
    r: &[Scalar],
) -> Result<Proof, &'static str> {
    core::prove(&GraphBoundary, b, s, d, l, r)
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    core::verify(&GraphBoundary, b, s, p)
}

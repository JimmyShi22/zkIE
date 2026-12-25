//! Graph DataNode boundary for the reusable constant-floor relation.
use crate::node::data_node::GraphBoundary;
pub use core::{Config, Data, Proof, Roots, Witness};
use zkie_core::pcs::whir::Backend;
use zkie_core::protocols::division::constant_floor as core;

pub fn prove(
    b: &Backend,
    config: Config,
    roots: &Roots,
    data: &Data,
    witness: &Witness,
) -> Result<Proof, &'static str> {
    core::prove(&GraphBoundary, b, config, roots, data, witness)
}
pub fn verify(
    b: &Backend,
    config: Config,
    roots: &Roots,
    proof: &Proof,
) -> Result<(), &'static str> {
    core::verify(&GraphBoundary, b, config, roots, proof)
}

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

pub fn prove_virtual(
    b: &Backend,
    config: Config,
    roots: &core::VirtualRoots,
    data: &core::VirtualData,
    witness: &Witness,
    binding: &[u8],
) -> Result<
    (
        core::VirtualProof,
        zkie_core::protocols::multipoint::Evaluation,
    ),
    &'static str,
> {
    core::prove_virtual(&GraphBoundary, b, config, roots, data, witness, binding)
}
pub fn verify_virtual(
    b: &Backend,
    config: Config,
    roots: &core::VirtualRoots,
    proof: &core::VirtualProof,
    binding: &[u8],
) -> Result<zkie_core::protocols::multipoint::Evaluation, &'static str> {
    core::verify_virtual(&GraphBoundary, b, config, roots, proof, binding)
}

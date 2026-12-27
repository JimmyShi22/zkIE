#![allow(dead_code)]
//! Explicit shared Engine-managed PCS resources for tests only.
use std::sync::OnceLock;
use zkie_core::pcs::whir::{Backend, Error, Parameters};
fn resources() -> &'static zkie_engine::execution::resources::ExecutionResources {
    static RESOURCES: OnceLock<zkie_engine::execution::resources::ExecutionResources> =
        OnceLock::new();
    RESOURCES.get_or_init(|| zkie_engine::execution::resources::ExecutionResources::new(1).unwrap())
}
pub(crate) fn backend(p: Parameters) -> Result<Backend, Error> {
    let mut b = Backend::new(p)?;
    b.set_execution_pool(resources().pool());
    Ok(b)
}
pub(crate) fn backend_bound(p: Parameters, binding: Vec<u8>) -> Result<Backend, Error> {
    let mut b = Backend::new_bound(p, binding)?;
    b.set_execution_pool(resources().pool());
    Ok(b)
}

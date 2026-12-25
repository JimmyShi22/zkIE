#![allow(dead_code)]
//! Explicit shared serial PCS resources for tests only.
use std::sync::{Arc, OnceLock};
use zkie_core::pcs::whir::{Backend, Error, Parameters};
fn pool() -> Arc<rayon::ThreadPool> {
    static POOL: OnceLock<Arc<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        )
    })
    .clone()
}
pub(crate) fn backend(p: Parameters) -> Result<Backend, Error> {
    let mut b = Backend::new(p)?;
    b.set_execution_pool(pool());
    Ok(b)
}
pub(crate) fn backend_bound(p: Parameters, binding: Vec<u8>) -> Result<Backend, Error> {
    let mut b = Backend::new_bound(p, binding)?;
    b.set_execution_pool(pool());
    Ok(b)
}

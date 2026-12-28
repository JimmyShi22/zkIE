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

#[allow(dead_code)]
pub mod legacy_score_requantize;
#[allow(dead_code)]
pub mod legacy_softmax_lookup;
pub(crate) struct GraphBoundary;
impl zkie_core::protocols::opening::OpeningBoundary for GraphBoundary {
    fn open(
        &self,
        b: &Backend,
        role: zkie_core::protocols::opening::OpeningRole,
        root: &zkie_core::pcs::whir::Commitment,
        data: zkie_core::pcs::whir::ProverData,
        p: &Vec<zkie_core::pcs::whir::Scalar>,
        ctx: &mut zkie_core::pcs::whir::Context,
    ) -> Result<(zkie_core::pcs::whir::Opening, zkie_core::pcs::whir::Scalar), &'static str> {
        let kind = match role {
            zkie_core::protocols::opening::OpeningRole::Static => zkie_graph::DataKind::Static,
            zkie_core::protocols::opening::OpeningRole::Dynamic => zkie_graph::DataKind::Dynamic,
        };
        zkie_graph::node::data_node::whir_open(b, kind, root, data, p, ctx)
    }
    fn verify(
        &self,
        b: &Backend,
        role: zkie_core::protocols::opening::OpeningRole,
        root: &zkie_core::pcs::whir::Commitment,
        p: &Vec<zkie_core::pcs::whir::Scalar>,
        value: &zkie_core::pcs::whir::Scalar,
        opening: &zkie_core::pcs::whir::Opening,
        ctx: &mut zkie_core::pcs::whir::Context,
    ) -> Result<(), &'static str> {
        let kind = match role {
            zkie_core::protocols::opening::OpeningRole::Static => zkie_graph::DataKind::Static,
            zkie_core::protocols::opening::OpeningRole::Dynamic => zkie_graph::DataKind::Dynamic,
        };
        zkie_graph::node::data_node::whir_verify(b, kind, root, p, value, opening, ctx)
    }
}

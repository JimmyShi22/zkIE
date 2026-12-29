//! Request-scoped PCS execution and explicit logical polynomial registration.
pub mod config;
pub use config::PcsConfig;
pub mod registry;
pub mod runtime;
pub use registry::{
    verify_batches, GroupProof, GroupRoot, Metrics, Obligation, PolynomialId, PolynomialRegistry,
    Representation, Source,
};
pub use runtime::{BatchProof, Counts, PcsEngine};
mod collection;
pub use collection::ManifestGroup;

pub mod manifest_archive;

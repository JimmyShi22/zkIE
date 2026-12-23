//! Model contracts and generic execution mechanisms.
pub mod model;
pub use model::{LegacyModel, Model, ProvingInput};
pub mod verifier;
pub mod witness;
pub mod execution;
pub mod timing;
pub mod benchmark;
/// Restricted sequential execution over a caller-configured graph.
pub mod serial;
pub mod integer_context;

pub mod storage;

/// Execution strategy boundary for graph programs.
pub mod scheduler;

/// Four-phase timing for deterministic Models.
pub mod integer_benchmark;

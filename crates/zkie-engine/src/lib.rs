//! Model contracts and generic execution mechanisms.
pub mod model;
pub use model::{Model, ProvingInput};
pub mod execution;
pub mod metrics;
pub mod scheduler;
pub mod storage;

#[cfg(test)]
mod test_support;

pub mod pcs;

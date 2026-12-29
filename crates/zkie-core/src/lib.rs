//! Cryptographic component boundaries and reusable protocol components.
pub mod transcript;
pub use transcript::Transcript;
pub mod pcs;
pub use pcs::{OpeningProver, OpeningVerifier};
pub mod metrics;
pub mod polynomial;
pub mod protocols;

#[cfg(test)]
mod test_support;

#[cfg(feature = "research-test-hooks")]
pub mod serialization_audit;

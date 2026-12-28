//! Concrete implementations behind core commitment interfaces.
pub mod whir;

mod traits;
pub use traits::{OpeningProver, OpeningVerifier};

pub mod witness;

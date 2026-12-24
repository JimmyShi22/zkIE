mod node;
pub use node::Mul;
pub(crate) use node::{infer_bounds, MulProof};

pub mod relation;

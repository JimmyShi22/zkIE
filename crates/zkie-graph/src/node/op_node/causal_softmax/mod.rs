//! Tensor-level causal Softmax for bounded Q51 inputs.
//!
//! Compute and proof relations are separate: callers must bind configuration,
//! tables, mask, input and output to the surrounding Model and close its claims.
//! Component verification alone is not full Model acceptance.
mod compute;
pub use compute::{CausalSoftmax, Config, Output, Tables, Witness};

pub mod lookup;
pub mod maximum;
pub mod proof;
pub mod rows;
pub mod selection;

pub mod rne_score;

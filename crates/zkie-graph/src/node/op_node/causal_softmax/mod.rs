//! Tensor-level causal Softmax for bounded Q51 inputs.
//!
//! Compute and proof relations are separate: callers must bind configuration,
//! tables, mask, input and output to the surrounding Model and close its claims.
//! Component verification alone is not full Model acceptance.
mod compute;
pub use compute::{
    CausalSoftmax, Config, Output, Tables, Witness, EXP_CLIP_MAGNITUDE, PROBABILITY_FRACTION_BITS,
    SCORE_BOUND, SCORE_FRACTION_BITS,
};

pub mod lookup;
pub mod proof;
pub mod rows;

pub mod requantize;

pub mod mask;
pub mod normalization;
#[cfg(feature = "research-test-hooks")]
pub mod wide_lookup;

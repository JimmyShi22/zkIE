//! Compatibility entry points; deterministic models use the common Model trait.
//! Historical native/Hint experiments remain available in the research crate.
pub use zkie_legacy_research::{MulModel,ModelCommitments,ModelStatement,ModelProof,add_mul,
 public_linear_lookup,exact_dyadic_lookup,native_float_model,native_linear_lookup};
pub use zkie_graph::dot_product;
pub use zkie_poc_attention::attention as v13_attention_research;

pub use zkie_poc_attention::attention_graph as v13_attention_graph;

pub use zkie_poc_two_query::two_query as v13_two_query_research;

pub use zkie_poc_two_query::two_query_graph as v13_two_query_graph;

pub use zkie_poc_arithmetic::model as v13_arithmetic_research;

pub use zkie_poc_linear_lookup::model as v13_linear_lookup_research;

pub use zkie_gpt2_block::numeric as v13_block_numeric;

pub use zkie_graph::builder as v13_graph_builder;

pub use zkie_gpt2_block::model as v13_full_block_research;

/// Deterministic integer Mul/AddMul POC using the unified Model interface.
pub use zkie_poc_arithmetic::model::{Arithmetic as DeterministicArithmetic,Op as ArithmeticOp};

// Preserve the historical `-p zkie-poc-mul --lib v13_block_numeric` test filter.
#[cfg(test)]
#[path = "../../gpt2-block/src/numeric.rs"]
mod v13_block_numeric_tests;

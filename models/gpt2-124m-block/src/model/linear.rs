//! Shared static Linear commitment storage; proof relations are provided by Graph.
use std::sync::Arc;
use zkie_core::pcs::whir::Commitment;
use zkie_graph::node::op_node::linear::proof::{CommittedBias, CommittedWeights};
pub(crate) struct Commitments {
    pub weights: Vec<Commitment>,
    pub bias: Vec<Commitment>,
    pub weight_data: Option<Arc<CommittedWeights>>,
    pub bias_data: Option<CommittedBias>,
}
impl Commitments {
    pub fn public(&self) -> Self {
        Self {
            weights: self.weights.clone(),
            bias: self.bias.clone(),
            weight_data: None,
            bias_data: None,
        }
    }
}

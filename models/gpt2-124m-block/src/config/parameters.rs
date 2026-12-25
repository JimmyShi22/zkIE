//! GPT-2 Block instance parameters.
use zkie_engine::execution::resources::ExecutionResources;
use zkie_graph::node::op_node::causal_softmax::Config;

#[derive(Clone)]
pub struct ModelParameters {
    pub gamma: Vec<i64>,
    pub beta: Vec<i64>,
    pub weights: Vec<i64>,
    pub bias: Vec<i64>,
    pub exp_bits: u8,
    pub table_digest: [u8; 32],
    pub table: Vec<i64>,
    pub security: usize,
    pub pow: usize,
    pub resources: ExecutionResources,
}
impl ModelParameters {
    pub(crate) fn config(&self, tokens: usize) -> Result<Config, &'static str> {
        let tolerance = Config::recommended_tolerance_for_tokens(self.exp_bits, tokens)
            .ok_or("invalid precision")?;
        Ok(Config {
            heads: 12,
            tokens,
            score_fraction_bits: 51,
            exp_fraction_bits: self.exp_bits,
            probability_fraction_bits: 20,
            exp_clip_magnitude: 16,
            normalization_tolerance: tolerance,
            probability_error_budget_q20: Config::required_error_budget_for_tokens(
                self.exp_bits,
                tolerance,
                tokens,
            )
            .ok_or("invalid budget")?,
            output_table_sha256: self.table_digest,
        })
    }
}

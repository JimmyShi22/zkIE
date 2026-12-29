//! GPT-2 Block instance parameters.
use zkie_engine::execution::resources::ExecutionResources;
use zkie_graph::node::op_node::causal_softmax::Config;

/// Recommended output precision for this model; callers can select another checked instance.
pub const DEFAULT_PROBABILITY_BITS: u8 = 15;
pub(crate) const GPT2_HEAD_DIMENSION: usize = 64;

#[derive(Clone)]
pub struct ModelParameters {
    /// Weight/configuration publication identity; not a multi-layer scheduler.
    pub layer_index: usize,
    /// Signed Q/K range width; numerical Q24/Q51 scales are unchanged.
    pub score_operand_bits: u8,
    /// Inclusive row C upper margin above the natural Score bound.
    pub softmax_c_extra: i64,
    pub softmax_range_chunk_bits: u8,
    pub output_range_strategy: zkie_core::protocols::range::strategy::Strategy,
    pub operand_range_strategy: zkie_core::protocols::range::strategy::Strategy,
    pub softmax_rounding: zkie_core::protocols::division::constant_floor::Rounding,
    pub shared_rescale_rounding: zkie_core::protocols::division::constant_floor::Rounding,
    pub output_rescale_rounding: zkie_core::protocols::division::constant_floor::Rounding,
    pub gamma: Vec<i64>,
    pub beta: Vec<i64>,
    pub ln1_precision: super::precision::Config,
    pub ln2_gamma: Vec<i64>,
    pub ln2_beta: Vec<i64>,
    pub ln2_precision: super::precision::Config,
    pub weights: Vec<i64>,
    pub bias: Vec<i64>,
    pub output_weights: Vec<i64>,
    pub output_bias: Vec<i64>,
    pub output_precision: super::precision::OutputProjectionPrecision,
    pub mlp_output_weights: Vec<i64>,
    pub mlp_output_bias: Vec<i64>,
    pub mlp_output_precision: super::precision::LinearPrecision,
    pub mlp_weights: Vec<i64>,
    pub mlp_bias: Vec<i64>,
    pub gelu_precision: zkie_graph::node::op_node::gelu::tensor::Config,
    pub gelu_table: Vec<i64>,
    pub mlp_precision: super::precision::LinearPrecision,
    pub exp_bits: u8,
    pub exp_clip_magnitude: u8,
    pub probability_bits: u8,
    pub table_digest: [u8; 32],
    pub table: Vec<i64>,
    /// Requested WHIR security parameter, not an end-to-end security claim.
    /// Bound with pow to model, DAG and static publication identities.
    pub security: usize,
    /// WHIR grinding budget. Every derived PCS inherits this instance value.
    pub pow: usize,
    pub resources: ExecutionResources,
}
impl ModelParameters {
    pub(crate) fn attention_value_config(
        &self,
        tokens: usize,
    ) -> Result<zkie_graph::node::op_node::attention_value::Config, &'static str> {
        use zkie_graph::node::op_node::{attention_value::Config as ValueConfig, linear::Range};
        let soft = self.config(tokens)?;
        Ok(ValueConfig {
            heads: soft.heads,
            tokens,
            head_dimension: GPT2_HEAD_DIMENSION,
            probability_fraction_bits: soft.probability_fraction_bits,
            value_fraction_bits: 24,
            probability_range: Range {
                min: 0,
                max: 1 << soft.probability_fraction_bits,
            },
            range_strategy: self.operand_range_strategy,
            value_range: Range {
                min: -(1 << 27),
                max: (1 << 27) - 1,
            },
        })
    }
    pub(crate) fn config(&self, tokens: usize) -> Result<Config, &'static str> {
        let tolerance = Config::recommended_tolerance_for_precision(
            self.exp_bits,
            self.probability_bits,
            tokens,
        )
        .ok_or("invalid precision")?;
        if !(2..=29).contains(&self.score_operand_bits) {
            return Err("score operand capacity");
        }
        let magnitude = 1u128 << (self.score_operand_bits - 1);
        let score_bound = magnitude
            .checked_mul(magnitude)
            .and_then(|v| v.checked_mul(GPT2_HEAD_DIMENSION as u128))
            .and_then(u128::checked_next_power_of_two)
            .ok_or("score bound overflow")?;
        let score_bound_bits =
            u8::try_from(score_bound.trailing_zeros()).map_err(|_| "score bound width")?;
        Ok(Config {
            heads: 12,
            tokens,
            score_fraction_bits: 51,
            score_bound_bits,
            c_extra: self.softmax_c_extra,
            range_chunk_bits: self.softmax_range_chunk_bits,
            exp_fraction_bits: self.exp_bits,
            probability_fraction_bits: self.probability_bits,
            rounding: self.softmax_rounding,
            exp_clip_magnitude: self.exp_clip_magnitude,
            normalization_tolerance: tolerance,
            probability_error_budget: Config::required_error_budget_for_precision(
                self.exp_bits,
                self.probability_bits,
                tolerance,
                tokens,
            )
            .ok_or("invalid budget")?,
            output_table_sha256: self.table_digest,
        })
    }
}

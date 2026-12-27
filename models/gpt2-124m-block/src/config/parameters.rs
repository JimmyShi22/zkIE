//! GPT-2 Block instance parameters.
use zkie_engine::execution::resources::ExecutionResources;
use zkie_graph::node::op_node::causal_softmax::Config;

/// Recommended output precision for this model; callers can select another checked instance.
pub const DEFAULT_PROBABILITY_BITS: u8 = 15;

#[derive(Clone)]
pub struct ModelParameters {
    pub gamma: Vec<i64>,
    pub beta: Vec<i64>,
    pub ln1_precision: super::precision::Config,
    pub ln2_gamma: Vec<i64>,
    pub ln2_beta: Vec<i64>,
    pub ln2_precision: super::precision::Config,
    /// Optional non-default experimental fused LN2 relation.
    pub fused_ln2: Option<zkie_graph::node::op_node::layer_norm::fused_relation::Config>,
    /// Optional experimental reciprocal LN2; cannot be combined with fused_ln2.
    pub reciprocal_ln2: Option<zkie_graph::node::op_node::layer_norm::reciprocal_instance::Config>,
    pub reciprocal_ln1: Option<zkie_graph::node::op_node::layer_norm::reciprocal_instance::Config>,
    pub weights: Vec<i64>,
    pub bias: Vec<i64>,
    pub output_weights: Vec<i64>,
    pub output_bias: Vec<i64>,
    pub output_precision: super::precision::OutputProjectionPrecision,
    pub exp_bits: u8,
    pub probability_bits: u8,
    pub table_digest: [u8; 32],
    pub table: Vec<i64>,
    pub security: usize,
    pub pow: usize,
    pub resources: ExecutionResources,
}
impl ModelParameters {
    pub(crate) fn reciprocal_config(
        &self,
    ) -> Result<
        Option<zkie_graph::node::op_node::layer_norm::reciprocal_instance::Config>,
        &'static str,
    > {
        if self.reciprocal_ln2.is_some() && self.fused_ln2.is_some() {
            return Err("conflicting LN2 configurations");
        }
        if let Some(c) = self.reciprocal_ln2 {
            zkie_graph::node::op_node::layer_norm::reciprocal_instance::Frozen::new(c)?;
        }
        Ok(self.reciprocal_ln2)
    }
    pub(crate) fn fused_config(
        &self,
        bucket: usize,
    ) -> Result<Option<zkie_graph::node::op_node::layer_norm::fused_relation::Config>, &'static str>
    {
        self.fused_ln2
            .map(|mut c| {
                if !bucket.is_power_of_two() {
                    return Err("fused bucket");
                }
                c.token_bits = bucket.trailing_zeros() as u8;
                c.validate()?;
                Ok(c)
            })
            .transpose()
    }
    pub(crate) fn attention_value_config(
        &self,
        tokens: usize,
    ) -> Result<zkie_graph::node::op_node::attention_value::Config, &'static str> {
        use zkie_graph::node::op_node::{attention_value::Config as ValueConfig, linear::Range};
        let soft = self.config(tokens)?;
        Ok(ValueConfig {
            heads: soft.heads,
            tokens,
            head_dimension: 64,
            probability_fraction_bits: soft.probability_fraction_bits,
            value_fraction_bits: 24,
            probability_range: Range {
                min: 0,
                max: 1 << soft.probability_fraction_bits,
            },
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
        Ok(Config {
            heads: 12,
            tokens,
            score_fraction_bits: 51,
            exp_fraction_bits: self.exp_bits,
            probability_fraction_bits: self.probability_bits,
            exp_clip_magnitude: 16,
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

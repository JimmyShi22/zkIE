//! Construct one bucket and its configured operator instances.
use super::*;

impl ModelParameters {
    pub(super) fn bind_ln2_dag(
        &self,
        _bucket: usize,
        original: (
            zkie_graph::numeric::contract::ProofDagId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
        ),
    ) -> Result<
        (
            zkie_graph::numeric::contract::ProofDagId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
            zkie_graph::NodeId,
        ),
        &'static str,
    > {
        let mut bound = original;
        let mut digest = Sha256::new();
        digest.update(b"zkie-pcs-engine-logup-gkr-v4");
        digest
            .update(bincode::serialize(&self.resources.pcs_config()).expect("PCS grouping config"));
        digest.update(bound.0 .0);
        bound.0 .0 = digest.finalize().into();
        Ok(bound)
    }
    pub(crate) fn build_component(
        &self,
        tokens: usize,
    ) -> Result<soft::CausalSoftmaxComponent, &'static str> {
        let mut component = soft::CausalSoftmaxComponent::new(
            self.gamma.clone(),
            self.beta.clone(),
            self.weights.clone(),
            self.bias.clone(),
            tokens,
            self.security,
            self.pow,
            self.config(tokens)?,
            self.table.clone(),
            &self.resources,
        )?;
        component.score.set_ln1_precision(self.ln1_precision)?;
        component.score.set_operand_bits(self.score_operand_bits)?;
        component
            .score
            .set_range_strategy(self.operand_range_strategy)?;
        component.score.enable_virtual_ln_inputs()?;
        Ok(component)
    }
    pub(crate) fn verifier_component(
        &self,
        tokens: usize,
        c: &soft::Commitments,
    ) -> Result<soft::CausalSoftmaxComponent, &'static str> {
        let mut component = soft::CausalSoftmaxComponent::verifier(
            self.gamma.clone(),
            self.beta.clone(),
            self.weights.clone(),
            self.bias.clone(),
            tokens,
            self.security,
            self.pow,
            self.config(tokens)?,
            self.table.clone(),
            c.qkv_dag_id(),
            c.score_dag_id(),
            c.dag_id(),
            &self.resources,
        )?;
        component.score.set_ln1_precision(self.ln1_precision)?;
        component.score.set_operand_bits(self.score_operand_bits)?;
        component
            .score
            .set_range_strategy(self.operand_range_strategy)?;
        component.score.enable_virtual_ln_inputs()?;
        Ok(component)
    }
}
impl Gpt2Block {
    pub fn new(p: &ModelParameters, length: usize) -> Result<Self, &'static str> {
        let bucket = bucket_set()?.select(length)?;
        let softmax = p.build_component(bucket)?;
        let projection = projection::Component::new(
            bucket,
            u64::from(p.config(bucket)?.normalization_tolerance),
            p.attention_value_config(bucket)?,
            p.output_precision,
            p.output_weights.clone(),
            p.output_bias.clone(),
            softmax.score.value_backend(),
        )?;
        let residual =
            crate::model::residual::Residual::new(bucket, &projection.op, p.ln1_precision)?;
        let ln2 = crate::model::ln2::Component::new(
            p.ln2_gamma.clone(),
            p.ln2_beta.clone(),
            bucket,
            residual.output_fraction,
            p.ln2_precision,
            p.shared_rescale_rounding,
            p.security,
            p.pow,
            &p.resources,
        )?;
        let mlp = crate::model::mlp::Component::new(
            bucket,
            p.ln2_precision,
            p.mlp_precision,
            p.mlp_weights.clone(),
            p.mlp_bias.clone(),
            &p.ln2_beta,
            softmax.score.value_backend(),
        )?;
        if p.gelu_precision.source_fraction_bits != p.mlp_precision.output_fraction_bits
            || i128::from(p.gelu_precision.input_abs_bound) < mlp.op.bounds().output_abs as i128
        {
            return Err("GELU upstream capacity");
        }
        let gelu = crate::model::gelu::Component::new(
            bucket,
            p.mlp_bias.len(),
            1024,
            p.gelu_precision,
            p.gelu_table.clone(),
            mlp.padding_row(),
            softmax.score.value_backend(),
        )?;
        if p.mlp_output_precision.input_fraction_bits != p.gelu_precision.output_fraction_bits {
            return Err("MLP output input precision");
        }
        let mlp_output = crate::model::mlp::Component::from_contract(
            bucket,
            p.mlp_output_precision,
            p.mlp_output_weights.clone(),
            p.mlp_output_bias.clone(),
            gelu.padding_row(),
            p.gelu_precision.output_abs_bound()?,
            10,
            "mlp-output-projection",
            softmax.score.value_backend(),
        )?;
        let block_output = crate::model::block_output::Component::new(
            bucket,
            &mlp_output,
            p.ln2_precision.fx as u8,
            p.output_rescale_rounding,
            p.output_range_strategy,
            crate::config::input_min(p.ln2_precision),
            -crate::config::input_min(p.ln2_precision) - 1,
            softmax.score.value_backend(),
        )?;
        let soft::CausalSoftmaxComponent {
            state: softmax,
            score,
        } = softmax;
        let crate::model::attention_score::AttentionScoreComponent { state: score, qkv } = score;
        let crate::model::qkv::ProjectionComponent {
            state: qkv,
            ln: ln1,
        } = qkv;
        Ok(Self {
            publication_pcs: std::sync::Mutex::new(None),
            bucket,
            timings: std::sync::Mutex::new(Vec::new()),
            ln1,
            qkv,
            score,
            softmax,
            attention: AttentionValue::new(p.attention_value_config(bucket)?)?,
            projection,
            residual,
            ln2,
            mlp,
            gelu,
            mlp_output,
            block_output,
            parameters: p.clone(),
            approved: None,
        })
    }
}

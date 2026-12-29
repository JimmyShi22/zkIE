//! Commit the configured static parameters and publish the bucket identity.
use super::*;

impl Gpt2Block {
    pub(super) fn commit_model(&self) -> Result<Commitments, &'static str> {
        let _publication = self.publication_scope()?;
        let t = std::time::Instant::now();
        let table = self.frontend().prepare_exp_table()?;
        let mut graph = self.frontend().commit_reusing_exp_table(&table)?;
        self.record("commit_with_table", t);
        let projection = self.projection.commit()?;
        let ln2 = self.ln2.commit()?;
        let started = std::time::Instant::now();
        let mlp = self.mlp.commit()?;
        self.record("mlp_commit", started);
        let started = std::time::Instant::now();
        let gelu = self.gelu.commit()?;
        self.record("gelu_commit", started);
        let started = std::time::Instant::now();
        let mlp_output = self.mlp_output.commit()?;
        self.record("mlp_output_commit", started);
        let (dag, residual_node, gelu_node, shared_node, rounded_node) =
            self.parameters.bind_ln2_dag(
                self.bucket,
                self.frontend().output_projection_dag(
                    &graph,
                    self.parameters.attention_value_config(self.bucket)?,
                    &self.projection.op,
                    self.projection.precision,
                    &projection.weights,
                    &projection.bias,
                    self.parameters.ln2_precision,
                    self.parameters.shared_rescale_rounding,
                    &ln2,
                    crate::graph::linear::Instance {
                        output_rounding: self.parameters.output_rescale_rounding,
                        output_range_strategy: self.parameters.output_range_strategy,
                        op: &self.mlp.op,
                        weights: &mlp.weights,
                        bias: &mlp.bias,
                        activation: (self.parameters.gelu_precision, &gelu.root),
                        projection: Some((
                            &self.mlp_output.op,
                            &mlp_output.weights,
                            &mlp_output.bias,
                        )),
                    },
                )?,
            )?;
        let id = identity(
            &self.parameters,
            self.bucket,
            &graph,
            &projection,
            &ln2,
            &mlp,
            &gelu,
            &mlp_output,
            dag,
        )?;
        graph.set_publication(id.0);
        Ok(Commitments {
            bucket: self.bucket,
            graph,
            projection,
            ln2,
            mlp,
            gelu,
            mlp_output,
            gelu_node,
            shared_node,
            rounded_node,
            residual_node,
            dag,
            identity: id,
        })
    }
}

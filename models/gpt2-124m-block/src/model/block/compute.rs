//! Forward integer execution and witness retention.
use super::*;

impl Gpt2Block {
    pub(super) fn compute_model(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<(Output, Witness), &'static str> {
        let _publication = self.publication_scope()?;
        self.check_request(input, c)?;
        self.frontend().check(&c.graph)?;
        let start = std::time::Instant::now();
        let padded = soft::pad_input(input, self.frontend().node.config().tokens)?;
        let (score_output, score) = self
            .frontend()
            .score
            .compute_component(&padded, &c.graph.score)?;
        let (output, softmax) = self.frontend().node.compute_with_length(
            &score_output.0,
            Tables {
                output: &self.frontend().output_table,
            },
            input.0.len(),
        )?;
        self.record("inference", start);
        let values = score.value_native(self.bucket)?;
        let probabilities = output.0;
        let av_start = std::time::Instant::now();
        let result = self
            .attention
            .compute(&probabilities, &values, input.0.len())?;
        self.record("attention_value_inference", av_start);
        let projection_start = std::time::Instant::now();
        let projected = self.projection.compute(&result, input.0.len())?;
        self.frontend()
            .record("output_projection_inference", projection_start);
        let residual_start = std::time::Instant::now();
        let residual_output = self.residual.compute(input, &projected)?;
        self.record("residual_inference", residual_start);
        let ln2_start = std::time::Instant::now();
        let (_ln2_output, ln2) = self.ln2.compute(&residual_output, input.0.len(), &c.ln2)?;
        self.record("ln2_inference", ln2_start);
        let started = std::time::Instant::now();
        let mlp_output = self.mlp.compute(&ln2.output.0, input.0.len())?;
        self.record("mlp_inference", started);
        let started = std::time::Instant::now();
        let raw_mlp = self.mlp.internal_output(&mlp_output, input.0.len())?;
        let (gelu_output, gelu) = self.gelu.compute(&raw_mlp, input.0.len())?;
        self.record("gelu_inference", started);
        let started = std::time::Instant::now();
        let gelu_raw = self
            .gelu
            .internal(&gelu_output, input.0.len())?
            .chunks_exact(self.parameters.mlp_bias.len())
            .map(|r| r.to_vec())
            .collect::<Vec<_>>();
        let projected_output = self.mlp_output.compute(&gelu_raw, input.0.len())?;
        self.record("mlp_output_inference", started);
        let started = std::time::Instant::now();
        let raw = self
            .mlp_output
            .internal_output(&projected_output, input.0.len())?;
        let (final_output, block_output) =
            self.block_output.compute(&ln2.input, raw, input.0.len())?;
        self.record("block_output_inference", started);
        let inner = soft::Witness {
            score_output,
            score,
            softmax,
        };
        Ok((
            Output(final_output),
            Witness {
                inner,
                probabilities,
                values,
                context: result,
                projected,
                residual_output,
                ln2,
                gelu,
                gelu_raw,
                block_output,
            },
        ))
    }
}

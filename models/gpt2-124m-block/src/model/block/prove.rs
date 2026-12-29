//! Dynamic witness registration and reverse claim execution.
use super::*;

impl Gpt2Block {
    pub(super) fn collect_dynamic(
        &self,
        input: &Input,
        w: &Witness,
        bind: &[u8],
    ) -> Result<(), &'static str> {
        self.attention.collect_witnesses(
            self.frontend().score.value_backend(),
            &w.values,
            &bind,
        )?;
        self.ln1.collect_witnesses(w.inner.score.ln1_witness()?)?;
        self.block_output
            .collect_witnesses(&w.block_output, &bind)?;
        self.ln2.collect_witnesses(&w.ln2, &bind)?;
        self.gelu.collect_witnesses(&w.gelu, input.0.len(), &bind)?;
        self.frontend()
            .collect_witnesses(&w.inner, input.0.len(), &bind)?;
        Ok(())
    }
    pub(super) fn prove_model(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<Proof, &'static str> {
        let _publication = self.publication_scope()?;
        self.check_request(input, c)?;
        let (expected, w) = execution.values();
        let bind = request_binding(input, expected, c);
        let pcs = execution
            .pcs_session_with_config(bind.clone(), self.parameters.resources.pcs_config())?;
        let pcs_scope = pcs.enter();
        let started = std::time::Instant::now();
        self.collect_dynamic(input, w, &bind)?;
        pcs.seal_registered()?;
        let pcs_manifest = pcs.manifest()?;
        self.record("global_witness_commit", started);
        let backend = self.frontend().score.value_backend();
        let started = std::time::Instant::now();
        let (block_output, projection_claims, skip_claims) = self.block_output.prove(
            &w.block_output,
            &w.ln2.input,
            &expected.0,
            input.0.len(),
            &bind,
            c.rounded_node,
        )?;
        self.record("block_output_prove", started);
        let started = std::time::Instant::now();
        let (mlp_output, gelu_claims) =
            self.mlp_output
                .prove_claims(&c.mlp_output, &w.gelu_raw, &projection_claims, &bind)?;

        self.record("mlp_output_prove", started);
        let started = std::time::Instant::now();
        let (gelu, mlp_claims) = self.gelu.prove_claims(
            &c.gelu,
            &w.gelu,
            &gelu_claims,
            input.0.len(),
            &bind,
            c.gelu_node,
        )?;
        self.record("gelu_prove", started);
        let started = std::time::Instant::now();
        let (mlp, ln2_claims) =
            self.mlp
                .prove_claims(&c.mlp, &w.ln2.output.0, &mlp_claims, &bind)?;
        self.record("mlp_prove", started);
        let ln2_start = std::time::Instant::now();
        let (ln2, residual_claim) = self.ln2.prove_claims_with_skip(
            &c.ln2,
            &w.residual_output,
            &ln2_claims,
            &w.ln2,
            &bind,
            c.residual_node,
            &skip_claims,
            c.shared_node,
        )?;
        self.record("ln2_prove", ln2_start);
        let t = std::time::Instant::now();
        let (projection, context_claim) = self.projection.prove(
            &c.projection,
            &w.context,
            &w.projected,
            &self.residual,
            input,
            &w.residual_output,
            input.0.len(),
            &bind,
            Some(&residual_claim),
        )?;
        self.record("output_projection_prove", t);
        let av_start = std::time::Instant::now();
        let (attention, claims) = self.attention.prove_tensor_virtual_output(
            backend,
            backend,
            &w.probabilities,
            &w.values,
            &w.context,
            input.0.len(),
            &bind,
            &context_claim,
        )?;
        self.record("attention_value_prove", av_start);
        let v_claims = [claims.value, claims.value_range];
        let inner = self.frontend().prove_relation_virtual_with_v(
            input,
            &c.graph,
            &Output(w.probabilities.clone()),
            &w.inner,
            &v_claims,
            &bind,
            &claims.probability,
        )?;
        drop(pcs_scope);
        let pcs_started = std::time::Instant::now();
        let (pcs_batches, pcs_counts) = pcs.finish_prover()?;
        self.record("pcs_batch_prove", pcs_started);
        #[cfg(feature = "research-test-hooks")]
        eprintln!("pcs_engine_prove={pcs_counts:?}");
        #[cfg(not(feature = "research-test-hooks"))]
        let _ = pcs_counts;
        Ok(Proof {
            pcs_manifest,
            pcs_batches,
            bucket: self.bucket,
            length: input.0.len(),
            identity: c.identity.0,
            inner,
            attention: Some(attention),
            projection: Some(projection),
            ln2: Some(ln2),
            mlp: Some(mlp),
            gelu: Some(gelu),
            mlp_output: Some(mlp_output),
            block_output: Some(block_output),
        })
    }
}

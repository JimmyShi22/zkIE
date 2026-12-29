//! Verification through the existing reverse execution path.
use super::*;

impl Gpt2Block {
    pub(super) fn verify_model(
        &self,
        s: &Statement,
        c: &Commitments,
        p: &Proof,
    ) -> Result<(), &'static str> {
        let _publication = self.publication_scope()?;
        self.check_request(&s.input, c)?;
        if self.approved != Some(c.identity)
            || p.identity != c.identity.0
            || p.bucket != self.bucket
            || p.length != s.input.0.len()
        {
            return Err("unapproved bucket proof");
        }
        let bind = request_binding(&s.input, &s.output, c);
        let pcs = zkie_engine::pcs::PcsEngine::with_config(
            bind.clone(),
            self.parameters.resources.pcs_config(),
        )?;
        pcs.install_manifest(&p.pcs_manifest)?;
        let pcs_scope = pcs.enter();
        let backend = self.frontend().score.value_backend();
        let started = std::time::Instant::now();
        let (projection_claims, skip_claims) = self.block_output.verify(
            p.block_output
                .as_ref()
                .ok_or("missing Block output proof")?,
            &s.output.0,
            s.input.0.len(),
            &bind,
            c.rounded_node,
        )?;
        self.record("block_output_verify", started);
        let started = std::time::Instant::now();
        let gelu_claims = self.mlp_output.verify_claims(
            &c.mlp_output,
            &projection_claims,
            &bind,
            p.mlp_output.as_ref().ok_or("missing MLP output proof")?,
        )?;

        self.record("mlp_output_verify", started);
        let started = std::time::Instant::now();
        let mlp_claims = self.gelu.verify_claims(
            &c.gelu,
            &gelu_claims,
            s.input.0.len(),
            &bind,
            p.gelu.as_ref().ok_or("missing GELU proof")?,
            c.gelu_node,
        )?;
        self.record("gelu_verify", started);
        let started = std::time::Instant::now();
        let ln2_claims = self.mlp.verify_claims(
            &c.mlp,
            &mlp_claims,
            &bind,
            p.mlp.as_ref().ok_or("missing MLP proof")?,
        )?;
        self.record("mlp_verify", started);
        let ln2_start = std::time::Instant::now();
        let residual_claim = self.ln2.verify_claims_with_skip(
            &c.ln2,
            &ln2_claims,
            p.ln2.as_ref().ok_or("missing ln2 proof")?,
            &bind,
            c.residual_node,
            &skip_claims,
            c.shared_node,
        )?;
        self.record("ln2_verify", ln2_start);
        let t = std::time::Instant::now();
        let context_claim = self.projection.verify(
            &c.projection,
            &self.residual,
            &s.input,
            &s.output.0,
            s.input.0.len(),
            &bind,
            p.projection
                .as_ref()
                .ok_or("missing output projection proof")?,
            Some(&residual_claim),
        )?;
        self.record("output_projection_verify", t);
        let av_start = std::time::Instant::now();
        let claims = self.attention.verify_tensor_virtual_output(
            backend,
            backend,
            &bind,
            p.attention
                .as_ref()
                .ok_or("missing attention value proof")?,
            &context_claim,
        )?;
        self.record("attention_value_verify", av_start);
        let v_claims = [claims.value, claims.value_range];
        self.frontend().verify_relation_virtual_with_v(
            &s.input,
            &c.graph,
            &p.inner,
            &v_claims,
            &bind,
            &claims.probability,
        )?;
        drop(pcs_scope);
        let started = std::time::Instant::now();
        let counts = pcs.finish_verifier(&p.pcs_batches)?;
        self.record("pcs_batch_verify", started);
        #[cfg(feature = "research-test-hooks")]
        eprintln!("pcs_engine_verify={counts:?}");
        #[cfg(not(feature = "research-test-hooks"))]
        let _ = counts;
        Ok(())
    }
}

//! LayerNorm proof and claim routing.
use super::*;

impl LayerNormComponent {
    /// Prove claims from a downstream operator using the matching LN inference context.
    pub fn prove_output_claims(
        &self,
        input: &Input,
        c: &Commitments,
        execution: &zkie_engine::execution::context::Context<Output, Witness>,
        claims: &OutputClaims,
    ) -> Result<Proof, &'static str> {
        let (_, witness) = execution
            .for_request(&self.request_key_for_test(input, c)?)
            .ok_or("request context")?;
        self.prove_output_witness(input, c, witness, claims)
    }

    pub(crate) fn prove_output_witness(
        &self,
        input: &Input,
        c: &Commitments,
        witness: &Witness,
        claims: &OutputClaims,
    ) -> Result<Proof, &'static str> {
        if self.virtual_inputs {
            let binding = self.public_input_binding(input, c)?;
            let (proof, pending) =
                self.prove_virtual_output(input, c, witness, claims, &binding)?;
            self.close_public_inputs(input, &pending)?;
            Ok(proof)
        } else {
            self.prove_output_witness_with_data(input, c, witness, claims)
                .map(|(proof, _)| proof)
        }
    }

    pub(crate) fn prove_output_witness_with_data(
        &self,
        input: &Input,
        c: &Commitments,
        witness: &Witness,
        claims: &OutputClaims,
    ) -> Result<(Proof, BTreeMap<String, ProverData>), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("layer-norm");
        self.check(c)?;
        if witness.a.len() != self.layout.tokens
            || witness.b.len() != self.layout.tokens
            || witness.tables.len() != self.kinds().len()
        {
            return Err("witness shape");
        }
        let dynamic = self.dynamic_values(input, witness);
        let (mut roots, mut data) = (BTreeMap::new(), BTreeMap::new());
        let names = self.names();
        for name in &names {
            let b = self.terminal_backend(name)?;
            let values = self.padded_terminal(name, dynamic.get(name).ok_or("dynamic")?)?;
            let (r, d) = b
                .commit(&vals(&values), &mut b.context())
                .map_err(|_| "dynamic commit")?;
            roots.insert(name.clone(), r);
            data.insert(name.clone(), d);
        }
        let mut ranges = Vec::new();
        for name in &names {
            let (min, width) = self.range_config(name);
            let b = self.terminal_backend(name)?;
            let values = self.padded_terminal(name, &dynamic[name])?;
            ranges.push(zkie_graph::node::data_node::range_adapter::prove(
                &b,
                &roots[name],
                data[name].clone(),
                &values,
                min,
                width,
            )?);
        }
        let static_data = c.data.as_ref().ok_or("static opening data")?;
        let proofs = self.dispatch_tensor(zkie_graph::plan::execution::Phase::Prove, |op| {
            op.prove_claims(
                &self.backend,
                &c.specs,
                &roots,
                &c.roots,
                &data,
                static_data,
                &witness.tables,
                claims,
                |kind, p, s, phase| self.drive(kind, p, s, phase),
            )
        })?;
        Ok((
            Proof {
                dag: c.dag.0,
                dynamic: roots,
                ranges,
                graphs: proofs,
                virtual_graphs: None,
            },
            data,
        ))
    }

    fn public_input_binding(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<Vec<u8>, &'static str> {
        use sha2::{Digest, Sha256};
        self.input_ok(input)?;
        let mut h = Sha256::new();
        h.update(b"layer-norm-public-input-v1");
        h.update(c.dag.0);
        for row in &input.0 {
            for value in row {
                h.update(value.to_le_bytes());
            }
        }
        Ok(h.finalize().to_vec())
    }

    fn close_public_inputs(
        &self,
        input: &Input,
        pending: &OutputClaims,
    ) -> Result<(), &'static str> {
        self.input_ok(input)?;
        if pending.len() != self.layout.chunks {
            return Err("public input claim count");
        }
        let tables = self.packed(input);
        for (chunk, group) in pending.iter().enumerate() {
            if group.is_empty() {
                return Err("public input claim");
            }
            let table = tables.get(&format!("x{chunk}")).ok_or("public input")?;
            for claim in group {
                let value = zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| {
                    scalar(table[i])
                })?;
                if claim.value != value {
                    return Err("public input claim");
                }
            }
        }
        Ok(())
    }

    /// Return input obligations to the enclosing producer for closure.
    pub(crate) fn prove_virtual_output(
        &self,
        input: &Input,
        c: &Commitments,
        witness: &Witness,
        claims: &OutputClaims,
        binding: &[u8],
    ) -> Result<(Proof, OutputClaims), &'static str> {
        if !self.virtual_inputs {
            return Err("layer norm input mode");
        }
        self.input_ok(input)?;
        self.check(c)?;
        if witness.a.len() != self.layout.tokens
            || witness.b.len() != self.layout.tokens
            || witness.tables.len() != self.kinds().len()
        {
            return Err("witness shape");
        }
        let dynamic = self.dynamic_values(input, witness);
        let (mut roots, mut data, mut ranges) = (BTreeMap::new(), BTreeMap::new(), Vec::new());
        for name in ["a", "b"] {
            let backend = self.terminal_backend(name)?;
            let values = self.padded_terminal(name, dynamic.get(name).ok_or("dynamic")?)?;
            let (root, opening) = backend
                .commit_ready_named(&self.auxiliary_source(witness, name)?, &[vals(&values)])
                .map_err(|_| "LN auxiliary commitment")?
                .pop()
                .ok_or("LN auxiliary")?;
            let (min, width) = self.range_config(name);
            ranges.push(zkie_graph::node::data_node::range_adapter::prove(
                &backend,
                &root,
                opening.clone(),
                &values,
                min,
                width,
            )?);
            roots.insert(name.to_owned(), root);
            data.insert(name.to_owned(), opening);
        }
        let static_data = c.data.as_ref().ok_or("static opening data")?;
        let (graphs, pending) =
            self.dispatch_tensor(zkie_graph::plan::execution::Phase::Prove, |op| {
                let (proof, pending, coverage) = op.prove_virtual_inputs(
                    &self.backend,
                    &c.specs,
                    &roots,
                    &c.roots,
                    &data,
                    static_data,
                    &witness.tables,
                    claims,
                    binding,
                    |kind, p, s, phase| self.drive(kind, p, s, phase),
                )?;
                Ok(((proof, pending), coverage))
            })?;
        Ok((
            Proof {
                dag: c.dag.0,
                dynamic: roots,
                ranges,
                graphs: Vec::new(),
                virtual_graphs: Some(graphs),
            },
            pending,
        ))
    }

    /// Verify local relations; caller must close the returned input obligations.
    pub(crate) fn verify_virtual_output(
        &self,
        c: &Commitments,
        proof: &Proof,
        claims: &OutputClaims,
        binding: &[u8],
    ) -> Result<OutputClaims, &'static str> {
        if !self.virtual_inputs {
            return Err("layer norm input mode");
        }
        self.check(c)?;
        if self.approved != Some(c.dag)
            || proof.dag != c.dag.0
            || !proof.graphs.is_empty()
            || proof.dynamic.len() != 2
            || proof.ranges.len() != 2
        {
            return Err("proof identity");
        }
        for (name, range) in ["a", "b"].iter().zip(&proof.ranges) {
            let (min, width) = self.range_config(name);
            zkie_graph::node::data_node::range_adapter::verify(
                &self.terminal_backend(name)?,
                proof.dynamic.get(*name).ok_or("dynamic root")?,
                min,
                width,
                range,
            )?;
        }
        self.dispatch_tensor(zkie_graph::plan::execution::Phase::Verify, |op| {
            let (pending, coverage) = op.verify_virtual_inputs(
                &self.backend,
                &c.specs,
                &proof.dynamic,
                &c.roots,
                claims,
                binding,
                proof.virtual_graphs.as_ref().ok_or("virtual graphs")?,
                |kind, p, s, phase| self.drive(kind, p, s, phase),
            )?;
            Ok((pending, coverage))
        })
    }

    /// Verify downstream claims and close each through the LN graph.
    pub fn verify_output_claims(
        &self,
        input: &Input,
        c: &Commitments,
        p: &Proof,
        claims: &OutputClaims,
    ) -> Result<(), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("layer-norm");
        self.input_ok(input)?;
        if self.virtual_inputs {
            let binding = self.public_input_binding(input, c)?;
            let pending = self.verify_virtual_output(c, p, claims, &binding)?;
            return self.close_public_inputs(input, &pending);
        }
        self.check(c)?;
        let names = self.names();
        let kinds = self.kinds();
        if self.approved != Some(c.dag)
            || p.dag != c.dag.0
            || p.graphs.len() != kinds.len()
            || p.ranges.len() != names.len()
            || p.dynamic.len() != names.len()
        {
            return Err("proof identity");
        }
        for (name, v) in self.packed(input) {
            let (r, _) = self
                .backend
                .commit(&vals(&v), &mut self.backend.context())
                .map_err(|_| "input commitment")?;
            if p.dynamic.get(&name) != Some(&r) {
                return Err("input root");
            }
        }
        self.verify_output_claims_linked(
            c,
            p,
            claims,
            &(0..self.layout.chunks)
                .map(|i| p.dynamic.get(&format!("x{i}")).cloned().ok_or("input root"))
                .collect::<Result<Vec<_>, _>>()?,
        )
    }

    /// The caller must independently authenticate each supplied input root
    /// against its producer before accepting this linked verification.
    pub(crate) fn verify_output_claims_linked(
        &self,
        c: &Commitments,
        p: &Proof,
        claims: &OutputClaims,
        linked_roots: &[Commitment],
    ) -> Result<(), &'static str> {
        self.check(c)?;
        let names = self.names();
        let kinds = self.kinds();
        if self.approved != Some(c.dag)
            || p.dag != c.dag.0
            || p.graphs.len() != kinds.len()
            || p.ranges.len() != names.len()
            || p.dynamic.len() != names.len()
            || linked_roots.len() != self.layout.chunks
            || linked_roots
                .iter()
                .enumerate()
                .any(|(i, root)| p.dynamic.get(&format!("x{i}")) != Some(root))
        {
            return Err("linked ln input roots");
        }
        for (name, range) in names.iter().zip(&p.ranges) {
            let (min, width) = self.range_config(name);
            let b = self.terminal_backend(name)?;
            zkie_graph::node::data_node::range_adapter::verify(
                &b,
                p.dynamic.get(name).ok_or("dynamic root")?,
                min,
                width,
                range,
            )?;
        }
        self.dispatch_tensor(zkie_graph::plan::execution::Phase::Verify, |op| {
            let coverage = op.verify_claims(
                &self.backend,
                &c.specs,
                &p.dynamic,
                &c.roots,
                claims,
                &p.graphs,
                |kind, p, s, phase| self.drive(kind, p, s, phase),
            )?;
            Ok(((), coverage))
        })
    }
}

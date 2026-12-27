use super::*;
impl LayerNorm {
    pub fn prove<F>(
        &self,
        b: &zkie_core::pcs::whir::Backend,
        specs: &[CompiledSpec],
        dynamic_roots: &BTreeMap<String, zkie_core::pcs::whir::Commitment>,
        static_roots: &BTreeMap<String, zkie_core::pcs::whir::Commitment>,
        dynamic_data: &BTreeMap<String, zkie_core::pcs::whir::ProverData>,
        static_data: &BTreeMap<String, zkie_core::pcs::whir::ProverData>,
        tables: &[std::collections::HashMap<Slot, Vec<zkie_core::pcs::whir::Scalar>>],
        expected: &[Vec<zkie_core::pcs::whir::Scalar>],
        drive: F,
    ) -> Result<(Vec<Vec<u8>>, Coverage), &'static str>
    where
        F: Sync
            + for<'a> Fn(
                Kind,
                &crate::plan::execution::Program<crate::plan::runtime::State<'a>, &'static str>,
                &mut crate::plan::runtime::State<'a>,
                crate::plan::execution::Phase,
            ) -> Result<(), &'static str>,
    {
        let kinds = self.kinds();
        if [specs.len(), tables.len(), expected.len()] != [kinds.len(); 3] {
            return Err("tensor shape");
        }
        // Subproof transcripts are independent after the common, authenticated
        // inputs are fixed. Each worker builds and closes a complete internal plan.
        let out = std::thread::scope(|scope| -> Result<Vec<(Kind, Vec<u8>)>, &'static str> {
            let mut workers = Vec::new();
            let drive = &drive;
            for (i, kind) in kinds.into_iter().enumerate() {
                workers.push(
                    scope.spawn(move || -> Result<(Kind, Vec<u8>), &'static str> {
                        let built = self.plan(kind, Some(&specs[i]))?;
                        if tables[i].get(&built.root) != Some(&expected[i]) {
                            return Err("tensor output");
                        }
                        let roots = roots(&built.slots, dynamic_roots, static_roots)?;
                        let mut openings = std::collections::HashMap::new();
                        for (name, slot) in &built.slots {
                            if is_public_constant(name) {
                                continue;
                            }
                            openings.insert(
                                *slot,
                                dynamic_data
                                    .get(name)
                                    .or_else(|| static_data.get(name))
                                    .ok_or("tensor opening")?
                                    .clone(),
                            );
                        }
                        let w = crate::plan::runtime::Witness {
                            tables: tables[i].iter().map(|(s, v)| (*s, v.as_slice())).collect(),
                            openings,
                        };
                        let proof = built
                            .plan
                            .prove(b, &roots, w, &expected[i], |p, s, phase| {
                                drive(kind, p, s, phase)
                            })?
                            .to_bytes()?;
                        Ok((kind, proof))
                    }),
                );
            }
            workers
                .into_iter()
                .map(|w| w.join().map_err(|_| "tensor worker panic")?)
                .collect()
        })?;
        let (completed, proofs): (Vec<_>, Vec<_>) = out.into_iter().unzip();
        Ok((proofs, self.coverage(specs, &completed)?))
    }

    /// Prove output claims supplied by a downstream consumer. Mean and scale
    /// continue to use their zero public constraints.
    pub fn prove_claims<F>(
        &self,
        b: &zkie_core::pcs::whir::Backend,
        specs: &[CompiledSpec],
        dynamic_roots: &BTreeMap<String, zkie_core::pcs::whir::Commitment>,
        static_roots: &BTreeMap<String, zkie_core::pcs::whir::Commitment>,
        dynamic_data: &BTreeMap<String, zkie_core::pcs::whir::ProverData>,
        static_data: &BTreeMap<String, zkie_core::pcs::whir::ProverData>,
        tables: &[std::collections::HashMap<Slot, Vec<zkie_core::pcs::whir::Scalar>>],
        claims: &[Vec<
            crate::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>,
        >],
        mut drive: F,
    ) -> Result<(Vec<Vec<u8>>, Coverage), &'static str>
    where
        F: for<'a> FnMut(
            Kind,
            &crate::plan::execution::Program<crate::plan::runtime::State<'a>, &'static str>,
            &mut crate::plan::runtime::State<'a>,
            crate::plan::execution::Phase,
        ) -> Result<(), &'static str>,
    {
        let kinds = self.kinds();
        if specs.len() != kinds.len()
            || tables.len() != kinds.len()
            || claims.len() != self.layout.chunks
        {
            return Err("tensor claim shape");
        }
        let mut out = Vec::new();
        let mut completed = Vec::new();
        for (i, kind) in kinds.into_iter().enumerate() {
            let built = self.plan(kind, Some(&specs[i]))?;
            let roots = roots(&built.slots, dynamic_roots, static_roots)?;
            let mut openings = std::collections::HashMap::new();
            for (name, slot) in &built.slots {
                if is_public_constant(name) {
                    continue;
                }
                openings.insert(
                    *slot,
                    dynamic_data
                        .get(name)
                        .or_else(|| static_data.get(name))
                        .ok_or("tensor opening")?
                        .clone(),
                );
            }
            let w = crate::plan::runtime::Witness {
                tables: tables[i].iter().map(|(s, v)| (*s, v.as_slice())).collect(),
                openings,
            };
            let proof = match kind {
                Kind::Mean | Kind::Scale => {
                    let zero = vec![zkie_core::pcs::whir::Scalar::new(0); self.layout.lanes];
                    if tables[i].get(&built.root) != Some(&zero) {
                        return Err("tensor auxiliary constraint");
                    }
                    built
                        .plan
                        .prove(b, &roots, w, &zero, |p, s, phase| drive(kind, p, s, phase))?
                }
                Kind::MeanRows | Kind::ScaleRows | Kind::Squares(_) => {
                    return Err("native rows require deferred input closure")
                }
                Kind::Output(chunk) => {
                    built
                        .plan
                        .prove_claims(b, &roots, w, &claims[chunk], |p, s, phase| {
                            drive(kind, p, s, phase)
                        })?
                }
            };
            out.push(proof.to_bytes()?);
            completed.push(kind);
        }
        Ok((out, self.coverage(specs, &completed)?))
    }
}

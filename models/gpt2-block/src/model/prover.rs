use super::*;

impl Block {
    pub(super) fn prove_witness_model(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<BlockProof, &'static str> {
        let prepared = self.check(input, c)?;
        let (output, witness) = execution.values();
        let mut roots = c.roots.clone();
        let mut data = c.data.clone().ok_or("static opening data")?;
        let (r, d) = self
            .backend
            .commit(&packed_input(input), &mut self.backend.context())
            .map_err(|_| "input commit")?;
        roots.insert(prepared.slots["input"], r);
        data.insert(prepared.slots["input"], d);
        let witness = c::Witness {
            tables: witness
                .tables
                .iter()
                .map(|(s, t)| (*s, t.as_slice()))
                .collect(),
            openings: data,
        };
        let output: Vec<_> = output.0.iter().copied().map(scalar).collect();
        let inner = prepared.plan.clone().prove(
            &self.backend,
            &roots,
            witness,
            &output,
            |p, s, phase| self.drive(p, s, phase),
        )?;
        Ok(BlockProof { dag: c.dag, inner })
    }
}

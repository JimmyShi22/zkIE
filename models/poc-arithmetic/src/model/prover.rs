use super::*;

impl Arithmetic {
    pub(super) fn prove_witness_model(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, Output, Witness>,
    ) -> Result<composable::Proof, &'static str> {
        self.check(input, c)?;
        let (output, witness) = execution.values();
        let mut roots = HashMap::from([(Slot(0), c.root.clone())]);
        let mut data = HashMap::from([(Slot(0), c.data.clone().ok_or("static data")?)]);
        for (slot, v) in [(Slot(1), &input.a), (Slot(2), &input.b)] {
            if slot == Slot(2) && self.op == Op::Mul {
                continue;
            }
            let (r, d) = self
                .backend
                .commit(&scalar(v), &mut self.backend.context())
                .map_err(|_| "input commit")?;
            roots.insert(slot, r);
            data.insert(slot, d);
        }
        let witness = composable::Witness {
            tables: witness
                .tables
                .iter()
                .map(|(s, v)| (*s, v.as_slice()))
                .collect(),
            openings: data,
        };
        let (plan, _) = configured(
            self.op,
            self.config,
            &self.frozen,
            &c.identity,
            Some(&c.root),
        )?;
        plan.prove(
            &self.backend,
            &roots,
            witness,
            &scalar(&output.0),
            |p, s, phase| self.drive(p, s, phase),
        )
    }
}

use super::*;

impl Block {
    pub(super) fn verify_model(
        &self,
        statement: &Statement,
        c: &Commitments,
        proof: &BlockProof,
    ) -> Result<(), &'static str> {
        if self.approved != Some(c.dag) || proof.dag != c.dag {
            return Err("unapproved dag");
        }
        let prepared = self.check(&statement.input, c)?;
        if statement.output.0.len() != 256
            || statement
                .output
                .0
                .iter()
                .any(|x| x.unsigned_abs() > 1 << 30)
        {
            return Err("output range");
        }
        let mut roots = c.roots.clone();
        let (r, _) = self
            .backend
            .commit(&packed_input(&statement.input), &mut self.backend.context())
            .map_err(|_| "input commitment")?;
        roots.insert(prepared.slots["input"], r);
        let output: Vec<_> = statement.output.0.iter().copied().map(scalar).collect();
        prepared.plan.clone().verify(
            &self.backend,
            &roots,
            &output,
            &proof.inner,
            |p, s, phase| self.drive(p, s, phase),
        )
    }
}

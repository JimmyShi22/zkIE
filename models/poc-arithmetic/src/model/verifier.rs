use super::*;

impl Arithmetic {
    pub(super) fn verify_model(
        &self,
        s: &Statement,
        c: &Commitments,
        proof: &composable::Proof,
    ) -> Result<(), &'static str> {
        if self.approved != Some(c.dag) {
            return Err("unapproved proof dag");
        }
        self.check(&s.input, c)?;
        if s.output.0.len() != 256
            || s.output.0.iter().any(|&x| {
                u128::from(x)
                    > u128::from(self.config.limit())
                        * u128::from(self.config.weight_limit())
                        * if self.op == Op::AddMul { 2 } else { 1 }
            })
        {
            return Err("output range");
        }
        let mut roots = HashMap::from([(Slot(0), c.root.clone())]);
        for (slot, v) in [(Slot(1), &s.input.a), (Slot(2), &s.input.b)] {
            if slot == Slot(2) && self.op == Op::Mul {
                continue;
            }
            let (r, _) = self
                .backend
                .commit(&scalar(v), &mut self.backend.context())
                .map_err(|_| "input commit")?;
            roots.insert(slot, r);
        }
        let (plan, _) = configured(
            self.op,
            self.config,
            &self.frozen,
            &c.identity,
            Some(&c.root),
        )?;
        plan.verify(
            &self.backend,
            &roots,
            &scalar(&s.output.0),
            proof,
            |p, s, phase| self.drive(p, s, phase),
        )
    }
}

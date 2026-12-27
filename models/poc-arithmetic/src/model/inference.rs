use super::*;

impl Arithmetic {
    pub(super) fn request_key_model(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<RequestKey, &'static str> {
        self.check(input, c)?;
        let mut bytes = Vec::new();
        for x in input.a.iter().chain(&input.b) {
            bytes.extend(x.to_le_bytes());
        }
        Ok(RequestKey {
            dag: c.dag,
            static_commitments: c.identity.clone(),
            input: bytes,
            parameters: vec![],
            randomness: vec![],
            segment_state: vec![],
        })
    }
    pub(super) fn compute_model(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<(Output, Witness), &'static str> {
        self.check(input, c)?;
        self.calls.set(self.calls.get() + 1);
        let w = scalar(&self.weights);
        let a = scalar(&input.a);
        let b = scalar(&input.b);
        let mut inputs = vec![(Slot(0), w.as_slice()), (Slot(1), a.as_slice())];
        if self.op == Op::AddMul {
            inputs.push((Slot(2), b.as_slice()));
        }
        let (plan, _) = configured(
            self.op,
            self.config,
            &self.frozen,
            &c.identity,
            Some(&c.root),
        )?;
        let tables = plan.compute_from_terminals(&inputs, |p, s, phase| self.drive(p, s, phase))?;
        let output = Output(
            tables
                .get(&Slot(4))
                .ok_or("output")?
                .iter()
                .map(|v| v.as_canonical_u64())
                .collect(),
        );
        Ok((output, Witness { tables }))
    }
}

use super::*;

impl Block {
    pub(super) fn commit_model(&self) -> Result<Commitments, &'static str> {
        let (_, slots, _, _) = try_build_configured(&self.backend, None, self.config)?;
        let entries = configured_values(self.seed, self.config);
        let mut roots = HashMap::new();
        let mut data = HashMap::new();
        for (name, slot) in &slots {
            if *name == "input" {
                continue;
            }
            let (result, timing) =
                zkie_engine::metrics::timing::measure_node("commit", slot.0 as u64, || {
                    self.backend
                        .commit(&entries[name], &mut self.backend.context())
                });
            let (r, d) = result.map_err(|_| "static commit")?;
            self.timings.borrow_mut().push(timing);
            roots.insert(*slot, r);
            data.insert(*slot, d);
        }
        let (spec, dag) = numeric_spec(&self.backend, self.params, self.seed, self.config, &roots)?;
        let (plan, compiled_slots, _, root) =
            try_build_configured(&self.backend, Some(&spec), self.config)?;
        if slots != compiled_slots {
            return Err("compiled slots");
        }
        plan.prepare_compute()?;
        self.prepared
            .replace(Some(std::rc::Rc::new(PreparedExecution {
                roots: roots.clone(),
                spec: spec.clone(),
                dag,
                plan,
                slots: compiled_slots,
                root,
                values: entries,
            })));
        Ok(Commitments {
            roots,
            data: Some(data),
            spec,
            dag,
        })
    }
}

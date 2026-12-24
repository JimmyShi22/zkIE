use super::*;

impl Arithmetic {
    pub(super) fn commit_model(&self) -> Result<Commitments, &'static str> {
        let _frozen_template =
            configured(self.op, self.config, &self.frozen, &self.identity, None)?;
        let (root, data) = self
            .backend
            .commit(&scalar(&self.weights), &mut self.backend.context())
            .map_err(|_| "commit")?;
        let (_, dag) = configured(
            self.op,
            self.config,
            &self.frozen,
            &self.identity,
            Some(&root),
        )?;
        Ok(Commitments {
            root,
            data: Some(data),
            identity: self.identity.clone(),
            dag,
        })
    }
}

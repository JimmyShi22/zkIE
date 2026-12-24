use super::*;
impl LayerNorm {
    pub fn verify<F>(
        &self,
        b: &zkie_core::pcs::whir::Backend,
        specs: &[CompiledSpec],
        dynamic_roots: &BTreeMap<String, zkie_core::pcs::whir::Commitment>,
        static_roots: &BTreeMap<String, zkie_core::pcs::whir::Commitment>,
        expected: &[Vec<zkie_core::pcs::whir::Scalar>],
        proofs: &[Vec<u8>],
        mut drive: F,
    ) -> Result<Coverage, &'static str>
    where
        F: for<'a> FnMut(
            Kind,
            &crate::plan::execution::Program<crate::plan::runtime::State<'a>, &'static str>,
            &mut crate::plan::runtime::State<'a>,
            crate::plan::execution::Phase,
        ) -> Result<(), &'static str>,
    {
        let kinds = self.kinds();
        if [specs.len(), expected.len(), proofs.len()] != [kinds.len(); 3] {
            return Err("tensor shape");
        }
        let mut completed = Vec::new();
        for (i, kind) in kinds.into_iter().enumerate() {
            let built = self.plan(kind, Some(&specs[i]))?;
            let roots = roots(&built.slots, dynamic_roots, static_roots)?;
            let proof = crate::plan::runtime::Proof::from_bytes(&proofs[i])?;
            built
                .plan
                .verify(b, &roots, &expected[i], &proof, |p, s, phase| {
                    drive(kind, p, s, phase)
                })?;
            completed.push(kind);
        }
        self.coverage(specs, &completed)
    }
}

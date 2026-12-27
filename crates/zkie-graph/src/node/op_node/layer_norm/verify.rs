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

    /// Close every downstream output claim through the LayerNorm graph.
    pub fn verify_claims<F>(
        &self,
        b: &zkie_core::pcs::whir::Backend,
        specs: &[CompiledSpec],
        dynamic_roots: &BTreeMap<String, zkie_core::pcs::whir::Commitment>,
        static_roots: &BTreeMap<String, zkie_core::pcs::whir::Commitment>,
        claims: &[Vec<
            crate::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>,
        >],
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
        if specs.len() != kinds.len()
            || proofs.len() != kinds.len()
            || claims.len() != self.layout.chunks
        {
            return Err("tensor claim shape");
        }
        let mut completed = Vec::new();
        for (i, kind) in kinds.into_iter().enumerate() {
            let built = self.plan(kind, Some(&specs[i]))?;
            let roots = roots(&built.slots, dynamic_roots, static_roots)?;
            let proof = crate::plan::runtime::Proof::from_bytes(&proofs[i])?;
            match kind {
                Kind::Mean | Kind::Scale => {
                    let zero = vec![zkie_core::pcs::whir::Scalar::new(0); self.layout.lanes];
                    built.plan.verify(b, &roots, &zero, &proof, |p, s, phase| {
                        drive(kind, p, s, phase)
                    })?;
                }
                Kind::MeanRows | Kind::ScaleRows | Kind::Squares(_) => {
                    return Err("native rows require deferred input closure")
                }
                Kind::Output(chunk) => {
                    built
                        .plan
                        .verify_claims(b, &roots, &claims[chunk], &proof, |p, s, phase| {
                            drive(kind, p, s, phase)
                        })?
                }
            }
            completed.push(kind);
        }
        self.coverage(specs, &completed)
    }
}

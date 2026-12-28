//! Unified deterministic Model contract.
use crate::execution::context as integer_context;

/// Opaque view created only after the engine matches the complete request.
pub struct ProvingInput<'a, O, W> {
    output: &'a O,
    witness: &'a W,
}
impl<'a, O, W> ProvingInput<'a, O, W> {
    /// Create a PCS runtime tied to this matched proof execution. Relation
    /// contexts inherit it only inside the returned session scope.
    pub fn pcs_session(
        &self,
        binding: Vec<u8>,
    ) -> Result<std::sync::Arc<crate::pcs::PcsEngine>, &'static str> {
        crate::pcs::PcsEngine::new(binding)
    }
    pub fn pcs_session_with_config(
        &self,
        binding: Vec<u8>,
        config: crate::pcs::PcsConfig,
    ) -> Result<std::sync::Arc<crate::pcs::PcsEngine>, &'static str> {
        crate::pcs::PcsEngine::with_config(binding, config)
    }
    pub fn values(&self) -> (&'a O, &'a W) {
        (self.output, self.witness)
    }
}
pub trait Model {
    type Input;
    type Statement;
    type Output: Clone;
    type Witness;
    type Commitments;
    type Proof;
    type Error;

    fn commit(&self) -> Result<Self::Commitments, Self::Error>;
    fn request_key(
        &self,
        input: &Self::Input,
        commitments: &Self::Commitments,
    ) -> Result<integer_context::RequestKey, Self::Error>;
    /// Optional strict policy for supplied contexts bound to a different request.
    /// Models that return None retain the existing safe recomputation behavior.
    fn mismatched_context_error(&self) -> Option<Self::Error> {
        None
    }
    fn compute(
        &self,
        input: &Self::Input,
        commitments: &Self::Commitments,
    ) -> Result<(Self::Output, Self::Witness), Self::Error>;
    fn prove_witness(
        &self,
        input: &Self::Input,
        commitments: &Self::Commitments,
        execution: ProvingInput<'_, Self::Output, Self::Witness>,
    ) -> Result<Self::Proof, Self::Error>;
    fn verify(
        &self,
        statement: &Self::Statement,
        commitments: &Self::Commitments,
        proof: &Self::Proof,
    ) -> Result<(), Self::Error>;

    fn inference(
        &self,
        input: &Self::Input,
        commitments: &Self::Commitments,
    ) -> Result<integer_context::Context<Self::Output, Self::Witness>, Self::Error> {
        let key = self.request_key(input, commitments)?;
        integer_context::Context::compute(key, || self.compute(input, commitments))
    }
    fn prove(
        &self,
        input: &Self::Input,
        commitments: &Self::Commitments,
        context: Option<&integer_context::Context<Self::Output, Self::Witness>>,
    ) -> Result<(Self::Output, Self::Proof), Self::Error> {
        let key = self.request_key(input, commitments)?;
        if context.is_some_and(|ctx| ctx.for_request(&key).is_none()) {
            if let Some(error) = self.mismatched_context_error() {
                return Err(error);
            }
        }
        let access =
            integer_context::reuse_or_compute(key, context, || self.compute(input, commitments))?;
        let (output, witness) = access.values();
        let proof = self.prove_witness(input, commitments, ProvingInput { output, witness })?;
        Ok((output.clone(), proof))
    }
}

//! Unified deterministic Model contract and historical legacy interface.
use crate::{execution,integer_context};

/// The implementation defines its statement, inference trace, proof and errors.
/// Proving must reuse the trace of the same native inference execution.
pub trait LegacyModel {
    type Input;
    type Statement;
    type Output;
    type Commitments;
    type Proof;
    type Error;

    fn commit(&self) -> Result<Self::Commitments, Self::Error>;
    fn inference(&self, input: &Self::Input) -> Result<Self::Output, Self::Error>;
    /// Implementations use the same proving path with or without observation.
    /// The observer is trusted instrumentation and must not affect execution.
    fn prove_observed(&self, input: &Self::Input, commitments: &Self::Commitments,
        observer: Option<&mut dyn FnMut(execution::Event)>)
        -> Result<(Self::Output, Self::Proof), Self::Error>;
    fn prove(&self, input: &Self::Input, commitments: &Self::Commitments)
        -> Result<(Self::Output, Self::Proof), Self::Error> {
        self.prove_observed(input, commitments, None)
    }
    fn verify(&self, statement: &Self::Statement, commitments: &Self::Commitments,
        proof: &Self::Proof) -> Result<(), Self::Error>;
}


/// Deterministic integer Model. Legacy native/Hint models implement the
/// separately named LegacyModel trait and are retained for research only.
/// A Model implementation must canonically encode every request field in its
/// key and implement all configured compute/prove/verify relations.
/// Opaque view created only after the engine matches the complete request.
pub struct ProvingInput<'a,O,W> { output:&'a O, witness:&'a W }
impl<'a,O,W> ProvingInput<'a,O,W> {
    pub fn values(&self)->(&'a O,&'a W) {(self.output,self.witness)}
}
pub trait Model {
    type Input;
    type Statement;
    type Output: Clone;
    type Witness;
    type Commitments;
    type Proof;
    type Error;

    fn commit(&self)->Result<Self::Commitments,Self::Error>;
    fn request_key(&self,input:&Self::Input,commitments:&Self::Commitments)
        ->Result<integer_context::RequestKey,Self::Error>;
    fn compute(&self,input:&Self::Input,commitments:&Self::Commitments)
        ->Result<(Self::Output,Self::Witness),Self::Error>;
    fn prove_witness(&self,input:&Self::Input,commitments:&Self::Commitments,
        execution:ProvingInput<'_,Self::Output,Self::Witness>)->Result<Self::Proof,Self::Error>;
    fn verify(&self,statement:&Self::Statement,commitments:&Self::Commitments,
        proof:&Self::Proof)->Result<(),Self::Error>;

    fn inference(&self,input:&Self::Input,commitments:&Self::Commitments)
        ->Result<integer_context::Context<Self::Output,Self::Witness>,Self::Error>{
        let key=self.request_key(input,commitments)?;
        integer_context::Context::compute(key,||self.compute(input,commitments))
    }
    fn prove(&self,input:&Self::Input,commitments:&Self::Commitments,
        context:Option<&integer_context::Context<Self::Output,Self::Witness>>)
        ->Result<(Self::Output,Self::Proof),Self::Error>{
        let key=self.request_key(input,commitments)?;
        let access=integer_context::reuse_or_compute(key,context,||self.compute(input,commitments))?;
        let (output,witness)=access.values();
        let proof=self.prove_witness(input,commitments,ProvingInput{output,witness})?;
        Ok((output.clone(),proof))
    }
}

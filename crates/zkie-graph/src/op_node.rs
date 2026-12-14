//! Executable operator interface. Reduction success alone never authenticates
//! its input terminals; the reviewed graph must verify those dependencies.
use crate::data_node::Precision;
use zkie_core::{mul_reduction::CubicField, Transcript};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpType { Mul }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpSubtype { CubicSumcheckV1 }
pub trait OpNode<F:CubicField,T:Transcript<Challenge=F::Element>> {
    type Error; type Proof; type ProverTerminal; type VerifierTerminal;
    fn op_type(&self)->OpType;
    fn subtype(&self)->OpSubtype;
    fn precision(&self)->Precision;
    fn compute(&self,left:&[F::Element],right:&[F::Element])->Result<Vec<F::Element>,Self::Error>;
    fn prove(&self,left:&[F::Element],right:&[F::Element],point:&[F::Element],context:&mut T)->Result<(F::Element,Self::Proof,Self::ProverTerminal),Self::Error>;
    fn verify(&self,point:&[F::Element],value:&F::Element,proof:&Self::Proof,context:&mut T)->Result<Self::VerifierTerminal,Self::Error>;
}

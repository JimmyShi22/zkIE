//! Elementwise multiplication node. The caller binds the statement before
//! challenges and authenticates both returned input evaluations separately.
use zkie_core::{mul_reduction::{self, CubicField}, Transcript};

/// This subtype is the existing cubic Sumcheck reduction, not an entire proof.
pub struct MulNode;
impl MulNode {
    pub fn compute<F: CubicField>(left: &[F::Element], right: &[F::Element]) -> Result<Vec<F::Element>, mul_reduction::Error> {
        if left.len()!=right.len() || !left.len().is_power_of_two() {return Err(mul_reduction::Error::InvalidShape);}
        Ok(left.iter().zip(right).map(|(a,b)|F::mul(a,b)).collect())
    }
    pub fn prove<F: CubicField,T:Transcript<Challenge=F::Element>>(left:&[F::Element],right:&[F::Element],point:&[F::Element],context:&mut T)
        ->Result<(F::Element,mul_reduction::Proof<F::Element>,mul_reduction::ProverTerminal<F::Element>),mul_reduction::Error>{
        mul_reduction::prove::<F,T>(left,right,point,context)
    }
    /// Return the two terminal point and product claim; caller must compare
    /// `claim = weight * left * right` and authenticate both inputs.
    pub fn verify<F:CubicField,T:Transcript<Challenge=F::Element>>(point:&[F::Element],value:&F::Element,proof:&mul_reduction::Proof<F::Element>,context:&mut T)
        ->Result<mul_reduction::Terminal<F::Element>,mul_reduction::Error>{
        mul_reduction::verify::<F,T>(point,value,proof,context)
    }
}

/// Configuration keeps precision metadata with the executable node; the
/// caller remains responsible for binding and validating scale relations.
pub struct ConfiguredMul { precision: crate::data_node::Precision }
impl ConfiguredMul { pub fn new(precision:crate::data_node::Precision)->Self{Self{precision}} }
impl<F:CubicField,T:Transcript<Challenge=F::Element>> crate::op_node::OpNode<F,T> for ConfiguredMul {
    type Error=mul_reduction::Error;
    type Proof=mul_reduction::Proof<F::Element>;
    type ProverTerminal=mul_reduction::ProverTerminal<F::Element>;
    type VerifierTerminal=mul_reduction::Terminal<F::Element>;
    fn op_type(&self)->crate::op_node::OpType{crate::op_node::OpType::Mul}
    fn subtype(&self)->crate::op_node::OpSubtype{crate::op_node::OpSubtype::CubicSumcheckV1}
    fn precision(&self)->crate::data_node::Precision{self.precision}
    fn compute(&self,a:&[F::Element],b:&[F::Element])->Result<Vec<F::Element>,Self::Error>{MulNode::compute::<F>(a,b)}
    fn prove(&self,a:&[F::Element],b:&[F::Element],point:&[F::Element],context:&mut T)->Result<(F::Element,Self::Proof,Self::ProverTerminal),Self::Error>{MulNode::prove::<F,T>(a,b,point,context)}
    fn verify(&self,point:&[F::Element],value:&F::Element,proof:&Self::Proof,context:&mut T)->Result<Self::VerifierTerminal,Self::Error>{MulNode::verify::<F,T>(point,value,proof,context)}
}

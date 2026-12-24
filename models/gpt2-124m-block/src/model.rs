//! Two-token convenience entry point backed by the tensor batch model.
use zkie_core::pcs::whir::Parameters;
use zkie_engine::{Model,ProvingInput,integer_context::RequestKey};
use zkie_graph::numeric_contract::ProofDagId;
use crate::{Config,batch_model};
pub use batch_model::{Input,Output,Statement,Witness,Commitments,Timing};
pub use batch_model::Proof as Ln1Proof;
pub fn q8_config()->Config{Config{fx:8,fg:8,fb:8,fy:8,k:8,epsilon:503,target:1816186,l_min:64}}
pub fn q12_config()->Config{Config{fx:12,fg:12,fb:12,fy:12,k:12,epsilon:128849,target:464943848,l_min:64}}
pub(crate) fn input_width(c:Config)->u8{(c.fx+4) as u8}
pub(crate) fn input_min(c:Config)->i64{-(1i64<<(input_width(c)-1))}
pub(crate) fn b_width(c:Config)->u8{(128-(c.target/c.l_min).leading_zeros()) as u8}
pub(crate) fn floor_config(c:Config)->Result<zkie_core::protocols::constant_floor::Config,&'static str>{
 let scale=1u128.checked_shl(c.k).ok_or("scale")?;
 let input_delta=(1u128<<input_width(c))-1;
 let bmax=(1u128<<b_width(c))-1;
 let first=input_delta.checked_mul(bmax).ok_or("bound")?;
 let z=(first+scale-1)/scale;
 let weight=4096u128.checked_shl(c.fg.checked_sub(8).ok_or("precision")?).ok_or("weight")?;
 let second=z.checked_mul(weight).ok_or("bound")?;
 let maxnum=first.max(second);let maxquot=(maxnum+scale-1)/scale;
 let width=|v:u128|->Result<u8,&'static str>{let w=(129-v.leading_zeros()) as u8;if !(2..=62).contains(&w){Err("width")}else{Ok(w)}};
 let n=width(maxnum)?;let q=width(maxquot)?;
 Ok(zkie_core::protocols::constant_floor::Config{shift:c.k as u8,numerator_min:-(1i64<<(n-1)),numerator_bits:n,quotient_min:-(1i64<<(q-1)),quotient_bits:q})
}
pub(crate) fn output_limit(c:Config)->i64{
 let x=(1i128<<input_width(c))-1; let b=(1i128<<b_width(c))-1;
 let z=(x*b+(1i128<<c.k)-1)>>c.k;
 let weight=4096i128<<(c.fg-8);
 ((z*weight+(1i128<<c.fg)-1)>>c.fg) as i64+weight as i64
}

/// Convenience interface for the same tensor relation at two tokens.
pub struct LayerNorm(batch_model::LayerNorm);
impl LayerNorm {
 pub fn new(gamma:Vec<i64>,beta:Vec<i64>,params:Parameters)->Result<Self,&'static str>{Self::new_with_config(gamma,beta,params,q8_config())}
 pub fn new_with_config(gamma:Vec<i64>,beta:Vec<i64>,params:Parameters,config:Config)->Result<Self,&'static str>{Ok(Self(batch_model::LayerNorm::new(gamma,beta,params,config,2)?))}
 pub fn new_verifier(gamma:Vec<i64>,beta:Vec<i64>,params:Parameters,approved:ProofDagId)->Result<Self,&'static str>{Self::new_verifier_with_config(gamma,beta,params,approved,q8_config())}
 pub fn new_verifier_with_config(gamma:Vec<i64>,beta:Vec<i64>,params:Parameters,approved:ProofDagId,config:Config)->Result<Self,&'static str>{Ok(Self(batch_model::LayerNorm::verifier(gamma,beta,params,config,2,approved)?))}
 pub fn timings(&self)->Vec<Timing>{self.0.timings()}
}
impl Model for LayerNorm {
 type Input=Input;type Output=Output;type Statement=Statement;type Witness=Witness;type Commitments=Commitments;type Proof=Ln1Proof;type Error=&'static str;
 fn commit(&self)->Result<Commitments,Self::Error>{self.0.commit()}
 fn request_key(&self,input:&Input,c:&Commitments)->Result<RequestKey,Self::Error>{self.0.request_key(input,c)}
 fn compute(&self,input:&Input,c:&Commitments)->Result<(Output,Witness),Self::Error>{self.0.compute(input,c)}
 fn prove_witness(&self,input:&Input,c:&Commitments,e:ProvingInput<'_,Output,Witness>)->Result<Ln1Proof,Self::Error>{self.0.prove_witness(input,c,e)}
 fn verify(&self,s:&Statement,c:&Commitments,p:&Ln1Proof)->Result<(),Self::Error>{self.0.verify(s,c,p)}
}

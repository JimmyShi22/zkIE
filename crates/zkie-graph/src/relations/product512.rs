//! Experimental 512-item committed pointwise field product, not a bounded integer proof.
use zkie_core::{Transcript,mul_reduction};
use crate::{DataKind,data_node::{whir_open,whir_verify}};
use zkie_core::pcs::whir::{Backend,Commitment,Context,GoldilocksSumcheckField as F,Opening,ProverData,Scalar};
pub struct Roots {pub left:Commitment,pub right:Commitment,pub output:Commitment}
pub struct Data {pub left:ProverData,pub right:ProverData,pub output:ProverData}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {output_value:Scalar,output_open:Opening,reduction:mul_reduction::Proof<Scalar>,
                  left_value:Scalar,left_open:Opening,right_value:Scalar,right_open:Opening}
fn start(b:&Backend,r:&Roots)->Result<(Context,Vec<Scalar>),&'static str>{
 let mut ctx=b.context();ctx.append(b"zkie-pointwise-product-batch2-v1",b"512");
 for root in [&r.left,&r.right,&r.output] {b.bind_commitment(root,&mut ctx).map_err(|_|"root")?;}
 let point=(0..9).map(|_|ctx.challenge(b"product-output-point")).collect();Ok((ctx,point))
}
pub fn prove(b:&Backend,r:&Roots,d:&Data,left:&[Scalar],right:&[Scalar])->Result<Proof,&'static str>{
 prove_with_right_kind(b,r,d,left,right,DataKind::Dynamic)
}
pub fn prove_static_right(b:&Backend,r:&Roots,d:&Data,left:&[Scalar],right:&[Scalar])->Result<Proof,&'static str>{
 prove_with_right_kind(b,r,d,left,right,DataKind::Static)
}
fn prove_with_right_kind(b:&Backend,r:&Roots,d:&Data,left:&[Scalar],right:&[Scalar],right_kind:DataKind)->Result<Proof,&'static str>{
 if left.len()!=512||right.len()!=512{return Err("shape");}
 let (mut ctx,point)=start(b,r)?;
 let (output_open,output_value)=whir_open(b,DataKind::Dynamic,&r.output,d.output.clone(),&point,&mut ctx).map_err(|_|"output")?;
 let (v,reduction,end)=mul_reduction::prove::<F,Context>(left,right,&point,&mut ctx).map_err(|_|"reduction")?;
 if v!=output_value{return Err("product");}
 let (left_open,left_value)=whir_open(b,DataKind::Dynamic,&r.left,d.left.clone(),&end.claim.point,&mut ctx).map_err(|_|"left")?;
 let (right_open,right_value)=whir_open(b,right_kind,&r.right,d.right.clone(),&end.claim.point,&mut ctx).map_err(|_|"right")?;
 if end.left!=left_value||end.right!=right_value{return Err("input");}
 Ok(Proof{output_value,output_open,reduction,left_value,left_open,right_value,right_open})
}
pub fn verify(b:&Backend,r:&Roots,p:&Proof)->Result<(),&'static str>{verify_with_right_kind(b,r,p,DataKind::Dynamic)}
pub fn verify_static_right(b:&Backend,r:&Roots,p:&Proof)->Result<(),&'static str>{verify_with_right_kind(b,r,p,DataKind::Static)}
fn verify_with_right_kind(b:&Backend,r:&Roots,p:&Proof,right_kind:DataKind)->Result<(),&'static str>{
 let (mut ctx,point)=start(b,r)?;
 whir_verify(b,DataKind::Dynamic,&r.output,&point,&p.output_value,&p.output_open,&mut ctx).map_err(|_|"output")?;
 let end=mul_reduction::verify::<F,Context>(&point,&p.output_value,&p.reduction,&mut ctx).map_err(|_|"reduction")?;
 whir_verify(b,DataKind::Dynamic,&r.left,&end.point,&p.left_value,&p.left_open,&mut ctx).map_err(|_|"left")?;
 whir_verify(b,right_kind,&r.right,&end.point,&p.right_value,&p.right_open,&mut ctx).map_err(|_|"right")?;
 if end.claim!=end.weight*p.left_value*p.right_value{return Err("product");}Ok(())
}
#[cfg(test)]
mod tests {
 use super::*;use zkie_core::pcs::whir::Parameters;
 #[test]
 fn authenticates_pointwise_product() {
  let b=Backend::new(Parameters{version:1,num_variables:9,security_bits:32,pow_bits:10}).unwrap();
  let a:Vec<_>=(0..512).map(|x|Scalar::new(x as u64)).collect();
  let c:Vec<_>=(0..512).map(|x|Scalar::new((x%3) as u64)).collect();
  let z:Vec<_>=a.iter().zip(&c).map(|(x,y)|*x**y).collect();
  let (ar,ad)=b.commit(&a,&mut b.context()).unwrap();let (cr,cd)=b.commit(&c,&mut b.context()).unwrap();let (zr,zd)=b.commit(&z,&mut b.context()).unwrap();
  let roots=Roots{left:ar,right:cr,output:zr};let data=Data{left:ad,right:cd,output:zd};
  let mut p=prove(&b,&roots,&data,&a,&c).unwrap();assert!(verify(&b,&roots,&p).is_ok());
  p.left_value+=Scalar::new(1);assert!(verify(&b,&roots,&p).is_err());
 }
}

//! Merge several evaluations of the same 256-lane multilinear table into one
//! routed claim using a transcript-bound linear combination and sumcheck.
//! The returned claim remains pending and must be reduced or authenticated.
use crate::{Claim,executable::Slot};
use zkie_core::{Transcript,product_sumcheck,sumcheck::Field};
use zkie_core::pcs::whir::{Context,GoldilocksSumcheckField as F,Scalar};
type C=Claim<Vec<Scalar>,Scalar>;
#[derive(serde::Serialize,serde::Deserialize)]
pub struct Proof{sumcheck:product_sumcheck::Proof<Scalar>,value:Scalar}
fn bind(ctx:&mut Context,slot:Slot,claims:&[C])->Result<Vec<Scalar>,&'static str>{
 if claims.len()<2||claims.iter().any(|c|c.point.len()!=8){return Err("merge shape");}
 ctx.append(b"claim-merge-v1",b"256");ctx.append(b"claim-merge-slot",&(slot.0 as u64).to_le_bytes());
 ctx.append(b"claim-merge-count",&(claims.len() as u64).to_le_bytes());
 for claim in claims{for x in &claim.point{ctx.append(b"claim-point",&F::encode(x));}ctx.append(b"claim-value",&F::encode(&claim.value));}
 Ok(claims.iter().map(|_|ctx.challenge(b"claim-merge-coefficient")).collect())
}
fn weight_at(claims:&[C],coefficients:&[Scalar],p:&[Scalar])->Scalar{
 claims.iter().zip(coefficients).fold(Scalar::new(0),|sum,(c,a)|{
  let equality=c.point.iter().zip(p).fold(Scalar::new(1),|v,(x,y)|
   v*(*x**y+(Scalar::new(1)-*x)*(Scalar::new(1)-*y)));
  sum+*a*equality
 })
}
fn expected(claims:&[C],coefficients:&[Scalar])->Scalar{
 claims.iter().zip(coefficients).fold(Scalar::new(0),|sum,(c,a)|sum+*a*c.value)
}
fn point_for(i:usize)->Vec<Scalar>{(0..8).map(|j|Scalar::new(((i>>j)&1) as u64)).collect()}
/// The caller must route the returned claim through its producer, not accept it.
pub fn prove(ctx:&mut Context,slot:Slot,claims:&[C],table:&[Scalar])->Result<(C,Proof),&'static str>{
 if table.len()!=256{return Err("merge table");}
 let coefficients=bind(ctx,slot,claims)?;
 let weights:Vec<_>=(0..256).map(|i|weight_at(claims,&coefficients,&point_for(i))).collect();
 let (sum,sumcheck,end)=product_sumcheck::prove::<F,Context>(table,&weights,ctx).map_err(|_|"merge prove")?;
 if sum!=expected(claims,&coefficients)||end.right!=weight_at(claims,&coefficients,&end.claim.point){return Err("merge relation");}
 ctx.append(b"claim-merge-result",&F::encode(&end.left));
 Ok((C{point:end.claim.point,value:end.left},Proof{sumcheck,value:end.left}))
}
/// The caller must route the returned claim through its producer, not accept it.
pub fn verify(ctx:&mut Context,slot:Slot,claims:&[C],proof:&Proof)->Result<C,&'static str>{
 let coefficients=bind(ctx,slot,claims)?;
 let end=product_sumcheck::verify::<F,Context>(8,&expected(claims,&coefficients),&proof.sumcheck,ctx).map_err(|_|"merge verify")?;
 if end.product!=proof.value*weight_at(claims,&coefficients,&end.point){return Err("merge terminal");}
 ctx.append(b"claim-merge-result",&F::encode(&proof.value));
 Ok(C{point:end.point,value:proof.value})
}
#[cfg(test)]
mod tests{
 use super::*;use zkie_core::pcs::whir::{Backend,Parameters};
 fn eval(table:&[Scalar],p:&[Scalar])->Scalar{
  table.iter().enumerate().fold(Scalar::new(0),|s,(i,v)|{
   let e=p.iter().enumerate().fold(Scalar::new(1),|w,(j,r)|w*if (i>>j)&1==0{Scalar::new(1)-*r}else{*r});s+*v*e})
 }
 #[test]fn merged_claim_matches_table_and_binds_inputs(){
  let b=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
  let table:Vec<_>=(0..256).map(|i|Scalar::new((i*i+7*i) as u64)).collect();
  let points=[vec![Scalar::new(2);8],vec![Scalar::new(3);8],vec![Scalar::new(4);8]];
  let mut claims:Vec<_>=points.into_iter().map(|point|C{value:eval(&table,&point),point}).collect();
  let (merged,p)=prove(&mut b.context(),Slot(9),&claims,&table).unwrap();
  let got=verify(&mut b.context(),Slot(9),&claims,&p).unwrap();assert_eq!(got,merged);
  assert_eq!(got.value,eval(&table,&got.point));claims[1].value+=Scalar::new(1);
  assert!(verify(&mut b.context(),Slot(9),&claims,&p).is_err());
 }
}

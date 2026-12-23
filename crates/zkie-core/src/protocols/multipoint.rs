//! Merge several evaluations of the same 256-lane multilinear table into one
//! routed claim using a transcript-bound linear combination and sumcheck.
//! The returned claim remains pending and must be reduced or authenticated.
use crate::{Transcript,product_sumcheck,sumcheck::Field};
use crate::pcs::whir::{Context,GoldilocksSumcheckField as F,Scalar};
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct Evaluation {pub point:Vec<Scalar>,pub value:Scalar}
type C=Evaluation;
#[derive(serde::Serialize,serde::Deserialize)]
pub struct Proof{sumcheck:product_sumcheck::Proof<Scalar>,value:Scalar}
fn bind(ctx:&mut Context,slot:u64,claims:&[C])->Result<Vec<Scalar>,&'static str>{
 if claims.len()<2||claims.iter().any(|c|c.point.len()!=8){return Err("merge shape");}
 ctx.append(b"claim-merge-v1",b"256");ctx.append(b"claim-merge-slot",&slot.to_le_bytes());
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
pub fn prove(ctx:&mut Context,slot:u64,claims:&[C],table:&[Scalar])->Result<(C,Proof),&'static str>{
 if table.len()!=256{return Err("merge table");}
 let coefficients=bind(ctx,slot,claims)?;
 let weights:Vec<_>=(0..256).map(|i|weight_at(claims,&coefficients,&point_for(i))).collect();
 let (sum,sumcheck,end)=product_sumcheck::prove::<F,Context>(table,&weights,ctx).map_err(|_|"merge prove")?;
 if sum!=expected(claims,&coefficients)||end.right!=weight_at(claims,&coefficients,&end.claim.point){return Err("merge relation");}
 ctx.append(b"claim-merge-result",&F::encode(&end.left));
 Ok((C{point:end.claim.point,value:end.left},Proof{sumcheck,value:end.left}))
}
/// The caller must route the returned claim through its producer, not accept it.
pub fn verify(ctx:&mut Context,slot:u64,claims:&[C],proof:&Proof)->Result<C,&'static str>{
 let coefficients=bind(ctx,slot,claims)?;
 let end=product_sumcheck::verify::<F,Context>(8,&expected(claims,&coefficients),&proof.sumcheck,ctx).map_err(|_|"merge verify")?;
 if end.product!=proof.value*weight_at(claims,&coefficients,&end.point){return Err("merge terminal");}
 ctx.append(b"claim-merge-result",&F::encode(&proof.value));
 Ok(C{point:end.point,value:proof.value})
}

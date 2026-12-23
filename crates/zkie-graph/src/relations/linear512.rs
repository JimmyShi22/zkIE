//! Experimental affine constraint over committed 512-element field vectors.
//! Not by itself a bounded integer, rounding, or no-wrap proof.
use zkie_core::{Transcript,sumcheck::Field};
use crate::{DataKind,data_node::{whir_open,whir_verify}};
use zkie_core::pcs::whir::{Backend,Commitment,Context,GoldilocksSumcheckField as F,Opening,ProverData,Scalar};
pub struct Statement {pub roots:Vec<Commitment>,pub coefficients:Vec<Scalar>,pub constant:Scalar}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {values:Vec<Scalar>,openings:Vec<Opening>}
fn start(b:&Backend,s:&Statement)->Result<(Context,Vec<Scalar>),&'static str>{
    if s.roots.is_empty() || s.roots.len()!=s.coefficients.len(){return Err("shape");}
    let mut ctx=b.context();ctx.append(b"zkie-affine-512-research-v1",b"");
    ctx.append(b"columns",&(s.roots.len() as u64).to_le_bytes());
    ctx.append(b"constant",&F::encode(&s.constant));
    for (root,c) in s.roots.iter().zip(&s.coefficients) {
        ctx.append(b"coefficient",&F::encode(c));
        b.bind_commitment(root,&mut ctx).map_err(|_|"root")?;
    }
    let point=(0..9).map(|_|ctx.challenge(b"affine-point")).collect();
    Ok((ctx,point))
}
pub fn prove(b:&Backend,s:&Statement,data:&[ProverData])->Result<Proof,&'static str>{
    if data.len()!=s.roots.len(){return Err("shape");}
    let (mut ctx,point)=start(b,s)?;
    let mut openings=Vec::new();let mut values=Vec::new();
    for (root,d) in s.roots.iter().zip(data) {
        let (opening,value)=whir_open(b,DataKind::Dynamic,root,d.clone(),&point,&mut ctx).map_err(|_|"open")?;
        openings.push(opening);values.push(value);
    }
    let total=values.iter().zip(&s.coefficients).fold(s.constant,|x,(v,c)|x+*v**c);
    if total!=Scalar::new(0){return Err("affine relation");}
    Ok(Proof{values,openings})
}
pub fn verify(b:&Backend,s:&Statement,p:&Proof)->Result<(),&'static str>{
    if p.values.len()!=s.roots.len()||p.openings.len()!=s.roots.len(){return Err("shape");}
    let (mut ctx,point)=start(b,s)?;
    for ((root,value),opening) in s.roots.iter().zip(&p.values).zip(&p.openings) {
        whir_verify(b,DataKind::Dynamic,root,&point,value,opening,&mut ctx).map_err(|_|"opening")?;
    }
    let total=p.values.iter().zip(&s.coefficients).fold(s.constant,|x,(v,c)|x+*v**c);
    if total!=Scalar::new(0){return Err("affine relation");}
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn rounding_decomposition_affine_relation(){
        let b=Backend::new(Parameters{version:1,num_variables:9,security_bits:32,pow_bits:10}).unwrap();
        let k:Vec<_>=(0..512).map(|i|Scalar::new(i as u64)).collect();
        let r:Vec<_>=(0..512).map(|i|Scalar::new((i%17) as u64)).collect();
        let z:Vec<_>=k.iter().zip(&r).map(|(k,r)|*k*Scalar::new(512)+*r).collect();
        let mut roots=Vec::new();let mut data=Vec::new();
        for col in [&z,&k,&r] {let (x,d)=b.commit(col,&mut b.context()).unwrap();roots.push(x);data.push(d);}
        let s=Statement{roots,coefficients:vec![Scalar::new(1),Scalar::new(0)-Scalar::new(512),Scalar::new(0)-Scalar::new(1)],constant:Scalar::new(0)};
        let mut p=prove(&b,&s,&data).unwrap();assert!(verify(&b,&s,&p).is_ok());
        p.values[0]+=Scalar::new(1);assert!(verify(&b,&s,&p).is_err());
        let mut bad=Statement{roots:s.roots.clone(),coefficients:s.coefficients.clone(),constant:s.constant};
        bad.coefficients[1]+=Scalar::new(1);
        assert!(prove(&b,&bad,&data).is_err());
    }
}

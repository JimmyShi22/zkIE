//! Experimental signed offset range argument for a committed 256-element vector.
//! This is not integrated into a numeric Model and has not been audited.
use crate::{Transcript,mul_reduction};
use super::opening::{OpeningBoundary,OpeningRole};
use crate::pcs::whir::{Backend,Commitment,Context,GoldilocksSumcheckField as F,Opening,ProverData,Scalar};

type Reduction=mul_reduction::Proof<Scalar>;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    bit_roots:Vec<Commitment>,
    value:Scalar,
    value_opening:Opening,
    bit_values:Vec<Scalar>,
    bit_openings:Vec<Opening>,
    boolean:Vec<BooleanProof>,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct BooleanProof {reduction:Reduction,bit_value:Scalar,bit_opening:Opening}
impl Proof {
 #[doc(hidden)] pub fn research_shift_bit(&mut self,index:usize,delta:Scalar){ self.bit_values[index]+=delta; }
 #[doc(hidden)] pub fn research_shift_boolean(&mut self,index:usize,delta:Scalar){ self.boolean[index].bit_value+=delta; }
}
const CENTERED_MAX:i128 = ((1u128 << 64) - (1u128 << 32)) as i128 / 2;

pub fn checked_bounds(min:i64,width:u8)->Result<(),&'static str>{
    if width==0 || width>62 {return Err("width");}
    let lo=i128::from(min);
    let hi=lo+((1i128<<width)-1);
    if lo < -CENTERED_MAX || hi > CENTERED_MAX {return Err("centered range");}
    Ok(())
}
pub fn signed(x:i64)->Scalar {
    if x>=0 {Scalar::new(x as u64)} else {Scalar::new(0)-Scalar::new(x.unsigned_abs())}
}
fn bind(backend:&Backend,root:&Commitment,bits:&[Commitment],min:i64,width:u8)->Result<Context,&'static str>{
    checked_bounds(min,width)?;
    if bits.len()!=width as usize {return Err("bit count");}
    let mut ctx=backend.context();ctx.append(b"range-offset-research-v1",b"256");
    ctx.append(b"minimum",&min.to_le_bytes());ctx.append(b"width",&[width]);
    backend.bind_commitment(root,&mut ctx).map_err(|_|"root")?;
    for b in bits {backend.bind_commitment(b,&mut ctx).map_err(|_|"bit root")?;}
    Ok(ctx)
}
fn point(ctx:&mut Context,label:&'static [u8])->Vec<Scalar>{
    (0..8).map(|_|ctx.challenge(label)).collect()
}

pub fn prove(boundary:&impl OpeningBoundary,backend:&Backend,expected:&Commitment,opening_data:ProverData,values:&[i64],min:i64,width:u8)->Result<Proof,&'static str>{
    checked_bounds(min,width)?;
    if values.len()!=256{return Err("shape");}
    let offsets:Vec<u64>=values.iter().map(|&x|i128::from(x)-i128::from(min))
        .map(|x|if x>=0 && x<(1i128<<width) {Ok(x as u64)} else {Err("out of range")})
        .collect::<Result<_,_>>()?;
    let planes:Vec<Vec<Scalar>>=(0..width).map(|i|offsets.iter().map(|x|Scalar::new((x>>i)&1)).collect()).collect();
    let mut roots=Vec::new();let mut data=Vec::new();
    for p in &planes {
        let (r,d)=backend.commit(p,&mut backend.context()).map_err(|_|"commit bit")?;
        roots.push(r);data.push(d);
    }
    let mut ctx=bind(backend,expected,&roots,min,width)?;
    let r=point(&mut ctx,b"recomposition-point");
    let (value_opening,value)=boundary.open(backend,OpeningRole::Dynamic,expected,opening_data,&r,&mut ctx).map_err(|_|"open value")?;
    let mut bit_values=Vec::new();let mut bit_openings=Vec::new();
    for (root,d) in roots.iter().zip(&data) {
        let (opening,value)=boundary.open(backend,OpeningRole::Dynamic,root,d.clone(),&r,&mut ctx).map_err(|_|"open bit")?;
        bit_values.push(value);bit_openings.push(opening);
    }
    let total=bit_values.iter().enumerate().fold(Scalar::new(0),|a,(i,v)|a+*v*Scalar::new(1u64<<i));
    if value!=signed(min)+total{return Err("recomposition");}
    let mut boolean=Vec::new();
    for ((plane,d),root) in planes.iter().zip(&data).zip(&roots) {
        let r=point(&mut ctx,b"boolean-point");
        let minus:Vec<_>=plane.iter().map(|x|*x-Scalar::new(1)).collect();
        let (sum,reduction,end)=mul_reduction::prove::<F,Context>(plane,&minus,&r,&mut ctx).map_err(|_|"boolean reduction")?;
        if sum!=Scalar::new(0){return Err("not boolean");}
        let (bit_opening,bit_value)=boundary.open(backend,OpeningRole::Dynamic,root,d.clone(),&end.claim.point,&mut ctx).map_err(|_|"open boolean")?;
        if end.left!=bit_value || end.right!=bit_value-Scalar::new(1) {return Err("boolean binding");}
        boolean.push(BooleanProof{reduction,bit_value,bit_opening});
    }
    Ok(Proof{bit_roots:roots,value,value_opening,bit_values,bit_openings,boolean})
}
pub fn verify(boundary:&impl OpeningBoundary,backend:&Backend,expected:&Commitment,min:i64,width:u8,proof:&Proof)->Result<(),&'static str>{
    checked_bounds(min,width)?;
    let count=width as usize;
    if proof.bit_roots.len()!=count || proof.bit_values.len()!=count || proof.bit_openings.len()!=count || proof.boolean.len()!=count {return Err("shape");}
    let mut ctx=bind(backend,expected,&proof.bit_roots,min,width)?;
    let r=point(&mut ctx,b"recomposition-point");
    boundary.verify(backend,OpeningRole::Dynamic,expected,&r,&proof.value,&proof.value_opening,&mut ctx).map_err(|_|"value opening")?;
    for ((root,value),opening) in proof.bit_roots.iter().zip(&proof.bit_values).zip(&proof.bit_openings) {
        boundary.verify(backend,OpeningRole::Dynamic,root,&r,value,opening,&mut ctx).map_err(|_|"bit opening")?;
    }
    let total=proof.bit_values.iter().enumerate().fold(Scalar::new(0),|a,(i,v)|a+*v*Scalar::new(1u64<<i));
    if proof.value!=signed(min)+total{return Err("recomposition");}
    for (root,b) in proof.bit_roots.iter().zip(&proof.boolean) {
        let r=point(&mut ctx,b"boolean-point");
        let end=mul_reduction::verify::<F,Context>(&r,&Scalar::new(0),&b.reduction,&mut ctx).map_err(|_|"boolean reduction")?;
        boundary.verify(backend,OpeningRole::Dynamic,root,&end.point,&b.bit_value,&b.bit_opening,&mut ctx).map_err(|_|"boolean opening")?;
        if end.claim!=end.weight*b.bit_value*(b.bit_value-Scalar::new(1)){return Err("boolean terminal");}
    }
    Ok(())
}

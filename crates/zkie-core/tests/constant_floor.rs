use zkie_core::{OpeningProver,OpeningVerifier};
use zkie_core::pcs::whir::{Backend,Commitment,Context,Opening,Parameters,ProverData,Scalar};
use zkie_core::protocols::{constant_floor::{self as floor,Config},opening::{OpeningBoundary,OpeningRole}};
struct Direct;
impl OpeningBoundary for Direct {
 fn open(&self,b:&Backend,_:OpeningRole,_:&Commitment,d:ProverData,p:&Vec<Scalar>,c:&mut Context)->Result<(Opening,Scalar),&'static str>{b.prove_opening(d,p,c).map_err(|_|"open")}
 fn verify(&self,b:&Backend,_:OpeningRole,r:&Commitment,p:&Vec<Scalar>,v:&Scalar,o:&Opening,c:&mut Context)->Result<(),&'static str>{b.verify_opening(r,p,v,o,c).map_err(|_|"verify")}
}
#[test]
fn signed_floor_and_batched_dimensions(){
 let cfg=Config{shift:2,numerator_min:-128,numerator_bits:8,quotient_min:-64,quotient_bits:7};
 for n in [7,8,9] {
  let b=Backend::new(Parameters{version:1,num_variables:n,security_bits:32,pow_bits:10}).unwrap();
  let values:Vec<_>=(0..1usize<<n).map(|i|(i%256) as i64-128).collect();
  let w=floor::compute(&values,cfg).unwrap();
  assert_eq!((w.quotient[127],w.remainder[127]),(-1,3));
  let (r,d)=floor::commit(&b,&w).unwrap();let p=floor::prove(&Direct,&b,cfg,&r,&d,&w).unwrap();
  assert!(floor::verify(&Direct,&b,cfg,&r,&p).is_ok());
  assert!(floor::verify(&Direct,&b,Config{shift:3,..cfg},&r,&p).is_err());
  let mut bad=floor::compute(&values,cfg).unwrap();bad.remainder[0]+=1;
  let (r,d)=floor::commit(&b,&bad).unwrap();
  assert!(floor::prove(&Direct,&b,cfg,&r,&d,&bad).is_err());
 }
 assert!(Config{shift:30,numerator_min:-(1i64<<61),numerator_bits:62,quotient_min:-(1i64<<50),quotient_bits:51}.validate().is_err());
}

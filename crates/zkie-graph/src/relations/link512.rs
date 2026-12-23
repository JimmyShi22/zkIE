//! Bind two committed 256-entry rows to one committed 512-entry vector.
//! The callers must bind the full multi-row Model statement to both backends.
use zkie_core::Transcript;
use crate::{DataKind,data_node::{whir_open,whir_verify}};
use zkie_core::pcs::whir::{Backend,Commitment,Context,Opening,ProverData,Scalar};
#[derive(serde::Serialize,serde::Deserialize)]
pub struct Proof {value:Scalar,wide_open:Opening,row_open:Opening}
fn context(b:&Backend,wide:&Commitment,row:&Commitment,index:u8)->Result<Context,&'static str>{
 if index>1{return Err("row index");}
 let mut c=b.context();c.append(b"zkie-link512-row-v1",&[index]);
 b.bind_commitment(wide,&mut c).map_err(|_|"wide root")?;
 b.bind_commitment(row,&mut c).map_err(|_|"row root")?;Ok(c)
}
pub fn prove(b8:&Backend,b9:&Backend,wide:&Commitment,row:&Commitment,
 wide_data:&ProverData,row_data:&ProverData,index:u8)->Result<Proof,&'static str>{
 let mut c8=context(b8,wide,row,index)?;
 let point:Vec<_>=(0..8).map(|_|c8.challenge(b"row-coordinate")).collect();
 let (row_open,row_value)=whir_open(b8,DataKind::Dynamic,row,row_data.clone(),&point,&mut c8).map_err(|_|"row opening")?;
 let mut c9=context(b9,wide,row,index)?;
 // The same chosen coordinates are used in both independent PCS contexts.
 let mut wide_point=point.clone();wide_point.push(Scalar::new(index as u64));
 let (wide_open,value)=whir_open(b9,DataKind::Dynamic,wide,wide_data.clone(),&wide_point,&mut c9).map_err(|_|"wide opening")?;
 if value!=row_value{return Err("projection");}
 Ok(Proof{value,wide_open,row_open})
}
pub fn verify(b8:&Backend,b9:&Backend,wide:&Commitment,row:&Commitment,index:u8,p:&Proof)->Result<(),&'static str>{
 let mut c8=context(b8,wide,row,index)?;
 let point:Vec<_>=(0..8).map(|_|c8.challenge(b"row-coordinate")).collect();
 whir_verify(b8,DataKind::Dynamic,row,&point,&p.value,&p.row_open,&mut c8).map_err(|_|"row opening")?;
 let mut c9=context(b9,wide,row,index)?;
 let mut wide_point=point;wide_point.push(Scalar::new(index as u64));
 whir_verify(b9,DataKind::Dynamic,wide,&wide_point,&p.value,&p.wide_open,&mut c9).map_err(|_|"wide opening")
}
#[cfg(test)]
mod tests {
 use super::*;use zkie_core::pcs::whir::Parameters;
 #[test]
 fn row_links_share_one_wide_commitment(){
  let p=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
  let b8=Backend::new_bound(p,b"example statement".to_vec()).unwrap();
  let b9=Backend::new_bound(Parameters{num_variables:9,..p},b"example statement".to_vec()).unwrap();
  let a:Vec<_>=(0..256).map(|v|Scalar::new(v as u64)).collect();
  let b:Vec<_>=(0..256).map(|v|Scalar::new((v+1000) as u64)).collect();
  let wide:Vec<_>=a.iter().chain(&b).copied().collect();
  let (ar,ad)=b8.commit(&a,&mut b8.context()).unwrap();let (br,bd)=b8.commit(&b,&mut b8.context()).unwrap();
  let (wr,wd)=b9.commit(&wide,&mut b9.context()).unwrap();
  let p0=prove(&b8,&b9,&wr,&ar,&wd,&ad,0).unwrap();
  let p1=prove(&b8,&b9,&wr,&br,&wd,&bd,1).unwrap();
  assert!(verify(&b8,&b9,&wr,&ar,0,&p0).is_ok());
  assert!(verify(&b8,&b9,&wr,&br,1,&p1).is_ok());
  assert!(verify(&b8,&b9,&wr,&br,0,&p0).is_err());
  assert!(verify(&b8,&b9,&wr,&ar,1,&p0).is_err());
 }
}

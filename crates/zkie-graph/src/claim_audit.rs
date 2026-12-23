//! A per-thread verification audit of authenticated terminal openings.
//! This checks graph coverage in addition to, never instead of, PCS verification.
use std::cell::RefCell;
use zkie_core::pcs::whir::{Commitment,Scalar};
#[derive(Clone)]
struct Receipt {operator:usize,root:Commitment,point:Vec<Scalar>,value:Scalar}
struct Trace {operator:Option<usize>,receipts:Vec<Receipt>}
thread_local!{static TRACE:RefCell<Option<Trace>>=const {RefCell::new(None)};}
pub struct Guard;
impl Drop for Guard {fn drop(&mut self){TRACE.with(|t|*t.borrow_mut()=None);}}
pub fn begin()->Result<Guard,&'static str>{
 TRACE.with(|t|{let mut v=t.borrow_mut();if v.is_some(){return Err("nested claim audit");}
  *v=Some(Trace{operator:None,receipts:Vec::new()});Ok(Guard)})
}
pub fn enter_operator(operator:usize)->Result<(),&'static str>{
 TRACE.with(|t|{let mut v=t.borrow_mut();let trace=v.as_mut().ok_or("missing claim audit")?;trace.operator=Some(operator);Ok(())})
}
pub fn observed(operator:usize,root:&Commitment)->Result<bool,&'static str>{
 TRACE.with(|t|{let v=t.borrow();let trace=v.as_ref().ok_or("missing claim audit")?;
  Ok(trace.receipts.iter().any(|r|r.operator==operator&&r.root==*root&&!r.point.is_empty() && {let _=r.value;true}))})
}
/// Legacy opening-coverage check for the supplied operators at one root.
/// This is not per-claim closure: use the composable Claim router where the
/// model requires complete claim-by-claim propagation and termination.
pub fn require_observed(operators:&[usize],root:&Commitment)->Result<(),&'static str>{
 for &operator in operators {
  if !observed(operator,root)? {return Err("missing authenticated claim");}
 }
 Ok(())
}
pub(crate) fn record(root:&Commitment,point:&[Scalar],value:Scalar){
 TRACE.with(|t|{if let Some(trace)=t.borrow_mut().as_mut(){if let Some(operator)=trace.operator{
  trace.receipts.push(Receipt{operator,root:root.clone(),point:point.to_vec(),value});
 }}})
}

#[cfg(test)] mod tests {
 use super::*;use zkie_core::pcs::whir::{Backend,Parameters};
 #[test] fn receipts_are_scoped_and_bound_to_operator(){
  let b=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
  let (root,_)=b.commit(&vec![Scalar::new(0);256],&mut b.context()).unwrap();
  let guard=begin().unwrap();assert!(begin().is_err());enter_operator(7).unwrap();
  assert!(!observed(7,&root).unwrap());assert!(require_observed(&[7],&root).is_err());record(&root,&vec![Scalar::new(0);8],Scalar::new(0));
  assert!(observed(7,&root).unwrap());assert!(require_observed(&[7],&root).is_ok());assert!(require_observed(&[7,8],&root).is_err());assert!(!observed(8,&root).unwrap());
  drop(guard);assert!(observed(7,&root).is_err());assert!(begin().is_ok());
 }
}

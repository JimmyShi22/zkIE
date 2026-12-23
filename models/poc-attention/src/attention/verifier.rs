use super::*;

impl Attention {
pub(super) fn verify_model(&self,s:&Statement,c:&Commitments,p:&Proof)->Result<(),&'static str>{
  if self.approved!=Some(c.dag){return Err("unapproved proof dag");}
  let expected=registered_dag(&c.identity,&[&c.key,&c.value,&c.table])?;
  if expected!=c.dag{return Err("proof dag id");}
  if !(-8..=8).contains(&s.query)||!(1..=256).contains(&s.valid)||s.y!=p.y || i128::from(s.attention).abs()>=(1i128<<46){return Err("statement");}
  let public_mask:Vec<_>=(0..256).map(|i|Scalar::new(u64::from(i<s.valid))).collect();
  let (expected_mask,_)=self.backend.commit(&public_mask,&mut self.backend.context()).map_err(|_|"mask")?;
  if p.mask!=expected_mask{return Err("mask commitment");}
  let (expected_attention,_)=self.backend.commit(&vec![signed(s.attention);256],&mut self.backend.context()).map_err(|_|"attention root")?;
  if p.attention_root!=expected_attention{return Err("attention commitment");}
  let binding=global_binding(&c.identity,c.dag,s.query,s.valid,s.attention,&[&p.query,&c.key,&c.value,&c.table,&p.scores,&p.mask,&p.masked_product,&p.masked_scores,&p.z,&p.c,&p.t,&p.y,&p.attention_root])?;
  let backends=routed_backends(self.params,&c.identity,c.dag,&binding)?;
  let mut state=VerifyState{backends:&backends,statement:s,commitments:c,proof:p,score:false,mask:false,softmax:false,dot:false};
  execute_verify_graph(&c.identity,&mut state)
 }
}

use super::*;

impl TwoQuery {
pub(super) fn request_key_model(&self,input:&Input,c:&Commitments)->Result<RequestKey,&'static str>{
  let s=self.static_data.as_ref().ok_or("static")?;
  if c.identity!=s.identity||c.dag!=registered(&s.identity,&[&c.key,&c.value,&c.table])? {return Err("static identity");}
  if input.query.iter().any(|q|!(-8..=8).contains(q))||input.valid.iter().any(|n|!(1..=256).contains(n)){return Err("domain");}
  let mut q=Vec::new();for v in input.query{q.extend(v.to_le_bytes());}
  let mut n=Vec::new();for v in input.valid{n.extend((v as u64).to_le_bytes());}
  Ok(RequestKey{dag:c.dag,static_commitments:c.identity.clone(),input:q,parameters:n,randomness:vec![],segment_state:vec![]})
 }
pub(super) fn compute_model(&self,input:&Input,c:&Commitments)->Result<(Output,Witness),&'static str>{
  self.request_key(input,c)?;let s=self.static_data.as_ref().ok_or("static")?;self.calls.set(self.calls.get()+1);
  execute_compute_graph(input,s)
 }
}

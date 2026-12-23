use super::*;

impl Attention {
pub(super) fn request_key_model(&self,input:&Input,c:&Commitments)->Result<RequestKey,&'static str>{
  let q=input.query;
  let s=self.static_data.as_ref().ok_or("no static data")?;
  if c.identity!=s.identity{return Err("static identity");}
  if !(-8..=8).contains(&q)||!(1..=256).contains(&input.valid){return Err("query or mask range");}
  let expected=registered_dag(&s.identity,&[&c.key,&c.value,&c.table])?;
  if c.dag!=expected{return Err("proof dag id");}
  Ok(RequestKey{dag:c.dag,static_commitments:c.identity.clone(),input:q.to_le_bytes().to_vec(),
   parameters:(input.valid as u64).to_le_bytes().to_vec(),randomness:vec![],segment_state:vec![]})
 }
pub(super) fn compute_model(&self,input:&Input,c:&Commitments)->Result<(Output,Witness),&'static str>{
  self.request_key(input,c)?;let s=self.static_data.as_ref().ok_or("no static data")?;
  self.calls.set(self.calls.get()+1);
  execute_compute_graph(input,s)
 }
}

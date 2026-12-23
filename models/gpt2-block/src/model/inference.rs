use super::*;

impl Block {
pub(super) fn request_key_model(&self,input:&Input,c:&Commitments)->Result<RequestKey,&'static str>{
  self.check(input,c)?;let mut bytes=Vec::new();for row in &input.0{for x in row{bytes.extend(x.to_le_bytes());}}
  Ok(RequestKey{dag:c.dag,static_commitments:c.spec.static_commitments.clone(),input:bytes,parameters:Vec::new(),randomness:Vec::new(),segment_state:Vec::new()})
 }
pub(super) fn compute_model(&self,input:&Input,c:&Commitments)->Result<(Output,Witness),&'static str>{
  self.check(input,c)?;self.calls.set(self.calls.get()+1);let (plan,slots,_,root)=try_build(&self.backend,Some(&c.spec))?;let mut entries=values(self.seed);
  entries.insert("input",packed_input(input));let inputs:Vec<_>=slots.iter().map(|(name,slot)|(*slot,entries[name].as_slice())).collect();
  let tables=plan.compute_from_terminals(&inputs,|p,s,phase|self.drive(p,s,phase))?;
  let output=Output(tables.get(&root).ok_or("output")?.iter().copied().map(signed_value).collect());
  Ok((output,Witness{tables}))
 }
}

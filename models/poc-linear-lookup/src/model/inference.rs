use super::*;

impl LinearLookup {
pub(super) fn request_key_model(&self,i:&Input,c:&Commitments)->Result<RequestKey,&'static str>{self.check(i,c)?;
  let mut input=i.a.clone();input.extend(&i.b);Ok(RequestKey{dag:c.dag,static_commitments:c.identity.clone(),input,
   parameters:vec![],randomness:vec![],segment_state:vec![]})}
pub(super) fn compute_model(&self,i:&Input,c:&Commitments)->Result<(Output,Witness),&'static str>{
  self.check(i,c)?;self.calls.set(self.calls.get()+1);let (g,order,_)=graph_compute(&c.identity,&c.table)?;
  let mut s=Compute{input:i.clone(),table:self.table.clone(),index:None,output:None};
  run(g,order,Phase::Compute,&mut s,compute_linear,compute_lookup,None)?;
  let output=s.output.ok_or("output")?;Ok((output.clone(),Witness{index:s.index.ok_or("index")?,output}))
 }
}

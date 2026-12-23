use super::*;

impl LinearLookup {
pub(super) fn verify_model(&self,s:&Statement,c:&Commitments,p:&Proof)->Result<(),&'static str>{
  if self.approved!=Some(c.dag){return Err("unapproved proof dag");}
  self.check(&s.input,c)?;if s.output.0.len()!=N||s.output.0.iter().any(|v|*v>65535){return Err("output");}
  let (a,_)=commit(&self.backend,&scalars(&s.input.a))?;let (b,_)=commit(&self.backend,&scalars(&s.input.b))?;
  let (out,_)=commit(&self.backend,&scalars(&s.output.0))?;let seed=binding(c,&[&a,&b,&p.index,&out,&c.table])?;
  let backends=routed_backends(self.p,&c.identity,&c.table,c.dag,&seed)?;
  let bytes=bincode::serialize(p).map_err(|_|"proof encoding")?;let proof:Proof=bincode::deserialize(&bytes).map_err(|_|"proof decoding")?;
  let mut state=VerifyState{backends,a,b,index:proof.index,output:out,table:c.table.clone(),linear:proof.linear,lookup:proof.lookup};
  let _audit=zkie_graph::claim_audit::begin()?;
  let (g,order,_)=graph(&c.identity,&c.table)?;run(g,order,Phase::Verify,&mut state,verify_linear,verify_lookup,Some(audit_data))
 }
}

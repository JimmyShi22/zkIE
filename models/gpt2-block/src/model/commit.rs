use super::*;

impl Block {
pub(super) fn commit_model(&self)->Result<Commitments,&'static str>{
  let (_,slots,_,_)=try_build(&self.backend,None)?;let entries=configured_values(self.seed,self.config);let mut roots=HashMap::new();let mut data=HashMap::new();
  for (name,slot) in &slots{if *name=="input"{continue;}
   let (result,timing)=zkie_engine::timing::measure_node("commit",slot.0 as u64,||
    self.backend.commit(&entries[name],&mut self.backend.context()));
   let (r,d)=result.map_err(|_|"static commit")?;
   self.timings.borrow_mut().push(timing);
   roots.insert(*slot,r);data.insert(*slot,d);}
  let (spec,dag)=numeric_spec(&self.backend,self.params,self.seed,self.config,&roots)?;
  let _=try_build(&self.backend,Some(&spec))?;
  Ok(Commitments{roots,data:Some(data),spec,dag})
 }
}

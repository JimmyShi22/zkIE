use super::*;

impl Block {
pub(super) fn commit_model(&self)->Result<Commitments,&'static str>{
  let (_,slots,_,_)=try_build(&self.backend,None)?;let entries=values(self.seed);let mut roots=HashMap::new();let mut data=HashMap::new();
  for (name,slot) in &slots{if *name=="input"{continue;}let t=std::time::Instant::now();
   let (r,d)=self.backend.commit(&entries[name],&mut self.backend.context()).map_err(|_|"static commit")?;
   self.timings.borrow_mut().push(NodeTiming{phase:"commit",node:slot.0 as u64,nanos:t.elapsed().as_nanos()});
   roots.insert(*slot,r);data.insert(*slot,d);}
  let (spec,dag)=numeric_spec(&self.backend,self.params,self.seed,&roots)?;
  let _=try_build(&self.backend,Some(&spec))?;
  Ok(Commitments{roots,data:Some(data),spec,dag})
 }
}

use super::*;

impl LinearLookup {
pub(super) fn prove_witness_model(&self,i:&Input,c:&Commitments,execution:ProvingInput<'_,Output,Witness>)->Result<Proof,&'static str>{
  self.check(i,c)?;let (output,w)=execution.values();if output!=&w.output{return Err("witness");}
  let (a,ad)=commit(&self.backend,&scalars(&i.a))?;let (b,bd)=commit(&self.backend,&scalars(&i.b))?;
  let (index,id)=commit(&self.backend,&scalars(&w.index))?;let (out,od)=commit(&self.backend,&scalars(&output.0))?;
  let seed=binding(c,&[&a,&b,&index,&out,&c.table])?;
  let backends=routed_backends(self.p,&c.identity,&c.table,c.dag,&seed)?;
  let mut s=ProveState{backends,a,b,index:index.clone(),output:out,table:c.table.clone(),ad,bd,id,od,
   td:c.data.clone().ok_or("table data")?,indices:w.index.clone(),values:scalars(&output.0),table_values:scalars(&self.table),
   linear:None,lookup:None};
  let (g,order,_)=graph(&c.identity,&c.table)?;run(g,order,Phase::Prove,&mut s,prove_linear,prove_lookup,None)?;
  Ok(Proof{index,linear:s.linear.ok_or("linear proof")?,lookup:s.lookup.ok_or("lookup proof")?})
 }
}

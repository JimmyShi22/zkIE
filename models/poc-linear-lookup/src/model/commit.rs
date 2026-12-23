use super::*;

impl LinearLookup {
pub(super) fn commit_model(&self)->Result<Commitments,&'static str>{let _frozen_template=build_graph(&self.identity,None,true)?;
  let (table,data)=commit(&self.backend,&scalars(&self.table))?;
  let dag=graph(&self.identity,&table)?.2;Ok(Commitments{table,data:Some(data),identity:self.identity.clone(),dag})}
}

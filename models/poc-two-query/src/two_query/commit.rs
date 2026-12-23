use super::*;

impl TwoQuery {
pub(super) fn commit_model(&self)->Result<Commitments,&'static str>{
  let s=self.static_data.as_ref().ok_or("static")?;
  let _frozen_template=crate::two_query_graph::compile(&s.identity)?;
  let (key,kd)=commit(&self.b9,&scalars(&key_column(&s.keys)))?;
  let (value,vd)=commit(&self.b8,&scalars(&s.values))?;
  let (table,td)=commit(&self.b8,&s.table.iter().copied().map(Scalar::new).collect::<Vec<_>>())?;
  let dag=registered(&s.identity,&[&key,&value,&table])?;
  Ok(Commitments{key,value,table,identity:s.identity.clone(),dag,key_data:Some(kd),value_data:Some(vd),table_data:Some(td)})
 }
}

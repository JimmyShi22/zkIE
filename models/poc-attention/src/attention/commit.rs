use super::*;

impl Attention {
pub(super) fn commit_model(&self)->Result<Commitments,&'static str>{
  let s=self.static_data.as_ref().ok_or("no static data")?;
  let _frozen_template=crate::attention_graph::compile(&s.identity)?;
  let (key,kd)=self.backend.commit(&scalar_vec(&s.keys),&mut self.backend.context()).map_err(|_|"key commitment")?;
  let (value,vd)=self.backend.commit(&scalar_vec(&s.values),&mut self.backend.context()).map_err(|_|"value commitment")?;
  let table:Vec<_>=s.table.iter().copied().map(Scalar::new).collect();
  let (table,td)=self.backend.commit(&table,&mut self.backend.context()).map_err(|_|"table commitment")?;
  let dag=registered_dag(&s.identity,&[&key,&value,&table])?;
  Ok(Commitments{key,value,table,identity:s.identity.clone(),dag,key_data:Some(kd),value_data:Some(vd),table_data:Some(td)})
 }
}

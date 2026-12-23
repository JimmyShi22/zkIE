use super::*;

impl Attention {
pub(super) fn prove_witness_model(&self,input:&Input,c:&Commitments,execution:ProvingInput<'_,Output,Witness>)->Result<Proof,&'static str>{
  let (out,w)=execution.values();if out!=&w.output{return Err("witness output");}
  let q=input.query;
  let static_data=self.static_data.as_ref().ok_or("no static data")?;
  let (query,query_data)=self.backend.commit(&scalar_vec(&w.query),&mut self.backend.context()).map_err(|_|"query")?;
  let (scores,scores_data)=self.backend.commit(&scalar_vec(&w.scores),&mut self.backend.context()).map_err(|_|"scores")?;
  let (mask,mask_data)=self.backend.commit(&scalar_vec(&w.mask),&mut self.backend.context()).map_err(|_|"mask")?;
  let (masked_product,masked_product_data)=self.backend.commit(&scalar_vec(&w.masked_product),&mut self.backend.context()).map_err(|_|"mask product")?;
  let (masked_scores,masked_scores_data)=self.backend.commit(&scalar_vec(&w.masked_scores),&mut self.backend.context()).map_err(|_|"masked scores")?;
  let (y,y_data)=self.backend.commit(&scalar_vec(&out.y),&mut self.backend.context()).map_err(|_|"y")?;
  let (z,z_data)=self.backend.commit(&scalar_vec(&w.max.z),&mut self.backend.context()).map_err(|_|"z")?;
  let c_values=vec![signed(w.max.maximum);256];
  let (c_root,c_data)=self.backend.commit(&c_values,&mut self.backend.context()).map_err(|_|"c")?;
  let t_values:Vec<_>=w.exp.output.iter().copied().map(Scalar::new).collect();
  let (t,t_data)=self.backend.commit(&t_values,&mut self.backend.context()).map_err(|_|"t")?;
  let (attention_root,attention_data)=self.backend.commit(&vec![signed(out.attention);256],&mut self.backend.context()).map_err(|_|"attention root")?;
  let binding=global_binding(&c.identity,c.dag,q,input.valid,out.attention,&[&query,&c.key,&c.value,&c.table,&scores,&mask,&masked_product,&masked_scores,&z,&c_root,&t,&y,&attention_root])?;
  let backends=routed_backends(self.params,&c.identity,c.dag,&binding)?;
  let mut state=ProveState{backends:&backends,input,commitments:c,witness:w,output:out,static_data,
   query:&query,query_data:&query_data,scores:&scores,scores_data:&scores_data,
   mask:&mask,mask_data:&mask_data,masked_product:&masked_product,masked_product_data:&masked_product_data,
   masked_scores:&masked_scores,masked_scores_data:&masked_scores_data,y:&y,y_data:&y_data,
   z:&z,z_data:&z_data,t:&t,t_data:&t_data,c_root:&c_root,c_data:&c_data,attention_root:&attention_root,attention_data:&attention_data,
   query_broadcast:None,score:None,mask_product:None,mask_relation:None,softmax:None,dot:None,attention_proof:None};
  execute_prove_graph(&c.identity,&mut state)?;
  let query_broadcast=state.query_broadcast.take().ok_or("query proof")?;
  let score=state.score.take().ok_or("score proof")?;
  let mask_product=state.mask_product.take().ok_or("mask proof")?;
  let mask_relation=state.mask_relation.take().ok_or("mask relation")?;
  let softmax=state.softmax.take().ok_or("softmax proof")?;
  let dot=state.dot.take().ok_or("dot proof")?;
  let attention_proof=state.attention_proof.take().ok_or("attention proof")?;
  drop(state);
  Ok(Proof{query,scores,mask,masked_product,masked_scores,y,z,t,c:c_root,attention_root,attention_proof,query_broadcast,score,mask_product,mask_relation,softmax,dot})
 }
}

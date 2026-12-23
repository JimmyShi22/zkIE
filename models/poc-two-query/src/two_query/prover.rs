use super::*;

impl TwoQuery {
pub(super) fn prove_witness_model(&self,input:&Input,c:&Commitments,execution:ProvingInput<'_,Output,Witness>)->Result<Proof,&'static str>{
  let (output,w)=execution.values();if output!=&w.output||w.rows.len()!=2{return Err("witness");}
  let s=self.static_data.as_ref().ok_or("static")?;
  let (query,qd)=commit(&self.b9,&scalars(&w.query))?;let (scores,sd)=commit(&self.b9,&scalars(&w.scores))?;
  let (mask,md)=commit(&self.b9,&scalars(&w.mask))?;let (masked_product,mpd)=commit(&self.b9,&scalars(&w.masked_product))?;
  let (masked,xmd)=commit(&self.b9,&scalars(&w.masked))?;
  let mut rows=Vec::new();
  for i in 0..2 {
   let r=&w.rows[i];let (x,xd)=commit(&self.b8,&scalars(&r.x))?;
   let (y,yd)=commit(&self.b8,&scalars(&output.y[i]))?;let (z,zd)=commit(&self.b8,&scalars(&r.max.z))?;
   let (t,td)=commit(&self.b8,&r.exp.output.iter().copied().map(Scalar::new).collect::<Vec<_>>())?;
   let (croot,cd)=commit(&self.b8,&vec![signed(r.max.maximum);256])?;
   let (attention_root,attention_data)=commit(&self.b8,&vec![signed(output.attention[i]);256])?;
   rows.push((x,xd,y,yd,z,zd,t,td,croot,cd,attention_root,attention_data));
  }
  let mut roots=vec![&query,&c.key,&c.value,&c.table,&scores,&mask,&masked_product,&masked];
  for r in &rows {roots.extend([&r.0,&r.2,&r.4,&r.6,&r.8,&r.10]);}
  let bind=binding(c,input,output,&roots)?;
  let backends=routed_backends(self.p8,&c.identity,c.dag,&bind)?;
  let mut state=ProveState{backends:&backends,commitments:c,witness:w,output,static_data:s,
   query:&query,qd:&qd,scores:&scores,sd:&sd,mask:&mask,md:&md,masked_product:&masked_product,mpd:&mpd,
   masked:&masked,xmd:&xmd,rows:&rows,score:None,mask_product:None,mask_relation:None,
   links:[None,None],softmax:[None,None],dot:[None,None],attention_proof:[None,None]};
  execute_prove_graph(&c.identity,&mut state)?;
  let score=state.score.take().ok_or("score proof")?;
  let mask_product=state.mask_product.take().ok_or("mask proof")?;
  let mask_relation=state.mask_relation.take().ok_or("mask relation")?;
  let mut proofs=Vec::new();
  for (i,r) in rows.iter().enumerate(){
   proofs.push(RowProof{x:r.0.clone(),y:r.2.clone(),z:r.4.clone(),t:r.6.clone(),c:r.8.clone(),attention_root:r.10.clone(),
    link:state.links[i].take().ok_or("link proof")?,softmax:state.softmax[i].take().ok_or("softmax proof")?,
    dot:state.dot[i].take().ok_or("dot proof")?,attention_proof:state.attention_proof[i].take().ok_or("attention proof")?});
  }
  drop(state);
  Ok(Proof{query,scores,mask,masked_product,masked,score,mask_product,mask_relation,rows:proofs})
 }
}

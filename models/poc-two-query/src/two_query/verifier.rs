use super::*;

impl TwoQuery {
pub(super) fn verify_model(&self,s:&Statement,c:&Commitments,p:&Proof)->Result<(),&'static str>{
  if self.approved!=Some(c.dag){return Err("unapproved proof dag");}
  if p.rows.len()!=2||s.query.iter().any(|q|!(-8..=8).contains(q))||s.valid.iter().any(|n|!(1..=256).contains(n))||
   s.attention.iter().any(|v|i128::from(*v).abs()>=(1i128<<46))||s.y[0]!=p.rows[0].y||s.y[1]!=p.rows[1].y {return Err("statement");}
  if c.dag!=registered(&c.identity,&[&c.key,&c.value,&c.table])?{return Err("dag");}
  let input=Input{query:s.query,valid:s.valid};
  let output=Output{y:[vec![],vec![]],attention:s.attention};
  let (query,_)=commit(&self.b9,&scalars(&query_column(&input)))?;
  let (mask,_)=commit(&self.b9,&scalars(&mask_column(&input)))?;
  if query!=p.query||mask!=p.mask{return Err("public data");}
  for i in 0..2 {let (expected,_)=commit(&self.b8,&vec![signed(s.attention[i]);256])?;
   if p.rows[i].attention_root!=expected{return Err("attention commitment");}}
  let mut roots=vec![&p.query,&c.key,&c.value,&c.table,&p.scores,&p.mask,&p.masked_product,&p.masked];
  for r in &p.rows {roots.extend([&r.x,&r.y,&r.z,&r.t,&r.c,&r.attention_root]);}
  let bind=binding(c,&input,&output,&roots)?;
  let backends=routed_backends(self.p8,&c.identity,c.dag,&bind)?;
  let mut state=VerifyState{backends:&backends,statement:s,commitments:c,proof:p,score:false,mask:false,
   links:[false,false],softmax:[false,false],dot:[false,false]};
  execute_verify_graph(&c.identity,&mut state)
 }
}

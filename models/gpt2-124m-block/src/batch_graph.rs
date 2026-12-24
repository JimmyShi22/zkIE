//! A 256-lane block contains every token, with a feature sub-block per token.
use std::collections::BTreeMap;
use zkie_graph::{builder::Builder,composable::Plan,executable::Slot};
use crate::Config;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Layout { pub tokens:usize, pub lanes:usize, pub feature_bits:u8, pub features_per_chunk:usize, pub chunks:usize }
impl Layout {
 pub fn new(tokens:usize)->Result<Self,&'static str>{
  if !tokens.is_power_of_two() || !(2..=512).contains(&tokens){return Err("unsupported token batch");}
  let lanes=if tokens<=256{256}else{512};let features_per_chunk=lanes/tokens;
  if 768%features_per_chunk!=0{return Err("unsupported feature layout");}
  Ok(Self{tokens,lanes,feature_bits:features_per_chunk.trailing_zeros() as u8,features_per_chunk,chunks:768/features_per_chunk})
 }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Kind { Mean,Scale,Output(usize) }
pub struct Built {pub plan:Plan,pub slots:BTreeMap<String,Slot>,pub root:Slot}
fn terminal(g:&mut Builder,m:&mut BTreeMap<String,Slot>,name:String,is_static:bool)->Slot{
 let s=if is_static{g.static_terminal()}else{g.terminal()};m.insert(name,s);s
}
fn row_value(g:&mut Builder,m:&mut BTreeMap<String,Slot>,name:&str,features:u8)->Result<Slot,&'static str>{
 let mut x=terminal(g,m,name.into(),false);
 for bit in 0..features{x=g.broadcast(x,bit,false)?;}Ok(x)
}
pub fn build(layout:Layout,kind:Kind,config:Config,spec:Option<&zkie_graph::numeric_contract::CompiledSpec>)->Result<Built,&'static str>{
 if let Kind::Output(i)=kind {if i>=layout.chunks{return Err("chunk");}}
 let mut g=Builder::new();let mut slots=BTreeMap::new();
 let chunks:Vec<Slot>=match kind{
  Kind::Mean|Kind::Scale=>(0..layout.chunks).map(|i|terminal(&mut g,&mut slots,format!("x{i}"),false)).collect(),
  Kind::Output(i)=>vec![terminal(&mut g,&mut slots,format!("x{i}"),false)],
 };
 let a=row_value(&mut g,&mut slots,"a",layout.feature_bits)?;
 let root=match kind{
  Kind::Mean=>{
   let mut total=None;
   for mut x in chunks{for bit in 0..layout.feature_bits{x=g.sum(x,bit)?;}total=Some(match total{Some(v)=>g.add_op(v,x)?,None=>x});}
   let count=terminal(&mut g,&mut slots,"count".into(),true);let mean=g.floor_div(total.ok_or("chunks")?,count)?;g.sub(mean,a)?
  },
  Kind::Scale=>{
   let mut total=None;
   for x in chunks{let d=g.sub(x,a)?;let mut sq=g.mul(d,d)?;for bit in 0..layout.feature_bits{sq=g.sum(sq,bit)?;}total=Some(match total{Some(v)=>g.add_op(v,sq)?,None=>sq});}
   let e=terminal(&mut g,&mut slots,"epsilon".into(),true);let q=g.add_op(total.ok_or("chunks")?,e)?;let r=g.sqrt(q)?;
   let one=terminal(&mut g,&mut slots,"one".into(),true);let rp=g.add_op(r,one)?;let min=terminal(&mut g,&mut slots,"lmin".into(),true);let l=g.max(rp,min)?;
   let t=terminal(&mut g,&mut slots,"target".into(),true);let expected=g.floor_div(t,l)?;
   let b=row_value(&mut g,&mut slots,"b",layout.feature_bits)?;g.sub(expected,b)?
  },
  Kind::Output(i)=>{
   let b=row_value(&mut g,&mut slots,"b",layout.feature_bits)?;let delta=g.sub(chunks[0],a)?;let n=g.mul(delta,b)?;
   let floor_config=crate::model::floor_config(config)?;
   let z=g.floor_div_const(n,floor_config)?;
   let gamma=terminal(&mut g,&mut slots,format!("gamma{i}"),true);let beta=terminal(&mut g,&mut slots,format!("beta{i}"),true);
   let prod=g.mul(z,gamma)?;let y=g.floor_div_const(prod,floor_config)?;g.add_op(y,beta)?
  }
 };
 let plan=match spec{Some(s)=>g.finish_numeric(root,s)?,None=>g.finish(root,true)?};
 Ok(Built{plan,slots,root})
}

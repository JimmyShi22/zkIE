//! Each feature chunk contains 256 features across the entire token batch.
use std::collections::BTreeMap;
use crate::{builder::Builder,composable::Plan,executable::Slot,numeric_contract::CompiledSpec};
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Config {pub floor:zkie_core::protocols::constant_floor::Config,pub mean:zkie_core::protocols::constant_divisor::Config,pub epsilon:u128,pub target:u128,pub l_min:u128}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Layout { pub tokens:usize, pub lanes:usize, pub feature_bits:u8, pub features_per_chunk:usize, pub chunks:usize }
impl Layout {
 pub fn new(tokens:usize,features:usize)->Result<Self,&'static str>{
  if !tokens.is_power_of_two() || !(2..=512).contains(&tokens){return Err("unsupported token batch");}
  let features_per_chunk=256;let lanes=tokens.checked_mul(features_per_chunk).ok_or("shape overflow")?;
  if features==0||features%features_per_chunk!=0||lanes>(1<<20){return Err("unsupported feature layout");}
  Ok(Self{tokens,lanes,feature_bits:features_per_chunk.trailing_zeros() as u8,features_per_chunk,chunks:features/features_per_chunk})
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
pub fn build(layout:Layout,kind:Kind,config:Config,spec:Option<&CompiledSpec>)->Result<Built,&'static str>{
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
   if config.mean.divisor as usize!=layout.chunks*layout.features_per_chunk{return Err("mean divisor");}let mean=g.floor_divisor(total.ok_or("chunks")?,config.mean)?;g.sub(mean,a)?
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
   let floor_config=config.floor;
   let z=g.floor_div_const(n,floor_config)?;
   let gamma=terminal(&mut g,&mut slots,format!("gamma{i}"),true);let beta=terminal(&mut g,&mut slots,format!("beta{i}"),true);
   let prod=g.mul(z,gamma)?;let y=g.floor_div_const(prod,floor_config)?;g.add_op(y,beta)?
  }
 };
 let plan=match spec{Some(s)=>g.finish_numeric(root,s)?,None=>g.finish(root,true)?};
 Ok(Built{plan,slots,root})
}

/// One tensor relation, internally composed from mean, scale and feature
/// proofs. All subproofs share the caller's named terminal commitments.
/// The verifier must authenticate the supplied terminal roots and public output.
pub struct TensorLayerNorm {pub layout:Layout,pub config:Config}
/// A receipt is issued only after all internal plans finish successfully.
pub struct Coverage {ports:[bool;6]}
impl Coverage {pub fn has(&self,port:TensorPort)->bool{let i=match port{TensorPort::X=>0,TensorPort::A=>1,TensorPort::B=>2,TensorPort::Gamma=>3,TensorPort::Beta=>4,TensorPort::Y=>5};self.ports[i]}}
impl TensorLayerNorm {
 pub fn new(layout:Layout,config:Config)->Result<Self,&'static str>{
  let features=layout.chunks.checked_mul(layout.features_per_chunk).ok_or("feature shape")?;
  if Layout::new(layout.tokens,features)?!=layout{return Err("tensor shape");}
  if config.mean.divisor as usize!=features{return Err("mean divisor");}
  config.floor.validate()?;config.mean.validate()?;
  if config.epsilon==0||config.target==0||config.l_min==0||[config.epsilon,config.target,config.l_min].iter().any(|&v|v>i64::MAX as u128){return Err("tensor configuration");}Ok(Self{layout,config})
 }
 /// Compute one shared mean and scale per row using checked integers.
 pub fn auxiliary(&self,input:&[Vec<i64>])->Result<(Vec<i64>,Vec<i64>),&'static str>{
  if input.len()!=self.layout.tokens{return Err("token count");}
  let features=self.layout.chunks*self.layout.features_per_chunk;let(mut means,mut scales)=(Vec::new(),Vec::new());
  for row in input {if row.len()!=features{return Err("feature count");}let sum=row.iter().try_fold(0i128,|a,&v|a.checked_add(v as i128).ok_or("sum overflow"))?;
   let mean=sum.div_euclid(features as i128);let mut q=self.config.epsilon;
   for &x in row {let d=(x as i128).checked_sub(mean).ok_or("delta")?;let d2=d.checked_mul(d).ok_or("square")?;q=q.checked_add(d2 as u128).ok_or("variance")?;}
   let(mut lo,mut hi)=(0u128,1u128<<64);while lo+1<hi{let m=lo+(hi-lo)/2;if m.checked_mul(m).is_some_and(|v|v<=q){lo=m}else{hi=m}}
   let denominator=lo.checked_add(1).ok_or("root overflow")?.max(self.config.l_min);let scale=self.config.target/denominator;if scale==0{return Err("zero scale");}
   means.push(i64::try_from(mean).map_err(|_|"mean range")?);scales.push(i64::try_from(scale).map_err(|_|"scale range")?);
  }Ok((means,scales))
 }
 fn coverage(&self,specs:&[CompiledSpec])->Result<Coverage,&'static str>{
  let kinds=self.kinds();if specs.len()!=kinds.len(){return Err("tensor coverage shape");}
  for(i,kind)in kinds.into_iter().enumerate(){let built=self.plan(kind,Some(&specs[i]))?;let mut expected=std::collections::BTreeSet::new();
   match kind {Kind::Mean=>{for c in 0..self.layout.chunks{expected.insert(format!("x{c}"));}expected.insert("a".into());},
    Kind::Scale=>{for c in 0..self.layout.chunks{expected.insert(format!("x{c}"));}for n in ["a","b","epsilon","one","lmin","target"]{expected.insert(n.into());}},
    Kind::Output(c)=>{for n in [format!("x{c}"),"a".into(),"b".into(),format!("gamma{c}"),format!("beta{c}")]{expected.insert(n);}}}
   if built.slots.keys().cloned().collect::<std::collections::BTreeSet<_>>()!=expected{return Err("tensor terminal coverage");}
  }Ok(Coverage{ports:[true;6]})
 }
 pub fn kinds(&self)->Vec<Kind>{let mut v=vec![Kind::Mean,Kind::Scale];v.extend((0..self.layout.chunks).map(Kind::Output));v}
 pub fn plan(&self,kind:Kind,spec:Option<&CompiledSpec>)->Result<Built,&'static str>{build(self.layout,kind,self.config,spec)}
 pub fn compute<F>(&self,specs:&[CompiledSpec],dynamic:&BTreeMap<String,Vec<i64>>,statics:&BTreeMap<String,Vec<i64>>,mut drive:F)->Result<(Vec<std::collections::HashMap<Slot,Vec<zkie_core::pcs::whir::Scalar>>>,Coverage),&'static str>
 where F:FnMut(Kind,&crate::executable::Program<crate::composable::ComputeState,&'static str>,&mut crate::composable::ComputeState,crate::executable::Phase)->Result<(),&'static str>{
  let kinds=self.kinds();if kinds.len()!=specs.len(){return Err("tensor shape");}
  let mut result=Vec::new();for(i,kind)in kinds.into_iter().enumerate(){let built=self.plan(kind,Some(&specs[i]))?;
   let entries:std::collections::HashMap<_,Vec<_>>=built.slots.iter().map(|(name,slot)|Ok((*slot,dynamic.get(name).or_else(||statics.get(name)).ok_or("tensor input")?.iter().map(|&v|signed(v)).collect()))).collect::<Result<_,&'static str>>()?;
   let inputs:Vec<_>=entries.iter().map(|(s,v)|(*s,v.as_slice())).collect();let tables=built.plan.compute_from_terminals(&inputs,|p,s,phase|drive(kind,p,s,phase))?;
   if matches!(kind,Kind::Mean|Kind::Scale)&&tables.get(&built.root).is_none_or(|v|v.iter().any(|x|*x!=zkie_core::pcs::whir::Scalar::new(0))){return Err("tensor auxiliary constraint");}result.push(tables);
  }Ok((result,self.coverage(specs)?))
 }
 /// Reassemble the exact signed tensor emitted by the feature relations.
 pub fn output(&self,specs:&[CompiledSpec],tables:&[std::collections::HashMap<Slot,Vec<zkie_core::pcs::whir::Scalar>>])->Result<Vec<Vec<i64>>,&'static str>{
  use p3_field::PrimeField64;
  if specs.len()!=self.layout.chunks+2||tables.len()!=specs.len(){return Err("tensor shape");}
  let f=self.layout.features_per_chunk;let mut out=vec![vec![0;self.layout.chunks*f];self.layout.tokens];
  for i in 0..self.layout.chunks{let b=self.plan(Kind::Output(i),Some(&specs[i+2]))?;let values=tables[i+2].get(&b.root).ok_or("tensor output")?;if values.len()!=self.layout.lanes{return Err("tensor output shape");}
   for (j,v) in values.iter().enumerate(){let n=v.as_canonical_u64();const P:u64=18446744069414584321;out[j/f][i*f+j%f]=if n>P/2{(n as i128-P as i128) as i64}else{n as i64};}
  }Ok(out)
 }
 pub fn prove<F>(&self,b:&zkie_core::pcs::whir::Backend,specs:&[CompiledSpec],dynamic_roots:&BTreeMap<String,zkie_core::pcs::whir::Commitment>,static_roots:&BTreeMap<String,zkie_core::pcs::whir::Commitment>,dynamic_data:&BTreeMap<String,zkie_core::pcs::whir::ProverData>,static_data:&BTreeMap<String,zkie_core::pcs::whir::ProverData>,tables:&[std::collections::HashMap<Slot,Vec<zkie_core::pcs::whir::Scalar>>],expected:&[Vec<zkie_core::pcs::whir::Scalar>],drive:F)->Result<(Vec<Vec<u8>>,Coverage),&'static str>
 where F:Sync+for<'a> Fn(Kind,&crate::executable::Program<crate::composable::State<'a>,&'static str>,&mut crate::composable::State<'a>,crate::executable::Phase)->Result<(),&'static str>{
  let kinds=self.kinds();if [specs.len(),tables.len(),expected.len()]!=[kinds.len();3]{return Err("tensor shape");}
  // Subproof transcripts are independent after the common, authenticated
  // inputs are fixed. Each worker builds and closes a complete internal plan.
  let out=std::thread::scope(|scope|->Result<Vec<Vec<u8>>,&'static str>{
   let mut workers=Vec::new();let drive=&drive;
   for(i,kind)in kinds.into_iter().enumerate(){workers.push(scope.spawn(move ||->Result<Vec<u8>,&'static str>{
    let built=self.plan(kind,Some(&specs[i]))?;
    if tables[i].get(&built.root)!=Some(&expected[i]){return Err("tensor output");}
    let roots=roots(&built.slots,dynamic_roots,static_roots)?;let mut openings=std::collections::HashMap::new();
    for(name,slot)in &built.slots{openings.insert(*slot,dynamic_data.get(name).or_else(||static_data.get(name)).ok_or("tensor opening")?.clone());}
    let w=crate::composable::Witness{tables:tables[i].iter().map(|(s,v)|(*s,v.as_slice())).collect(),openings};
    built.plan.prove(b,&roots,w,&expected[i],|p,s,phase|drive(kind,p,s,phase))?.to_bytes()
   }));}
   workers.into_iter().map(|w|w.join().map_err(|_|"tensor worker panic")?).collect()
  })?;
  Ok((out,self.coverage(specs)?))
 }
 pub fn verify<F>(&self,b:&zkie_core::pcs::whir::Backend,specs:&[CompiledSpec],dynamic_roots:&BTreeMap<String,zkie_core::pcs::whir::Commitment>,static_roots:&BTreeMap<String,zkie_core::pcs::whir::Commitment>,expected:&[Vec<zkie_core::pcs::whir::Scalar>],proofs:&[Vec<u8>],mut drive:F)->Result<Coverage,&'static str>
 where F:for<'a> FnMut(Kind,&crate::executable::Program<crate::composable::State<'a>,&'static str>,&mut crate::composable::State<'a>,crate::executable::Phase)->Result<(),&'static str>{
  let kinds=self.kinds();if [specs.len(),expected.len(),proofs.len()]!=[kinds.len();3]{return Err("tensor shape");}
  for(i,kind)in kinds.into_iter().enumerate(){let built=self.plan(kind,Some(&specs[i]))?;let roots=roots(&built.slots,dynamic_roots,static_roots)?;let proof=crate::composable::Proof::from_bytes(&proofs[i])?;
   built.plan.verify(b,&roots,&expected[i],&proof,|p,s,phase|drive(kind,p,s,phase))?;
  }self.coverage(specs)
 }
}
fn signed(x:i64)->zkie_core::pcs::whir::Scalar {use zkie_core::pcs::whir::Scalar;if x>=0{Scalar::new(x as u64)}else{Scalar::new(0)-Scalar::new(x.unsigned_abs())}}
fn roots(slots:&BTreeMap<String,Slot>,dynamic:&BTreeMap<String,zkie_core::pcs::whir::Commitment>,statics:&BTreeMap<String,zkie_core::pcs::whir::Commitment>)->Result<std::collections::HashMap<Slot,zkie_core::pcs::whir::Commitment>,&'static str>{slots.iter().map(|(n,s)|Ok((*s,dynamic.get(n).or_else(||statics.get(n)).ok_or("tensor root")?.clone()))).collect()}

/// Logical boundary of the tensor relation. The inner plans authenticate
/// the actual data claims; these six ports group their committed chunks.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum TensorPort{X,A,B,Gamma,Beta,Y}
const TENSOR_PORTS:[TensorPort;6]=[TensorPort::X,TensorPort::A,TensorPort::B,TensorPort::Gamma,TensorPort::Beta,TensorPort::Y];
/// A verifier-owned execution context must invoke the fixed tensor relation
/// and account for each logical data port after all internal claims close.
pub trait TensorRuntime {
 fn tensor(&mut self,op:&TensorLayerNorm,phase:crate::executable::Phase)->Result<(),&'static str>;
 fn data(&mut self,port:TensorPort,phase:crate::executable::Phase)->Result<(),&'static str>;
}
struct TensorOpNode{op:TensorLayerNorm,ports:Vec<(crate::PortId,Slot)>}
struct TensorDataNode{port:TensorPort,id:crate::PortId,slot:Slot}
impl<C:TensorRuntime> crate::executable::ExecutableNode<C> for TensorOpNode {
 type Error=&'static str;
 fn kind(&self)->crate::NodeKind{crate::NodeKind::Op}
 fn claim_ports(&self)->Vec<(crate::PortId,Slot)>{self.ports.clone()}
 fn compute(&self,c:&mut C)->Result<(),Self::Error>{c.tensor(&self.op,crate::executable::Phase::Compute)}
 fn prove(&self,c:&mut C)->Result<(),Self::Error>{c.tensor(&self.op,crate::executable::Phase::Prove)}
 fn verify(&self,c:&mut C)->Result<(),Self::Error>{c.tensor(&self.op,crate::executable::Phase::Verify)}
}
impl<C:TensorRuntime> crate::executable::ExecutableNode<C> for TensorDataNode {
 type Error=&'static str;
 fn kind(&self)->crate::NodeKind{crate::NodeKind::Data}
 fn claim_ports(&self)->Vec<(crate::PortId,Slot)>{vec![(self.id,self.slot)]}
 fn compute(&self,c:&mut C)->Result<(),Self::Error>{c.data(self.port,crate::executable::Phase::Compute)}
 fn prove(&self,c:&mut C)->Result<(),Self::Error>{c.data(self.port,crate::executable::Phase::Prove)}
 fn verify(&self,c:&mut C)->Result<(),Self::Error>{c.data(self.port,crate::executable::Phase::Verify)}
}
fn parent_graph()->Result<(crate::Graph,crate::NodeId,Vec<(crate::NodeId,crate::PortId,crate::PortId,Slot)>),&'static str>{
 use crate::{Direction,Edge,EdgeKind,Graph,NodeKind,Port};
 let mut g=Graph::default();let op=g.add_node(NodeKind::Op);let mut edges=Vec::new();
 for i in 0..TENSOR_PORTS.len(){let data=g.add_node(NodeKind::Data);
  let from=g.add_port(Port{node:op,kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"op port")?;
  let to=g.add_port(Port{node:data,kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"data port")?;
  g.add_edge(Edge{from,to,kind:EdgeKind::Claim}).map_err(|_|"tensor edge")?;edges.push((data,from,to,Slot(i)));
 }Ok((g,op,edges))
}
/// Canonical outer topology is bound into the model's ProofDAGId.
pub fn topology()->Result<Vec<u8>,&'static str>{Ok(parent_graph()?.0.canonical_topology())}
/// Build a one-operator tensor program; relation subprotocols stay internal.
pub fn program<C:TensorRuntime>(op:TensorLayerNorm)->Result<crate::executable::Program<C,&'static str>,&'static str>{
 use crate::executable::{ExecutableNode,Program};
 let(g,id,ports)=parent_graph()?;let mut order=vec![id];
 let op_ports=ports.iter().map(|(_,from,_,slot)|(*from,*slot)).collect();
 let mut nodes:Vec<(crate::NodeId,Box<dyn ExecutableNode<C,Error=&'static str>>)>=vec![(id,Box::new(TensorOpNode{op,ports:op_ports}))];
 for (i,(id,_,to,slot)) in ports.into_iter().enumerate(){order.push(id);nodes.push((id,Box::new(TensorDataNode{port:TENSOR_PORTS[i],id:to,slot})));}
 Program::new(g,order,nodes).map_err(|_|"tensor program")
}

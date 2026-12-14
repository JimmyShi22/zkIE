//! Restricted verifier-configured, single-consumer proof trees. This is a POC,
//! not a general claim aggregation, routing, serialization, or privacy scheme.
use std::{any::Any, collections::{HashMap, HashSet}, rc::Rc};
use crate::{Claim,Direction,Edge,EdgeKind,Graph,NodeKind,Port,PortId};
use crate::executable::{ExecutableNode,Phase,Program,Slot};
use crate::data_node::{DataNode,DataProof,Precision};
use crate::DataKind;
use zkie_core::{Transcript, mul_reduction, sumcheck::Field};
use zkie_core::pcs::whir::{Backend,Commitment,Context,GoldilocksSumcheckField as F,Opening,ProverData,Scalar};

type C = Claim<Vec<Scalar>, Scalar>;
pub type Item = Rc<dyn Any>;

/// Node logic and statement metadata are verifier-owned; proof objects cannot
/// choose a node implementation, ordering, roots, or a wiring configuration.
pub trait Relation: Any {
 fn kind(&self)->NodeKind;
 fn output(&self)->Slot;
 fn inputs(&self)->Vec<Slot>;
 fn bind(&self,ctx:&mut Context);
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>;
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>;
 fn verify(&self,s:&mut State<'_>,proof:&dyn Any)->Result<(),&'static str>;
}
/// Prover-only tables and opening data never enter the verifier's state.
pub struct Witness<'a>{pub tables:HashMap<Slot,&'a [Scalar]>,pub openings:HashMap<Slot,ProverData>}
pub struct State<'a>{pub backend:&'a Backend,ctx:Option<Context>,handoff:Option<Context>,target:Option<usize>,claims:HashMap<Slot,C>,roots:&'a HashMap<Slot,Commitment>,witness:Option<Witness<'a>>,proof:Vec<Option<Item>>,cursor:usize,bad:bool,active:Option<(Slot,Vec<Slot>)>}
impl State<'_>{
 pub fn transcript(&mut self)->Result<&mut Context,&'static str>{self.ctx.as_mut().ok_or("no transcript ownership")}
 pub fn take(&mut self,slot:Slot)->Result<C,&'static str>{if self.active.as_ref().map(|x|x.0)!=Some(slot){return Err("wrong output port");}self.claims.remove(&slot).ok_or("missing claim")}
 pub fn put(&mut self,slot:Slot,claim:C)->Result<(),&'static str>{if !self.active.as_ref().is_some_and(|x|x.1.contains(&slot)){return Err("wrong input port");}if self.claims.insert(slot,claim).is_some(){Err("duplicate claim")}else{Ok(())}}
 pub fn table(&self,slot:Slot)->Result<&[Scalar],&'static str>{self.witness.as_ref().and_then(|w|w.tables.get(&slot).copied()).ok_or("missing witness")}
}
fn bind_slot(ctx:&mut Context,label:&'static [u8],slot:Slot){ctx.append(label,&(slot.0 as u64).to_le_bytes());}
fn bind_pair(ctx:&mut Context,slot:Slot,value:Scalar){bind_slot(ctx,b"claim-slot",slot);ctx.append(b"claim-value",&F::encode(&value));}
fn eval(table:&[Scalar],p:&[Scalar])->Result<Scalar,&'static str>{
 if table.len()!=1usize.checked_shl(p.len() as u32).ok_or("size")?{return Err("shape");}
 Ok(table.iter().enumerate().fold(Scalar::new(0),|sum,(i,v)|sum+*v*p.iter().enumerate().fold(Scalar::new(1),|w,(j,r)|w*if (i>>j)&1==1 {*r}else{Scalar::new(1)-*r})))
}

/// Exact elementwise linear relation; both child values are bound before any
/// later node can draw challenges.
pub struct Add {pub out:Slot,pub left:Slot,pub right:Slot}
impl Relation for Add {
 fn kind(&self)->NodeKind{NodeKind::Op} fn output(&self)->Slot{self.out} fn inputs(&self)->Vec<Slot>{vec![self.left,self.right]}
 fn bind(&self,c:&mut Context){c.append(b"node-type",b"add-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{let out=crate::add_node::AddNode::compute::<F>(s.input(self.left)?,s.input(self.right)?).map_err(|_|"add compute")?;s.output(self.out,out)}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let c=s.take(self.out)?;let a=eval(s.table(self.left)?,&c.point)?;let b=eval(s.table(self.right)?,&c.point)?; self.apply(s,c,a,b)?;Ok(Rc::new((a,b)))}
 fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{let &(a,b)=p.downcast_ref::<(Scalar,Scalar)>().ok_or("add proof")?;let c=s.take(self.out)?;self.apply(s,c,a,b)}
}
impl Add {fn apply(&self,s:&mut State<'_>,c:C,a:Scalar,b:Scalar)->Result<(),&'static str>{let ca=C{point:c.point.clone(),value:a};let cb=C{point:c.point.clone(),value:b};crate::add_node::AddNode::verify::<F>(&c,&ca,&cb).map_err(|_|"add relation")?;bind_pair(s.transcript()?,self.left,a);bind_pair(s.transcript()?,self.right,b);s.put(self.left,ca)?;s.put(self.right,cb)}}

pub struct Mul {pub out:Slot,pub left:Slot,pub right:Slot}
struct MulProof {proof:mul_reduction::Proof<Scalar>,left:Scalar,right:Scalar}
impl Relation for Mul {
 fn kind(&self)->NodeKind{NodeKind::Op} fn output(&self)->Slot{self.out} fn inputs(&self)->Vec<Slot>{vec![self.left,self.right]}
 fn bind(&self,c:&mut Context){c.append(b"node-type",b"mul-cubic-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{let out=crate::mul_node::MulNode::compute::<F>(s.input(self.left)?,s.input(self.right)?).map_err(|_|"mul compute")?;s.output(self.out,out)}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let c=s.take(self.out)?;let a=s.table(self.left)?.to_vec();let b=s.table(self.right)?.to_vec();let (v,p,end)=crate::mul_node::MulNode::prove::<F,Context>(&a,&b,&c.point,s.transcript()?).map_err(|_|"mul prove")?;if v!=c.value{return Err("mul output");} let l=end.left;let r=end.right;self.apply(s,end.claim,l,r)?;Ok(Rc::new(MulProof{proof:p,left:l,right:r}))}
 fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{let p=p.downcast_ref::<MulProof>().ok_or("mul proof")?;let c=s.take(self.out)?;let end=crate::mul_node::MulNode::verify::<F,Context>(&c.point,&c.value,&p.proof,s.transcript()?).map_err(|_|"mul verify")?;self.apply(s,end,p.left,p.right)}
}
impl Mul {fn apply(&self,s:&mut State<'_>,end:mul_reduction::Terminal<Scalar>,left:Scalar,right:Scalar)->Result<(),&'static str>{if end.claim!=end.weight*left*right{return Err("mul terminal");}bind_pair(s.transcript()?,self.left,left);bind_pair(s.transcript()?,self.right,right);s.put(self.left,C{point:end.point.clone(),value:left})?;s.put(self.right,C{point:end.point,value:right})}}

/// Single-use virtual edge; no commitment is created or claimed here.
pub struct Virtual {pub out:Slot,pub upstream:Slot}
impl Relation for Virtual {
 fn kind(&self)->NodeKind{NodeKind::Data} fn output(&self)->Slot{self.out} fn inputs(&self)->Vec<Slot>{vec![self.upstream]}
 fn bind(&self,c:&mut Context){c.append(b"node-type",b"virtual-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{let v=s.input(self.upstream)?.to_vec();s.output(self.out,v)}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let c=s.take(self.out)?;let node=DataNode::<Commitment>::new(DataKind::Virtual,Precision::new(1).unwrap(),None).map_err(|_|"virtual")?;let pending=node.forward_virtual(&c).map_err(|_|"virtual")?;s.put(self.upstream,pending)?;Ok(Rc::new(()))}
 fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{p.downcast_ref::<()>().ok_or("virtual proof")?;let c=s.take(self.out)?;let node=DataNode::<Commitment>::new(DataKind::Virtual,Precision::new(1).unwrap(),None).map_err(|_|"virtual")?;let pending=node.forward_virtual(&c).map_err(|_|"virtual")?;s.put(self.upstream,pending)}
}
/// A leaf is authenticated only by the verifier-owned matching commitment.
pub struct Terminal {pub slot:Slot}
impl Relation for Terminal {
 fn kind(&self)->NodeKind{NodeKind::Data} fn output(&self)->Slot{self.slot} fn inputs(&self)->Vec<Slot>{vec![]}
 fn bind(&self,c:&mut Context){c.append(b"node-type",b"whir-terminal-v1");}
 fn compute(&self,_:&mut ComputeState)->Result<(),&'static str>{Err("missing terminal hint")}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let c=s.take(self.slot)?;let root=s.roots.get(&self.slot).ok_or("root")?.clone();let data=s.witness.as_mut().ok_or("witness")?.openings.remove(&self.slot).ok_or("opening data")?;let n=DataNode::new(DataKind::Dynamic,Precision::new(1).unwrap(),Some(root)).map_err(|_|"node")?;let backend=s.backend;let DataProof::Opening(p)=n.prove(backend,Some(data),&c,s.transcript()?).map_err(|_|"opening")? else{return Err("opening")};Ok(Rc::new(p))}
 fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{let c=s.take(self.slot)?;let n=DataNode::new(DataKind::Dynamic,Precision::new(1).unwrap(),Some(s.roots.get(&self.slot).ok_or("root")?.clone())).map_err(|_|"node")?;let backend=s.backend;n.verify_committed(backend,&c,p.downcast_ref::<Opening>().ok_or("opening proof")?,s.transcript()?).map_err(|_|"opening")}
}
/// Per-node restricted computation state. A hint is already present before
/// dispatch and causes that node to be skipped; a node cannot replace it.
pub struct ComputeState{tables:HashMap<Slot,Vec<Scalar>>,active:Option<(Slot,Vec<Slot>)>,cursor:usize,bad:bool}
impl ComputeState{
 pub fn input(&self,slot:Slot)->Result<&[Scalar],&'static str>{if !self.active.as_ref().is_some_and(|x|x.1.contains(&slot)){return Err("wrong input port");}self.tables.get(&slot).map(Vec::as_slice).ok_or("missing input")}
 pub fn output(&mut self,slot:Slot,value:Vec<Scalar>)->Result<(),&'static str>{if self.active.as_ref().map(|x|x.0)!=Some(slot)||value.len()!=256||self.tables.contains_key(&slot){return Err("invalid output");}self.tables.insert(slot,value);Ok(())}
}
struct ComputeNode{index:usize,rel:Rc<dyn Relation>,ports:Vec<(PortId,Slot)>}
impl ExecutableNode<ComputeState> for ComputeNode{
 type Error=&'static str;
 fn kind(&self)->NodeKind{self.rel.kind()}
 fn claim_ports(&self)->Vec<(PortId,Slot)>{self.ports.clone()}
 fn compute(&self,s:&mut ComputeState)->Result<(),Self::Error>{
  if s.bad||s.cursor!=self.index{s.bad=true;return Err("compute order");}
  if !s.tables.contains_key(&self.rel.output()){
   s.active=Some((self.rel.output(),self.rel.inputs()));let result=self.rel.compute(s);s.active=None;
   if let Err(e)=result{s.bad=true;return Err(e);}
   if !s.tables.contains_key(&self.rel.output()){s.bad=true;return Err("missing computed output");}
  }
  s.cursor+=1;Ok(())
 }
 fn prove(&self,_:&mut ComputeState)->Result<(),Self::Error>{Err("compute only")}
 fn verify(&self,_:&mut ComputeState)->Result<(),Self::Error>{Err("compute only")}
}
struct Adapter {index:usize,rel:Rc<dyn Relation>,ports:Vec<(PortId,Slot)>,transcript:bool,next:Option<usize>}
impl Adapter {
 fn enter(&self,s:&mut State<'_>)->Result<(),&'static str>{
  if s.bad||s.cursor!=self.index{s.bad=true;return Err("node order");}
  if self.transcript {if s.target!=Some(self.index){s.bad=true;return Err("transcript edge");}s.ctx=Some(s.handoff.take().ok_or("transcript missing")?);}
  Ok(())
 }
 fn leave(&self,s:&mut State<'_>)->Result<(),&'static str>{
  if self.transcript {s.handoff=Some(s.ctx.take().ok_or("transcript missing")?);s.target=self.next;}
  Ok(())
 }
}
impl<'a> ExecutableNode<State<'a>> for Adapter {
 type Error=&'static str;
 fn kind(&self)->NodeKind{self.rel.kind()}
 fn claim_ports(&self)->Vec<(PortId,Slot)>{self.ports.clone()}
 fn compute(&self,_:&mut State<'a>)->Result<(),Self::Error>{Err("compute unavailable")}
 fn prove(&self,s:&mut State<'a>)->Result<(),Self::Error>{
  self.enter(s)?;let before=s.claims.clone();s.active=Some((self.rel.output(),self.rel.inputs()));let r=self.rel.prove(s);s.active=None;
  let r=r.and_then(|p|{check_transition(&before,&s.claims,self.rel.as_ref())?;self.leave(s)?;Ok(p)});
  match r{Ok(p)=>{s.proof.push(Some(p));s.cursor+=1;Ok(())},Err(e)=>{s.bad=true;Err(e)}}
 }
 fn verify(&self,s:&mut State<'a>)->Result<(),Self::Error>{
  self.enter(s)?;let p=s.proof.get_mut(s.cursor).and_then(Option::take).ok_or("proof length")?;
  let before=s.claims.clone();s.active=Some((self.rel.output(),self.rel.inputs()));let r=self.rel.verify(s,p.as_ref());s.active=None;
  let r=r.and_then(|()|{check_transition(&before,&s.claims,self.rel.as_ref())?;self.leave(s)});
  if r.is_err(){s.bad=true;}s.cursor+=1;r
 }
}

fn check_transition(before:&HashMap<Slot,C>,after:&HashMap<Slot,C>,node:&dyn Relation)->Result<(),&'static str>{
 let mut keys:HashSet<_>=before.keys().copied().collect();if !keys.remove(&node.output()){return Err("output missing");}for child in node.inputs(){if !keys.insert(child){return Err("child already pending");}}
 if keys!=after.keys().copied().collect(){return Err("claim coverage");}for (k,v) in before {if *k!=node.output()&&after.get(k)!=Some(v){return Err("unrelated claim changed");}}Ok(())
}

/// Constructs a reviewed, explicitly ordered proof tree. Fan-out, disconnected
/// claims, and missing terminals are rejected, rather than aggregated.
pub struct Plan {nodes:Vec<Rc<dyn Relation>>,root:Slot,links:Vec<(Slot,Slot)>}
impl Plan {
 /// Execute the same configured nodes in the opposite direction. Existing
 /// hints are never replaced; all proof relations still have to verify.
 pub fn compute(&self,hints:&[(Slot,&[Scalar])],drive:impl FnOnce(&Program<ComputeState,&'static str>,&mut ComputeState,Phase)->Result<(),&'static str>)->Result<HashMap<Slot,Vec<Scalar>>,&'static str>{
  let mut graph=Graph::default();let ids:Vec<_>=self.nodes.iter().map(|n|graph.add_node(n.kind())).collect();let mut ports=vec![Vec::new();ids.len()];
  for (i,n) in self.nodes.iter().enumerate(){for child in n.inputs(){
   let j=self.nodes.iter().position(|x|x.output()==child).ok_or("child")?;
   let a=graph.add_port(Port{node:ids[j],kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"port")?;
   let b=graph.add_port(Port{node:ids[i],kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"port")?;
   graph.add_edge(Edge{from:a,to:b,kind:EdgeKind::Claim}).map_err(|_|"edge")?;ports[j].push((a,child));ports[i].push((b,child));
  }}
  let order:Vec<_>=ids.iter().rev().copied().collect();
  let entries=self.nodes.iter().enumerate().map(|(i,n)|(ids[i],Box::new(ComputeNode{index:ids.len()-1-i,rel:n.clone(),ports:ports[i].clone()}) as Box<dyn ExecutableNode<ComputeState,Error=&'static str>>)).collect();
  let p=Program::new(graph,order,entries).map_err(|_|"compute program")?;
  let mut state=ComputeState{tables:HashMap::new(),active:None,cursor:0,bad:false};
  for &(slot,table) in hints {
   if table.len()!=256||!self.nodes.iter().any(|n|n.output()==slot)||state.tables.insert(slot,table.to_vec()).is_some(){return Err("invalid hint");}
  }
  drive(&p,&mut state,Phase::Compute)?;
  if state.bad||state.cursor!=p.order().len()||self.nodes.iter().any(|n|!state.tables.contains_key(&n.output())){return Err("incomplete compute");}
  Ok(state.tables)
 }
 /// Caller supplies the exact operator transcript chain. There is no transcript
 /// aggregation or forking, and an omitted/extra/reordered edge is rejected.
 pub fn new(nodes:Vec<Box<dyn Relation>>,root:Slot,links:Vec<(Slot,Slot)>)->Result<Self,&'static str>{
  let mut available=HashSet::new();available.insert(root);
  for n in &nodes{
   if !available.remove(&n.output()){return Err("missing or repeated output");}
   if n.inputs().is_empty()&&!(&**n as &dyn Any).is::<Terminal>(){return Err("untrusted terminal");}
   for slot in n.inputs(){if !available.insert(slot){return Err("fan out");}}
  }
  if !available.is_empty()||nodes.is_empty(){return Err("unclosed claims");}
  let ops:Vec<_>=nodes.iter().filter(|n|n.kind()==NodeKind::Op).map(|n|n.output()).collect();
  let expected:Vec<_>=ops.windows(2).map(|w|(w[0],w[1])).collect();
  if ops.is_empty()||links!=expected{return Err("transcript chain");}
  Ok(Self{nodes:nodes.into_iter().map(Rc::from).collect(),root,links})
 }
 pub fn prove<'a>(self,backend:&'a Backend,roots:&'a HashMap<Slot,Commitment>,witness:Witness<'a>,output:&[Scalar],drive:impl FnOnce(&Program<State<'a>,&'static str>,&mut State<'a>,Phase)->Result<(),&'static str>)->Result<Proof,&'static str>{
  let (program,mut s)=self.start(backend,roots,output,Some(witness))?;drive(&program,&mut s,Phase::Prove)?;
  if s.bad||s.cursor!=program.order().len()||!s.claims.is_empty()||s.target.is_some()||s.handoff.is_none(){return Err("incomplete");}Ok(Proof{items:s.proof})
 }
 pub fn verify<'a>(self,backend:&'a Backend,roots:&'a HashMap<Slot,Commitment>,output:&[Scalar],proof:&Proof,drive:impl FnOnce(&Program<State<'a>,&'static str>,&mut State<'a>,Phase)->Result<(),&'static str>)->Result<(),&'static str>{
  let (program,mut s)=self.start(backend,roots,output,None)?;s.proof=proof.items.clone();if s.proof.len()!=program.order().len(){return Err("proof length");}drive(&program,&mut s,Phase::Verify)?;
  if s.bad||s.cursor!=program.order().len()||!s.claims.is_empty()||s.proof.iter().any(Option::is_some)||s.target.is_some()||s.handoff.is_none(){return Err("incomplete");}Ok(())
 }
 fn start<'a>(self,backend:&'a Backend,roots:&'a HashMap<Slot,Commitment>,output:&[Scalar],witness:Option<Witness<'a>>)->Result<(Program<State<'a>,&'static str>,State<'a>),&'static str>{
  if output.len()!=256{return Err("shape");}
  let mut ctx=backend.context();ctx.append(b"composable-tree-v1",b"");
  let mut expected_roots=HashSet::new();let mut graph=Graph::default();
  let ids:Vec<_>=self.nodes.iter().map(|n|graph.add_node(n.kind())).collect();let mut ports=vec![Vec::new();ids.len()];
  for (i,n) in self.nodes.iter().enumerate(){
   n.bind(&mut ctx);bind_slot(&mut ctx,b"node-output",n.output());ctx.append(b"node-input-count",&(n.inputs().len() as u64).to_le_bytes());
   for child in n.inputs(){
    bind_slot(&mut ctx,b"node-input",child);let j=self.nodes.iter().position(|x|x.output()==child).ok_or("child")?;if j<=i{return Err("order");}
    let a=graph.add_port(Port{node:ids[i],kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"port")?;
    let b=graph.add_port(Port{node:ids[j],kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"port")?;
    graph.add_edge(Edge{from:a,to:b,kind:EdgeKind::Claim}).map_err(|_|"edge")?;ports[i].push((a,child));ports[j].push((b,child));
   }
   if n.inputs().is_empty(){expected_roots.insert(n.output());}
  }
  for &(from,to) in &self.links{
   bind_slot(&mut ctx,b"transcript-source",from);bind_slot(&mut ctx,b"transcript-target",to);
   let i=self.nodes.iter().position(|n|n.output()==from).ok_or("source")?;
   let j=self.nodes.iter().position(|n|n.output()==to).ok_or("target")?;
   let a=graph.add_port(Port{node:ids[i],kind:EdgeKind::Transcript,direction:Direction::Output}).map_err(|_|"transcript port")?;
   let b=graph.add_port(Port{node:ids[j],kind:EdgeKind::Transcript,direction:Direction::Input}).map_err(|_|"transcript port")?;
   graph.add_edge(Edge{from:a,to:b,kind:EdgeKind::Transcript}).map_err(|_|"transcript edge")?;
  }
  if expected_roots.len()!=roots.len()||!expected_roots.iter().all(|s|roots.contains_key(s)){return Err("roots");}
  for n in &self.nodes {if n.inputs().is_empty(){let slot=n.output();bind_slot(&mut ctx,b"root-slot",slot);backend.bind_commitment(&roots[&slot],&mut ctx).map_err(|_|"bind root")?;}}
  ctx.append(b"output-length",&(output.len() as u64).to_le_bytes());for v in output{ctx.append(b"output-value",&F::encode(v));}
  let point:Vec<_>=(0..8).map(|_|ctx.challenge(b"output-point")).collect();let claim=C{value:eval(output,&point)?,point};let mut claims=HashMap::new();claims.insert(self.root,claim);
  // All operator relations first, then a fixed sequential PCS-opening tail.
  // Virtual nodes do not touch the transcript.
  let mut schedule:Vec<usize>=(0..self.nodes.len()).filter(|&i|!self.nodes[i].inputs().is_empty()).collect();
  schedule.extend((0..self.nodes.len()).filter(|&i|self.nodes[i].inputs().is_empty()));
  let mut positions=vec![0;ids.len()];for (i,&n) in schedule.iter().enumerate(){positions[n]=i;}
  let order:Vec<_>=schedule.iter().map(|&i|ids[i]).collect();
  let op_nodes:Vec<usize>=schedule.iter().copied().filter(|&i|self.nodes[i].kind()==NodeKind::Op).collect();
  let tail:Vec<usize>=schedule.iter().copied().filter(|&i|self.nodes[i].inputs().is_empty()).collect();
  let first=positions[*op_nodes.first().ok_or("no transcript owner")?];
  let mut next_by_slot=HashMap::new();for &(from,to) in &self.links{if next_by_slot.insert(from,to).is_some(){return Err("duplicate transcript edge");}}
  let mut next_by_index=vec![None;self.nodes.len()];
  for &i in &op_nodes{
   next_by_index[i]=if let Some(target)=next_by_slot.get(&self.nodes[i].output()){
    let j=self.nodes.iter().position(|n|n.output()==*target).ok_or("transcript target")?;Some(positions[j])
   }else{tail.first().map(|&j|positions[j])};
  }
  for (i,&node) in tail.iter().enumerate(){next_by_index[node]=tail.get(i+1).map(|&j|positions[j]);}
  let entries=self.nodes.into_iter().enumerate().map(|(i,rel)|{
   let transcript=rel.kind()==NodeKind::Op||rel.inputs().is_empty();
   (ids[i],Box::new(Adapter{index:positions[i],rel,ports:ports[i].clone(),transcript,next:next_by_index[i]}) as Box<dyn ExecutableNode<State<'a>,Error=&'static str>>)
  }).collect();
  let p=Program::new(graph,order,entries).map_err(|_|"program")?;
  Ok((p,State{backend,ctx:None,handoff:Some(ctx),target:Some(first),claims,roots,witness,proof:Vec::new(),cursor:0,bad:false,active:None}))
 }
}

pub struct Proof {items:Vec<Option<Item>>}

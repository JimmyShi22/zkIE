//! Restricted serial proof plans for Mul and Add→Mul. Fixed topology only;
//! verifier supplies all roots and public output. Not general DAG compilation.
use zkie_core::{mul_reduction, sumcheck::Field, Transcript};
use zkie_core::pcs::whir::{Backend,Commitment,Context,GoldilocksSumcheckField as F,Opening,ProverData,Scalar};
use zkie_graph::{Claim,DataKind,EdgeKind,Graph,NodeId,NodeKind};
use zkie_graph::data_node::{DataNode,DataProof,Precision};
use zkie_graph::mul_node::ConfiguredMul;
use zkie_graph::op_node::OpNode;
#[derive(Clone,Copy,Debug,Eq,PartialEq)] pub enum Mode{Mul,AddMul}
pub struct Proof { reduction:mul_reduction::Proof<Scalar>, intermediate:Scalar, values:Vec<Scalar>, openings:Vec<Opening> }
/// Model supplies this fixed topology; verifier creates its own reviewed plan.
pub struct Plan { mode:Mode, graph:Graph, order:Vec<NodeId>, op:NodeId, nodes:Vec<NodeId> }
impl Plan {
 pub fn new(mode:Mode,graph:Graph,order:Vec<NodeId>,op:NodeId,nodes:Vec<NodeId>)->Result<Self,&'static str>{
  if nodes.len()!=1+count(mode)||order.first()!=Some(&op)||order.get(1..)!=Some(nodes.as_slice()){return Err("order");}
  graph.validate_verifier_order(&order).map_err(|_|"graph")?;
  if graph.node_kind(op)!=Some(NodeKind::Op)||nodes.iter().any(|n|graph.node_kind(*n)!=Some(NodeKind::Data)){return Err("kinds");}
  let edges:Vec<_>=graph.edges().collect();if edges.len()!=nodes.len(){return Err("edges");}
  for node in &nodes {
   let matching=edges.iter().filter(|edge|edge.kind==EdgeKind::Claim
      && graph.port(edge.from).map(|p|p.node)==Some(op)
      && graph.port(edge.to).map(|p|p.node)==Some(*node)).count();
   if matching!=1{return Err("edges");}
  }
  Ok(Self{mode,graph,order,op,nodes})
 }
}
fn point(t:&mut Context,output:&[Scalar],mode:Mode)->Vec<Scalar>{
 if mode==Mode::AddMul {t.append(b"zkie-add-mul-model-v1",b"");}
 t.append(b"fixed-mul-public-output-v1",&(output.len() as u64).to_le_bytes());
 for v in output {t.append(b"output-element",&F::encode(v));}
 (0..8).map(|_|t.challenge(b"output-point")).collect()
}
fn eval(table:&[Scalar],point:&[Scalar])->Scalar{
 table.iter().enumerate().fold(Scalar::new(0),|sum,(i,v)|{
 let w=point.iter().enumerate().fold(Scalar::new(1),|w,(bit,r)|w*if (i>>bit)&1==1 {*r}else{Scalar::new(1)-*r});sum+*v*w})
}
fn count(mode:Mode)->usize{if mode==Mode::Mul {1}else{2}}
/// The reviewed plan consumes existing native hints. It never recomputes the
/// original model inference; each committed data node opens once.
pub fn prove(backend:&Backend,plan:&Plan,weights:&[Scalar],weight_root:&Commitment,weight_data:&ProverData,
             inputs:&[&[Scalar]],intermediate:&[Scalar],output:&[Scalar])->Result<Proof,&'static str>{
 let mode=plan.mode;
 if inputs.len()!=count(mode)||weights.len()!=256||intermediate.len()!=256||output.len()!=256||inputs.iter().any(|x|x.len()!=256){return Err("shape");}
 let mut ctx=backend.context();backend.bind_commitment(weight_root,&mut ctx).map_err(|_|"bind")?;
 let mut roots=vec![weight_root.clone()];let mut data=vec![Some(weight_data.clone())];
 for input in inputs {let (r,d)=backend.commit(input,&mut ctx).map_err(|_|"commit")?;roots.push(r);data.push(Some(d));}
 let output_point=point(&mut ctx,output,mode);let (g,order,op,nodes)=(&plan.graph,&plan.order,plan.op,&plan.nodes);
 let mul=ConfiguredMul::new(Precision::new(1).ok_or("precision")?);
 let mut reduced=None;let mut end=None;let mut vals=Vec::new();let mut openings=Vec::new();
 crate::serial::execute(g,order,|id,_|->Result<(),&'static str>{
  if id==op {
   let (left,right)=if mode==Mode::Mul {(weights,intermediate)} else {(intermediate,weights)};
   let (value,proof,terminal)=<ConfiguredMul as OpNode<F,Context>>::prove(&mul,left,right,&output_point,&mut ctx).map_err(|_|"reduce")?;
   if value!=eval(output,&output_point){return Err("output");}reduced=Some(proof);end=Some(terminal);return Ok(());
  }
  let i=nodes.iter().position(|n|*n==id).ok_or("node")?;let terminal=end.as_ref().ok_or("terminal")?;
  let value=if i==0 {eval(weights,&terminal.claim.point)}else{eval(inputs[i-1],&terminal.claim.point)};
  let kind=if i==0 {DataKind::Static}else{DataKind::Dynamic};
  let node=DataNode::new(kind,Precision::new(1).ok_or("precision")?,Some(roots[i].clone())).map_err(|_|"node")?;
  let claim=Claim{point:terminal.claim.point.clone(),value};
  let DataProof::Opening(opening)=node.prove(backend,data[i].take(),&claim,&mut ctx).map_err(|_|"open")? else{return Err("virtual")};
  vals.push(value);openings.push(opening);Ok(())
 }).map_err(|_|"serial proof")?;
 let terminal=end.ok_or("terminal")?;
 let mid=if mode==Mode::Mul {terminal.right}else{terminal.left};
 Ok(Proof{reduction:reduced.ok_or("proof")?,intermediate:mid,values:vals,openings})
}
/// Every terminal and relation is required; node proofs cannot select roots.
pub fn verify(backend:&Backend,plan:&Plan,weight_root:&Commitment,input_roots:&[&Commitment],output:&[Scalar],proof:&Proof)->Result<(),&'static str>{
 let mode=plan.mode;
 if input_roots.len()!=count(mode)||output.len()!=256||proof.values.len()!=1+input_roots.len()||proof.openings.len()!=proof.values.len(){return Err("shape");}
 let mut roots=vec![weight_root];roots.extend_from_slice(input_roots);
 let mut ctx=backend.context();for r in &roots {backend.bind_commitment(r,&mut ctx).map_err(|_|"bind")?;}
 let output_point=point(&mut ctx,output,mode);let (g,order,op,nodes)=(&plan.graph,&plan.order,plan.op,&plan.nodes);
 let mul=ConfiguredMul::new(Precision::new(1).ok_or("precision")?);let mut terminal=None;
 crate::serial::execute(g,order,|id,_|->Result<(),&'static str>{
  if id==op {
   let end=<ConfiguredMul as OpNode<F,Context>>::verify(&mul,&output_point,&eval(output,&output_point),&proof.reduction,&mut ctx).map_err(|_|"reduce")?;
   let expected=if mode==Mode::Mul {proof.values[1]}else{proof.values[1]+proof.values[2]};
   if proof.intermediate!=expected||end.claim!=end.weight*proof.intermediate*proof.values[0]{return Err("relation");}
   terminal=Some(end);return Ok(());
  }
  let i=nodes.iter().position(|n|*n==id).ok_or("node")?;let end=terminal.as_ref().ok_or("terminal")?;
  let node=DataNode::new(if i==0 {DataKind::Static}else{DataKind::Dynamic},Precision::new(1).ok_or("precision")?,Some(roots[i].clone())).map_err(|_|"node")?;
  node.verify_committed(backend,&Claim{point:end.point.clone(),value:proof.values[i]},&proof.openings[i],&mut ctx).map_err(|_|"opening")
 }).map_err(|_|"serial verification")
}

#[cfg(test)] mod tests {
 use super::*;
 use zkie_graph::{Direction,Edge,Port};
 fn make(extra:bool)->(Graph,Vec<NodeId>,NodeId,Vec<NodeId>){
  let mut g=Graph::default();let op=g.add_node(NodeKind::Op);let mut nodes=Vec::new();
  for i in 0..2 {let d=g.add_node(NodeKind::Data);if i==0||!extra {
   let a=g.add_port(Port{node:op,kind:EdgeKind::Claim,direction:Direction::Output}).unwrap();
   let b=g.add_port(Port{node:d,kind:EdgeKind::Claim,direction:Direction::Input}).unwrap();g.add_edge(Edge{from:a,to:b,kind:EdgeKind::Claim}).unwrap();}nodes.push(d);}
  let mut order=vec![op];order.extend(nodes.iter().copied());(g,order,op,nodes)
 }
 #[test] fn fixed_plan_rejects_missing_edge_and_bad_order(){
  let (g,order,op,nodes)=make(false);assert!(Plan::new(Mode::Mul,g,order,op,nodes).is_ok());
  let (g,order,op,nodes)=make(true);assert!(Plan::new(Mode::Mul,g,order,op,nodes).is_err());
  let (g,mut order,op,nodes)=make(false);order.swap(1,2);assert!(Plan::new(Mode::Mul,g,order,op,nodes).is_err());
 }
}

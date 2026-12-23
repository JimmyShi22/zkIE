//! Fixed indexed linear lookup Model research experiment.
//! Public bounded inputs and outputs; the fixed table root is verifier-owned.
use sha2::{Digest,Sha256};
use zkie_core::pcs::whir::{Backend,Commitment,Parameters,ProverData,Scalar};
use zkie_engine::{Model,ProvingInput,integer_context::RequestKey};
use zkie_graph::{Graph,NodeId,NodeKind,Port,Edge,EdgeKind,Direction,
 executable::{ExecutableNode,Program,Phase,Slot},linear_research as linear,logup_research as lookup,
 numeric_contract::{CompiledSpec,NumericPort,ProofDagId,ErrorBudget,Conversion,Rounding}};
const N:usize=256;
#[derive(Clone)] pub struct Input {pub a:Vec<u8>,pub b:Vec<u8>}
#[derive(Clone,Debug,PartialEq,Eq)] pub struct Output(pub Vec<u64>);
pub struct Statement {pub input:Input,pub output:Output}
pub struct Witness {index:Vec<u8>,output:Output}
pub struct Commitments {table:Commitment,data:Option<ProverData>,identity:Vec<u8>,dag:ProofDagId}
impl Commitments {pub fn dag_id(&self)->ProofDagId{self.dag} pub fn public(&self)->Self{Self{table:self.table.clone(),data:None,identity:self.identity.clone(),dag:self.dag}}}
pub struct LinearLookup {p:Parameters,backend:Backend,table:Vec<u64>,identity:Vec<u8>,approved:Option<ProofDagId>,calls:std::cell::Cell<usize>}
#[derive(serde::Serialize,serde::Deserialize)] pub struct Proof {index:Commitment,linear:linear::Proof,lookup:lookup::Proof}
fn scalars<T:Copy+Into<u64>>(v:&[T])->Vec<Scalar>{v.iter().map(|x|Scalar::new((*x).into())).collect()}
fn build_graph(identity:&[u8],root:Option<&Commitment>,proof:bool)->Result<(Graph,Vec<NodeId>,ProofDagId),&'static str>{
 let mut g=Graph::default();let a=g.add_node(NodeKind::Data);let b=g.add_node(NodeKind::Data);
 let table=g.add_node(NodeKind::Data);let add=g.add_node(NodeKind::Op);let index=g.add_node(NodeKind::Data);
 let find=g.add_node(NodeKind::Op);let out=g.add_node(NodeKind::Data);let mut ports=Vec::new();
 for (from,to) in [(a,add),(b,add),(add,index),(index,find),(table,find),(find,out)] {
  let x=g.add_port(Port{node:from,kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"port")?;
  let y=g.add_port(Port{node:to,kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"port")?;
  g.add_edge(Edge{from:x,to:y,kind:EdgeKind::Claim}).map_err(|_|"edge")?;
  for (node,id) in [(from,x),(to,y)] {ports.push(NumericPort{node:node.0 as u64,port:id.0 as u64,
   min:0,max:65535,total_bits:18,fraction_bits:0,zero_point:0,rounding:Rounding::Exact,conversion:Conversion::Identity,
   budget:ErrorBudget{reference:"exact integer execution".into(),metric:"exact".into(),aggregation:"item".into(),
    domain:"public 7-bit inputs and registered 16-bit table".into(),numerator:0,denominator:1,worst_case:true},
   evidence:"public input validation and verifier registered static table".into()});}
 }
 let transcript=g.add_node(NodeKind::Data);
 let source=g.add_port(Port{node:transcript,kind:EdgeKind::Transcript,direction:Direction::Output}).map_err(|_|"transcript source")?;
 for node in [add,find] {
  let target=g.add_port(Port{node,kind:EdgeKind::Transcript,direction:Direction::Input}).map_err(|_|"transcript input")?;
  g.add_port(Port{node,kind:EdgeKind::Transcript,direction:Direction::Output}).map_err(|_|"transcript output")?;
  g.add_edge(Edge{from:source,to:target,kind:EdgeKind::Transcript}).map_err(|_|"transcript edge")?;
 }
 let order=vec![transcript,a,b,table,add,index,find,out];
 let compute_topology=g.canonical_topology();
 let order=if proof {
  let (oriented,map,order)=g.committed_claim_orientation().map_err(|_|"claim orientation")?;
  for port in &mut ports {port.port=map.get(&zkie_graph::PortId(port.port as usize)).ok_or("port mapping")?.0 as u64;}
  g=oriented;order
 } else {order};
 let mut commitments=identity.to_vec();if let Some(root)=root {commitments.extend(bincode::serialize(root).map_err(|_|"root encoding")?);}
 let spec=CompiledSpec{approved_graph:g.canonical_topology(),model:b"linear-indexed-lookup-u7-v1".to_vec(),
  relation_versions:b"affine256;indexed-logup256-v1;claim-audit-v1;router-v1".to_vec(),static_commitments:commitments,rules:{let mut rules=b"u7+u7;u16table;no-wrap".to_vec();rules.extend((compute_topology.len() as u64).to_le_bytes());rules.extend(&compute_topology);rules},ports};
 g.validate_numeric_ports(&spec).map_err(|_|"numeric")?;let id=spec.id().map_err(|_|"dag")?;
 g.validate_verifier_order(&order).map_err(|_|"order")?;Ok((g,order,id))
}
fn frame(h:&mut Sha256,v:&[u8]){h.update((v.len() as u64).to_le_bytes());h.update(v);}
fn binding(c:&Commitments,roots:&[&Commitment])->Result<Vec<u8>,&'static str>{
 let mut h=Sha256::new();h.update(b"v13-linear-indexed-lookup-v1");h.update(c.dag.0);frame(&mut h,&c.identity);
 for r in roots{frame(&mut h,&bincode::serialize(r).map_err(|_|"root encoding")?);}Ok(h.finalize().to_vec())
}
fn commit(b:&Backend,v:&[Scalar])->Result<(Commitment,ProverData),&'static str>{b.commit(v,&mut b.context()).map_err(|_|"commit")}
impl LinearLookup {
 pub fn new(p:Parameters,table:Vec<u64>)->Result<Self,&'static str>{
  if p.num_variables!=8||table.len()!=N||table.iter().any(|&v|v>65535){return Err("table");}
  let mut h=Sha256::new();h.update(b"v13-linear-lookup-static-v1");h.update(p.version.to_le_bytes());
  h.update((p.security_bits as u64).to_le_bytes());h.update((p.pow_bits as u64).to_le_bytes());for v in &table{h.update(v.to_le_bytes());}
  Ok(Self{p,backend:Backend::new(p).map_err(|_|"backend")?,table,identity:h.finalize().to_vec(),approved:None,calls:std::cell::Cell::new(0)})
 }
 pub fn new_verifier(p:Parameters,table:Vec<u64>,approved:ProofDagId)->Result<Self,&'static str>{
  let mut model=Self::new(p,table)?;model.approved=Some(approved);Ok(model)
 }
 pub fn calls(&self)->usize{self.calls.get()}
 fn check(&self,i:&Input,c:&Commitments)->Result<(),&'static str>{
  if i.a.len()!=N||i.b.len()!=N||i.a.iter().chain(&i.b).any(|&v|v>127){return Err("input");}
  if c.identity!=self.identity||graph(&c.identity,&c.table)?.2!=c.dag{return Err("configuration");}Ok(())
 }
}
type Action<S>=fn(&mut S)->Result<(),&'static str>;
type Audit<S>=fn(&S,usize,&[usize])->Result<(),&'static str>;
struct Node<S>{id:usize,incoming:Vec<usize>,audit:Option<Audit<S>>,kind:NodeKind,ports:Vec<(zkie_graph::PortId,Slot)>,action:Action<S>}
impl<S> ExecutableNode<S> for Node<S>{
 type Error=&'static str;
 fn kind(&self)->NodeKind{self.kind}fn claim_ports(&self)->Vec<(zkie_graph::PortId,Slot)>{self.ports.clone()}
 fn compute(&self,s:&mut S)->Result<(),Self::Error>{(self.action)(s)}
 fn prove(&self,s:&mut S)->Result<(),Self::Error>{(self.action)(s)}
 fn verify(&self,s:&mut S)->Result<(),Self::Error>{
  if self.audit.is_some() && self.kind==NodeKind::Op {zkie_graph::claim_audit::enter_operator(self.id)?;}
  (self.action)(s)?;if let Some(audit)=self.audit {if self.kind==NodeKind::Data{audit(s,self.id,&self.incoming)?;}}Ok(())
 }
}
fn run<S:'static>(g:Graph,order:Vec<NodeId>,phase:Phase,s:&mut S,linear:Action<S>,lookup:Action<S>,audit:Option<Audit<S>>)->Result<(),&'static str>{
 fn data<S>(_:&mut S)->Result<(),&'static str>{Ok(())}
 let mut ports=vec![Vec::new();order.len()];
 for (i,e) in g.edges().filter(|e|e.kind==EdgeKind::Claim).enumerate(){for p in [e.from,e.to]{
  let n=g.port(p).ok_or("port")?.node;ports[n.0].push((p,Slot(i)));}}
 let mut nodes:Vec<(NodeId,Box<dyn ExecutableNode<S,Error=&'static str>>)>=Vec::new();
 for &id in &order {let kind=g.node_kind(id).ok_or("node")?;let action=match (id.0,kind){
  (3,NodeKind::Op)=>linear,(5,NodeKind::Op)=>lookup,(_,NodeKind::Data)=>data::<S>,_=>return Err("operator")};
  let incoming=g.edges().filter(|e|e.kind==EdgeKind::Claim&&g.port(e.to).is_some_and(|p|p.node==id))
   .filter_map(|e|g.port(e.from).map(|p|p.node.0)).collect();
  nodes.push((id,Box::new(Node{id:id.0,incoming,audit,kind,ports:ports[id.0].clone(),action})));
 }
 let program=Program::new(g,order,nodes).map_err(|_|"graph")?;
 zkie_engine::serial::execute_program(&program,phase,s).map_err(|_|"traversal")
}
struct Compute {input:Input,table:Vec<u64>,index:Option<Vec<u8>>,output:Option<Output>}
fn compute_linear(s:&mut Compute)->Result<(),&'static str>{
 s.index=Some(s.input.a.iter().zip(&s.input.b).map(|(&a,&b)|a+b).collect());Ok(())
}
fn compute_lookup(s:&mut Compute)->Result<(),&'static str>{
 s.output=Some(Output(s.index.as_ref().ok_or("index")?.iter().map(|i|s.table[*i as usize]).collect()));Ok(())
}
struct ProveState {backends:std::collections::HashMap<usize,Backend>,a:Commitment,b:Commitment,index:Commitment,output:Commitment,table:Commitment,
 ad:ProverData,bd:ProverData,id:ProverData,od:ProverData,td:ProverData,indices:Vec<u8>,values:Vec<Scalar>,table_values:Vec<Scalar>,
 linear:Option<linear::Proof>,lookup:Option<lookup::Proof>}
fn affine(a:&Commitment,b:&Commitment,index:&Commitment)->linear::Statement{
 linear::Statement{roots:vec![a.clone(),b.clone(),index.clone()],coefficients:vec![Scalar::new(1),Scalar::new(1),Scalar::new(0)-Scalar::new(1)],constant:Scalar::new(0)}
}
fn prove_linear(s:&mut ProveState)->Result<(),&'static str>{let backend=s.backends.get(&3).ok_or("transcript route")?;
 s.linear=Some(linear::prove(backend,&affine(&s.a,&s.b,&s.index),&[s.ad.clone(),s.bd.clone(),s.id.clone()])?);Ok(())
}
fn prove_lookup(s:&mut ProveState)->Result<(),&'static str>{let backend=s.backends.get(&5).ok_or("transcript route")?;
 let roots=lookup::Roots{index:s.index.clone(),value:s.output.clone(),table:s.table.clone()};
 let data=lookup::Data{index:s.id.clone(),value:s.od.clone(),table:s.td.clone()};
 s.lookup=Some(lookup::prove(backend,&roots,&data,&s.indices,&s.values,&s.table_values)?);Ok(())
}
struct VerifyState {backends:std::collections::HashMap<usize,Backend>,a:Commitment,b:Commitment,index:Commitment,output:Commitment,table:Commitment,
 linear:linear::Proof,lookup:lookup::Proof}
fn audit_data(s:&VerifyState,id:usize,incoming:&[usize])->Result<(),&'static str>{
 if incoming.is_empty(){return Ok(());}
 let root=match id {0=>&s.a,1=>&s.b,2=>&s.table,4=>&s.index,6=>&s.output,_=>return Err("unknown claim boundary")};
 for op in incoming {if !zkie_graph::claim_audit::observed(*op,root)?{return Err("missing authenticated claim");}}Ok(())
}
fn verify_linear(s:&mut VerifyState)->Result<(),&'static str>{let backend=s.backends.get(&3).ok_or("transcript route")?;linear::verify(backend,&affine(&s.a,&s.b,&s.index),&s.linear)}
fn verify_lookup(s:&mut VerifyState)->Result<(),&'static str>{let backend=s.backends.get(&5).ok_or("transcript route")?;
 lookup::verify(backend,&lookup::Roots{index:s.index.clone(),value:s.output.clone(),table:s.table.clone()},&s.lookup)
}
mod commit;
mod inference;
mod prover;
mod verifier;

impl Model for LinearLookup {
 type Input=Input;type Output=Output;type Statement=Statement;type Witness=Witness;
 type Commitments=Commitments;type Proof=Proof;type Error=&'static str;

 fn commit(&self)->Result<Self::Commitments,Self::Error>{self.commit_model()}
 fn request_key(&self,input:&Self::Input,c:&Self::Commitments)->Result<RequestKey,Self::Error>{self.request_key_model(input,c)}
 fn compute(&self,input:&Self::Input,c:&Self::Commitments)->Result<(Self::Output,Self::Witness),Self::Error>{self.compute_model(input,c)}
 fn prove_witness(&self,input:&Self::Input,c:&Self::Commitments,execution:ProvingInput<'_,Self::Output,Self::Witness>)->Result<Self::Proof,Self::Error>{self.prove_witness_model(input,c,execution)}
 fn verify(&self,statement:&Self::Statement,c:&Self::Commitments,proof:&Self::Proof)->Result<(),Self::Error>{self.verify_model(statement,c,proof)}
}


fn routed_backends(p:Parameters,identity:&[u8],root:&Commitment,dag:ProofDagId,material:&[u8])->Result<std::collections::HashMap<usize,Backend>,&'static str>{
 let (graph,_,_)=graph(identity,root)?;let seeds=zkie_graph::transcript_router::fanout(&graph,dag,NodeId(7),material)?;
 let mut out=std::collections::HashMap::new();for (node,seed) in seeds {out.insert(node.0,Backend::new_bound(p,seed).map_err(|_|"backend")?);}Ok(out)
}

fn graph(identity:&[u8],root:&Commitment)->Result<(Graph,Vec<NodeId>,ProofDagId),&'static str>{build_graph(identity,Some(root),true)}
fn graph_compute(identity:&[u8],root:&Commitment)->Result<(Graph,Vec<NodeId>,ProofDagId),&'static str>{build_graph(identity,Some(root),false)}

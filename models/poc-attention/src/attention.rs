//! One 256-key, one-dimensional attention Model, fixed table-covered domain.
//! Research parameters; one causal row, no production claim.
use sha2::{Digest,Sha256};
use zkie_core::pcs::whir::{Backend,Commitment,Parameters,ProverData,Scalar};
use zkie_engine::{Model,ProvingInput,integer_context::RequestKey};
use zkie_graph::{numeric_contract::ProofDagId,linear_research as linear,product_research as product,
    softmax_proof_research as softmax,max_research as max,exp_tail_research as tail,normalize_research as norm,dot_research as dot};

fn signed(x:i64)->Scalar{if x>=0 {Scalar::new(x as u64)}else{Scalar::new(0)-Scalar::new(x.unsigned_abs())}}
fn scalar_vec(v:&[i64])->Vec<Scalar>{v.iter().map(|x|signed(*x)).collect()}
const MASKED_SCORE:i64=-(1i64<<40);
const EXPECTED_TABLE_HASH:[u8;32]=[
 0x15,0x70,0x04,0x48,0x62,0xc5,0x7e,0xb2,0x61,0x27,0xb3,0x0e,0xc7,0x09,0x7c,0x2f,
 0xe0,0xd3,0xc1,0x54,0x69,0xf3,0x28,0x3c,0x86,0x8a,0xcb,0x82,0x3c,0x05,0xb0,0x7e];

pub struct Attention { backend:Backend, params:Parameters, static_data:Option<StaticData>, approved:Option<ProofDagId>, calls:std::cell::Cell<usize> }
struct StaticData { keys:Vec<i64>,values:Vec<i64>,table:Vec<u64>,identity:Vec<u8> }
pub struct Commitments {
 key:Commitment,value:Commitment,table:Commitment,identity:Vec<u8>,dag:ProofDagId,
 key_data:Option<ProverData>,value_data:Option<ProverData>,table_data:Option<ProverData>,
}
impl Commitments {
 pub fn dag_id(&self)->ProofDagId{self.dag}
 /// The returned commitments must be registered as verifier-owned trusted data.
 pub fn public(&self)->Self {Self{key:self.key.clone(),value:self.value.clone(),table:self.table.clone(),
  identity:self.identity.clone(),dag:self.dag,key_data:None,value_data:None,table_data:None}}
}
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct Output {pub y:Vec<i64>,pub attention:i64}
pub struct Witness {query:Vec<i64>,scores:Vec<i64>,mask:Vec<i64>,masked_product:Vec<i64>,masked_scores:Vec<i64>,
 max:max::Witness,exp:tail::Witness,norm:norm::Witness,output:Output}
pub struct Input {pub query:i64,pub valid:usize}
pub struct Statement {pub query:i64,pub valid:usize,pub y:Commitment,pub attention:i64}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {query:Commitment,scores:Commitment,mask:Commitment,masked_product:Commitment,masked_scores:Commitment,
 y:Commitment,z:Commitment,t:Commitment,c:Commitment,attention_root:Commitment,attention_proof:linear::Proof,query_broadcast:linear::Proof,score:product::Proof,
 mask_product:product::Proof,mask_relation:linear::Proof,softmax:softmax::Proof,dot:dot::Proof}
impl Proof {pub fn output_root(&self)->Commitment{self.y.clone()}}
impl Attention {
 pub fn new_prover(params:Parameters,keys:Vec<i64>,values:Vec<i64>,table:Vec<u64>)->Result<Self,&'static str>{
  if params.num_variables!=8||keys.len()!=256||values.len()!=256||table.len()!=256{return Err("shape");}
  if keys.iter().any(|&v|i128::from(v).abs()>=(1i128<<35)) ||
     values.iter().any(|&v|i128::from(v).abs()>=(1i128<<15)){return Err("static range");}
  let raw:Vec<u8>=table.iter().flat_map(|v|v.to_le_bytes()).collect();
  if <[u8;32]>::from(Sha256::digest(&raw))!=EXPECTED_TABLE_HASH{return Err("table version");}
  let mut identity=b"attention-256-d1-causalrow-a4-b22-y22-tail-v3".to_vec();
  identity.extend(params.version.to_le_bytes());
  identity.extend((params.num_variables as u64).to_le_bytes());
  identity.extend((params.security_bits as u64).to_le_bytes());
  identity.extend((params.pow_bits as u64).to_le_bytes());
  for v in &keys {identity.extend(v.to_le_bytes());}
  for v in &values {identity.extend(v.to_le_bytes());}
  identity.extend(raw);
  let identity=Sha256::digest(identity).to_vec();
  Ok(Self{backend:Backend::new(params).map_err(|_|"backend")?,params,
   static_data:Some(StaticData{keys,values,table,identity}),approved:None,calls:std::cell::Cell::new(0)})
 }
 pub fn new_verifier(params:Parameters,approved:ProofDagId)->Result<Self,&'static str>{
  if params.num_variables!=8{return Err("shape");}
  Ok(Self{backend:Backend::new(params).map_err(|_|"backend")?,params,static_data:None,approved:Some(approved),calls:std::cell::Cell::new(0)})
 }
 pub fn compute_calls(&self)->usize{self.calls.get()}
}
fn registered_dag(identity:&[u8],roots:&[&Commitment])->Result<ProofDagId,&'static str>{
 let (_,_,template)=crate::attention_graph::compile(identity)?;
 let mut hash=Sha256::new();hash.update(b"zkie-attention-registered-dag-v1");hash.update(template.0);
 hash.update((roots.len() as u64).to_le_bytes());
 for root in roots {
  let bytes=bincode::serialize(root).map_err(|_|"encode static root")?;
  hash.update((bytes.len() as u64).to_le_bytes());hash.update(bytes);
 }
 Ok(ProofDagId(hash.finalize().into()))
}
fn global_binding(identity:&[u8],dag:ProofDagId,query:i64,valid:usize,attention:i64,roots:&[&Commitment])->Result<Vec<u8>,&'static str>{
 let mut hash=Sha256::new();hash.update(b"zkie-attention-global-statement-v1");
 hash.update((identity.len() as u64).to_le_bytes());hash.update(identity);hash.update(dag.0);
 hash.update(query.to_le_bytes());hash.update((valid as u64).to_le_bytes());hash.update(attention.to_le_bytes());
 hash.update((roots.len() as u64).to_le_bytes());
 for root in roots {
  let bytes=bincode::serialize(root).map_err(|_|"encode root")?;
  hash.update((bytes.len() as u64).to_le_bytes());hash.update(bytes);
 }
 Ok(hash.finalize().to_vec())
}
mod commit;
mod inference;
mod prover;
mod verifier;

impl Model for Attention {
 type Input=Input;type Statement=Statement;type Output=Output;type Witness=Witness;
 type Commitments=Commitments;type Proof=Proof;type Error=&'static str;

 fn commit(&self)->Result<Self::Commitments,Self::Error>{self.commit_model()}
 fn request_key(&self,input:&Self::Input,c:&Self::Commitments)->Result<RequestKey,Self::Error>{self.request_key_model(input,c)}
 fn compute(&self,input:&Self::Input,c:&Self::Commitments)->Result<(Self::Output,Self::Witness),Self::Error>{self.compute_model(input,c)}
 fn prove_witness(&self,input:&Self::Input,c:&Self::Commitments,execution:ProvingInput<'_,Self::Output,Self::Witness>)->Result<Self::Proof,Self::Error>{self.prove_witness_model(input,c,execution)}
 fn verify(&self,statement:&Self::Statement,c:&Self::Commitments,proof:&Self::Proof)->Result<(),Self::Error>{self.verify_model(statement,c,proof)}
}


/// Computation adapters for the fixed graph; Engine dispatch remains generic.
struct ComputeState<'a> {
 input:&'a Input,static_data:&'a StaticData,
 query:Option<Vec<i64>>,scores:Option<Vec<i64>>,mask:Option<Vec<i64>>,
 masked_product:Option<Vec<i64>>,masked_scores:Option<Vec<i64>>,
 max:Option<max::Witness>,exp:Option<tail::Witness>,norm:Option<norm::Witness>,output:Option<Output>,
}
type ComputeAction=for<'a> fn(&mut ComputeState<'a>)->Result<(),&'static str>;
struct ComputeNode {kind:zkie_graph::NodeKind,ports:Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>,action:ComputeAction}
impl<'a> zkie_graph::executable::ExecutableNode<ComputeState<'a>> for ComputeNode {
 type Error=&'static str;
 fn kind(&self)->zkie_graph::NodeKind {self.kind}
 fn claim_ports(&self)->Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>{self.ports.clone()}
 fn compute(&self,s:&mut ComputeState<'a>)->Result<(),Self::Error>{(self.action)(s)}
 fn prove(&self,_:&mut ComputeState<'a>)->Result<(),Self::Error>{Err("compute program")}
 fn verify(&self,_:&mut ComputeState<'a>)->Result<(),Self::Error>{Err("compute program")}
}
fn compute_data(_: &mut ComputeState<'_>)->Result<(),&'static str>{Ok(())}
fn computed_score(s:&mut ComputeState<'_>)->Result<(),&'static str>{s.scores.as_ref().map(|_|()).ok_or("score data")}
fn computed_mask(s:&mut ComputeState<'_>)->Result<(),&'static str>{s.masked_scores.as_ref().map(|_|()).ok_or("masked data")}
fn computed_y(s:&mut ComputeState<'_>)->Result<(),&'static str>{s.norm.as_ref().map(|_|()).ok_or("output data")}
fn computed_output(s:&mut ComputeState<'_>)->Result<(),&'static str>{s.output.as_ref().map(|_|()).ok_or("result data")}
fn compute_score(s:&mut ComputeState<'_>)->Result<(),&'static str>{
 let query=vec![s.input.query;256];
 let scores=s.static_data.keys.iter().map(|k|s.input.query*k).collect();
 s.query=Some(query);s.scores=Some(scores);Ok(())
}
fn compute_mask(s:&mut ComputeState<'_>)->Result<(),&'static str>{
 let scores=s.scores.as_ref().ok_or("score dependency")?;
 let mask:Vec<_>=(0..256).map(|i|i64::from(i<s.input.valid)).collect();
 let product:Vec<_>=scores.iter().zip(&mask).map(|(x,m)|x*m).collect();
 let masked:Vec<_>=product.iter().zip(&mask).map(|(x,m)|x+MASKED_SCORE*(1-m)).collect();
 s.mask=Some(mask);s.masked_product=Some(product);s.masked_scores=Some(masked);Ok(())
}
fn compute_softmax(s:&mut ComputeState<'_>)->Result<(),&'static str>{
 let scores=s.masked_scores.as_ref().ok_or("mask dependency")?;
 let max=max::prepare(scores)?;let exp=tail::prepare(&max.z,&s.static_data.table)?;
 let norm=norm::prepare(&exp.output)?;
 s.max=Some(max);s.exp=Some(exp);s.norm=Some(norm);Ok(())
}
fn compute_dot(s:&mut ComputeState<'_>)->Result<(),&'static str>{
 let norm=s.norm.as_ref().ok_or("softmax dependency")?;
 let y=norm.output.clone();let attention=y.iter().zip(&s.static_data.values).map(|(y,v)|y*v).sum();
 s.output=Some(Output{y,attention});Ok(())
}
fn execute_compute_graph<'a>(input:&'a Input,static_data:&'a StaticData)
 ->Result<(Output,Witness),&'static str>{
 use zkie_graph::executable::{ExecutableNode,Phase,Program,Slot};
 let (graph,order,_)=crate::attention_graph::compile_compute(&static_data.identity)?;
 let mut ports=vec![Vec::new();order.len()];
 for (slot,edge) in graph.edges().filter(|e|e.kind==zkie_graph::EdgeKind::Claim).enumerate(){
  for p in [edge.from,edge.to] {
   let node=graph.port(p).ok_or("port")?.node;
   ports[node.0].push((p,Slot(slot)));
  }
 }
 let mut entries:Vec<(zkie_graph::NodeId,Box<dyn ExecutableNode<ComputeState<'a>,Error=&'static str>>)>=Vec::new();
 for &node in &order {
  let action:ComputeAction=match (node.0,graph.node_kind(node)) {
   (5,Some(zkie_graph::NodeKind::Op))=>compute_score,(8,Some(zkie_graph::NodeKind::Op))=>compute_mask,
   (13,Some(zkie_graph::NodeKind::Op))=>compute_softmax,(15,Some(zkie_graph::NodeKind::Op))=>compute_dot,
   (6,Some(zkie_graph::NodeKind::Data))=>computed_score,(9,Some(zkie_graph::NodeKind::Data))=>computed_mask,
   (14,Some(zkie_graph::NodeKind::Data))=>computed_y,(16,Some(zkie_graph::NodeKind::Data))=>computed_output,
   (_,Some(zkie_graph::NodeKind::Data))=>compute_data,_=>return Err("unmapped compute node")};
  entries.push((node,Box::new(ComputeNode{kind:graph.node_kind(node).ok_or("node")?,ports:ports[node.0].clone(),action})));
 }
 let program=Program::new(graph,order,entries).map_err(|_|"compute graph")?;
 let mut state=ComputeState{input,static_data,query:None,scores:None,mask:None,masked_product:None,
  masked_scores:None,max:None,exp:None,norm:None,output:None};
 zkie_engine::serial::execute_program(&program,Phase::Compute,&mut state).map_err(|_|"compute traversal")?;
 let output=state.output.ok_or("missing output")?;
 let witness=Witness{query:state.query.ok_or("query")?,scores:state.scores.ok_or("scores")?,
  mask:state.mask.ok_or("mask")?,masked_product:state.masked_product.ok_or("mask product")?,
  masked_scores:state.masked_scores.ok_or("masked scores")?,max:state.max.ok_or("max")?,
  exp:state.exp.ok_or("exp")?,norm:state.norm.ok_or("norm")?,output:output.clone()};
 Ok((output,witness))
}

struct ProveState<'a> {
 backends:&'a std::collections::HashMap<usize,Backend>,input:&'a Input,commitments:&'a Commitments,witness:&'a Witness,output:&'a Output,static_data:&'a StaticData,
 query:&'a Commitment,query_data:&'a ProverData,scores:&'a Commitment,scores_data:&'a ProverData,
 mask:&'a Commitment,mask_data:&'a ProverData,masked_product:&'a Commitment,masked_product_data:&'a ProverData,
 masked_scores:&'a Commitment,masked_scores_data:&'a ProverData,y:&'a Commitment,y_data:&'a ProverData,
 z:&'a Commitment,z_data:&'a ProverData,t:&'a Commitment,t_data:&'a ProverData,c_root:&'a Commitment,c_data:&'a ProverData,
 attention_root:&'a Commitment,attention_data:&'a ProverData,
 query_broadcast:Option<linear::Proof>,score:Option<product::Proof>,mask_product:Option<product::Proof>,
 mask_relation:Option<linear::Proof>,softmax:Option<softmax::Proof>,dot:Option<dot::Proof>,attention_proof:Option<linear::Proof>,
}
type ProveAction=for<'a> fn(&mut ProveState<'a>)->Result<(),&'static str>;
struct ProveNode {kind:zkie_graph::NodeKind,ports:Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>,action:ProveAction}
impl<'a> zkie_graph::executable::ExecutableNode<ProveState<'a>> for ProveNode {
 type Error=&'static str;
 fn kind(&self)->zkie_graph::NodeKind{self.kind}
 fn claim_ports(&self)->Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>{self.ports.clone()}
 fn compute(&self,_:&mut ProveState<'a>)->Result<(),Self::Error>{Err("prove program")}
 fn prove(&self,s:&mut ProveState<'a>)->Result<(),Self::Error>{(self.action)(s)}
 fn verify(&self,_:&mut ProveState<'a>)->Result<(),Self::Error>{Err("prove program")}
}
fn prove_data(_: &mut ProveState<'_>)->Result<(),&'static str>{Ok(())}
fn proved_score(s:&mut ProveState<'_>)->Result<(),&'static str>{s.score.as_ref().map(|_|()).ok_or("score claim")}
fn proved_mask(s:&mut ProveState<'_>)->Result<(),&'static str>{s.mask_relation.as_ref().map(|_|()).ok_or("masked claim")}
fn proved_y(s:&mut ProveState<'_>)->Result<(),&'static str>{s.softmax.as_ref().map(|_|()).ok_or("output claim")}
fn proved_output(s:&mut ProveState<'_>)->Result<(),&'static str>{s.dot.as_ref().map(|_|()).ok_or("result claim")}
fn prove_score(s:&mut ProveState<'_>)->Result<(),&'static str>{
 let backend=s.backends.get(&5).ok_or("transcript route")?;
 let stmt=linear::Statement{roots:vec![s.query.clone()],coefficients:vec![Scalar::new(1)],constant:signed(-s.input.query)};
 s.query_broadcast=Some(linear::prove(backend,&stmt,&[s.query_data.clone()])?);
 let roots=product::Roots{left:s.query.clone(),right:s.commitments.key.clone(),output:s.scores.clone()};
 let data=product::Data{left:s.query_data.clone(),right:s.commitments.key_data.clone().ok_or("key data")?,output:s.scores_data.clone()};
 s.score=Some(product::prove_static_right(backend,&roots,&data,&scalar_vec(&s.witness.query),&scalar_vec(&s.static_data.keys))?);Ok(())
}
fn prove_mask(s:&mut ProveState<'_>)->Result<(),&'static str>{
 let backend=s.backends.get(&8).ok_or("transcript route")?;
 let roots=product::Roots{left:s.mask.clone(),right:s.scores.clone(),output:s.masked_product.clone()};
 let data=product::Data{left:s.mask_data.clone(),right:s.scores_data.clone(),output:s.masked_product_data.clone()};
 s.mask_product=Some(product::prove(backend,&roots,&data,&scalar_vec(&s.witness.mask),&scalar_vec(&s.witness.scores))?);
 let stmt=linear::Statement{roots:vec![s.masked_scores.clone(),s.masked_product.clone(),s.mask.clone()],
  coefficients:vec![signed(1),signed(-1),signed(MASKED_SCORE)],constant:signed(-MASKED_SCORE)};
 s.mask_relation=Some(linear::prove(backend,&stmt,&[s.masked_scores_data.clone(),s.masked_product_data.clone(),s.mask_data.clone()])?);Ok(())
}
fn prove_softmax(s:&mut ProveState<'_>)->Result<(),&'static str>{
 let backend=s.backends.get(&13).ok_or("transcript route")?;
 let stmt=softmax::Statement{x:s.masked_scores.clone(),y:s.y.clone(),table:s.commitments.table.clone()};
 let data=softmax::Data{x:s.masked_scores_data.clone(),y:s.y_data.clone(),table:s.commitments.table_data.clone().ok_or("table data")?};
 s.softmax=Some(softmax::prove_prepared(backend,&stmt,&data,&s.witness.masked_scores,&s.static_data.table,
  s.t,s.t_data,s.z,s.z_data,s.c_root,s.c_data,&s.witness.max,&s.witness.exp,&s.witness.norm)?);Ok(())
}
fn prove_dot(s:&mut ProveState<'_>)->Result<(),&'static str>{
 let backend=s.backends.get(&15).ok_or("transcript route")?;
 let stmt=dot::Statement{left:s.y.clone(),right:s.commitments.value.clone(),total:signed(s.output.attention)};
 let data=dot::Data{left:s.y_data.clone(),right:s.commitments.value_data.clone().ok_or("value data")?};
 s.dot=Some(dot::prove(backend,&stmt,&data,&scalar_vec(&s.output.y),&scalar_vec(&s.static_data.values))?);
 let stmt=linear::Statement{roots:vec![s.attention_root.clone()],coefficients:vec![Scalar::new(1)],constant:signed(-s.output.attention)};
 s.attention_proof=Some(linear::prove(backend,&stmt,&[s.attention_data.clone()])?);Ok(())
}
fn graph_ports(graph:&zkie_graph::Graph,count:usize)->Result<Vec<Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>>,&'static str>{
 use zkie_graph::executable::Slot;
 let mut ports=vec![Vec::new();count];
 for (slot,edge) in graph.edges().filter(|e|e.kind==zkie_graph::EdgeKind::Claim).enumerate(){
  for p in [edge.from,edge.to] {let node=graph.port(p).ok_or("port")?.node;ports[node.0].push((p,Slot(slot)));}
 }
 Ok(ports)
}
fn execute_prove_graph<'a>(identity:&[u8],state:&mut ProveState<'a>)->Result<(),&'static str>{
 use zkie_graph::executable::{ExecutableNode,Phase,Program};
 let (graph,order,_)=crate::attention_graph::compile(identity)?;let ports=graph_ports(&graph,order.len())?;
 let mut entries:Vec<(zkie_graph::NodeId,Box<dyn ExecutableNode<ProveState<'a>,Error=&'static str>>)>=Vec::new();
 for &node in &order {
  let kind=graph.node_kind(node).ok_or("node")?;
  let action:ProveAction=match (node.0,kind) {(5,zkie_graph::NodeKind::Op)=>prove_score,(8,zkie_graph::NodeKind::Op)=>prove_mask,
   (13,zkie_graph::NodeKind::Op)=>prove_softmax,(15,zkie_graph::NodeKind::Op)=>prove_dot,
   (6,zkie_graph::NodeKind::Data)=>proved_score,(9,zkie_graph::NodeKind::Data)=>proved_mask,
   (14,zkie_graph::NodeKind::Data)=>proved_y,(16,zkie_graph::NodeKind::Data)=>proved_output,
   (_,zkie_graph::NodeKind::Data)=>prove_data,_=>return Err("unmapped prove node")};
  entries.push((node,Box::new(ProveNode{kind,ports:ports[node.0].clone(),action})));
 }
 let p=Program::new(graph,order,entries).map_err(|_|"prove graph")?;
 zkie_engine::serial::execute_program(&p,Phase::Prove,state).map_err(|_|"prove traversal")
}
struct VerifyState<'a> {backends:&'a std::collections::HashMap<usize,Backend>,statement:&'a Statement,commitments:&'a Commitments,proof:&'a Proof,score:bool,mask:bool,softmax:bool,dot:bool}
impl VerifyState<'_>{fn root_for(&self,id:usize)->Option<&Commitment>{let p=self.proof;let c=self.commitments;
 match id {0=>Some(&p.query),1=>Some(&c.key),2=>Some(&p.mask),3=>Some(&c.table),4=>Some(&c.value),6=>Some(&p.scores),
  9=>Some(&p.masked_scores),10=>Some(&p.c),11=>Some(&p.z),12=>Some(&p.t),14=>Some(&p.y),16=>Some(&p.attention_root),_=>None}}}
type VerifyAction=for<'a> fn(&mut VerifyState<'a>)->Result<(),&'static str>;
struct VerifyNode {id:usize,incoming:Vec<usize>,kind:zkie_graph::NodeKind,ports:Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>,action:VerifyAction}
impl<'a> zkie_graph::executable::ExecutableNode<VerifyState<'a>> for VerifyNode {
 type Error=&'static str;
 fn kind(&self)->zkie_graph::NodeKind{self.kind}
 fn claim_ports(&self)->Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>{self.ports.clone()}
 fn compute(&self,_:&mut VerifyState<'a>)->Result<(),Self::Error>{Err("verify program")}
 fn prove(&self,_:&mut VerifyState<'a>)->Result<(),Self::Error>{Err("verify program")}
 fn verify(&self,s:&mut VerifyState<'a>)->Result<(),Self::Error>{
  if self.kind==zkie_graph::NodeKind::Op {zkie_graph::claim_audit::enter_operator(self.id)?;}
  (self.action)(s)?;
  if self.kind==zkie_graph::NodeKind::Data {
   if !self.incoming.is_empty(){let root=s.root_for(self.id).ok_or("unknown claim boundary")?;
    for op in &self.incoming {if !zkie_graph::claim_audit::observed(*op,root)? {return Err("missing authenticated claim");}}}
  } Ok(())
 }
}
fn verify_data(_: &mut VerifyState<'_>)->Result<(),&'static str>{Ok(())}
fn verified_score(s:&mut VerifyState<'_>)->Result<(),&'static str>{if s.score{Ok(())}else{Err("score claim")}}
fn verified_mask(s:&mut VerifyState<'_>)->Result<(),&'static str>{if s.mask{Ok(())}else{Err("masked claim")}}
fn verified_y(s:&mut VerifyState<'_>)->Result<(),&'static str>{if s.softmax{Ok(())}else{Err("output claim")}}
fn verified_output(s:&mut VerifyState<'_>)->Result<(),&'static str>{if s.dot{Ok(())}else{Err("result claim")}}
fn verify_score(s:&mut VerifyState<'_>)->Result<(),&'static str>{
 let backend=s.backends.get(&5).ok_or("transcript route")?;
 let p=s.proof;let c=s.commitments;
 let stmt=linear::Statement{roots:vec![p.query.clone()],coefficients:vec![Scalar::new(1)],constant:signed(-s.statement.query)};
 linear::verify(backend,&stmt,&p.query_broadcast)?;
 product::verify_static_right(backend,&product::Roots{left:p.query.clone(),right:c.key.clone(),output:p.scores.clone()},&p.score)?;
 s.score=true;Ok(())
}
fn verify_mask(s:&mut VerifyState<'_>)->Result<(),&'static str>{
 let backend=s.backends.get(&8).ok_or("transcript route")?;
 let p=s.proof;
 product::verify(backend,&product::Roots{left:p.mask.clone(),right:p.scores.clone(),output:p.masked_product.clone()},&p.mask_product)?;
 let stmt=linear::Statement{roots:vec![p.masked_scores.clone(),p.masked_product.clone(),p.mask.clone()],
  coefficients:vec![signed(1),signed(-1),signed(MASKED_SCORE)],constant:signed(-MASKED_SCORE)};
 linear::verify(backend,&stmt,&p.mask_relation)?;s.mask=true;Ok(())
}
fn verify_softmax(s:&mut VerifyState<'_>)->Result<(),&'static str>{
 let backend=s.backends.get(&13).ok_or("transcript route")?;
 let p=s.proof;
 let stmt=softmax::Statement{x:p.masked_scores.clone(),y:p.y.clone(),table:s.commitments.table.clone()};
 softmax::verify_prepared(backend,&stmt,&p.t,&p.z,&p.c,&p.softmax)?;s.softmax=true;Ok(())
}
fn verify_dot(s:&mut VerifyState<'_>)->Result<(),&'static str>{
 let backend=s.backends.get(&15).ok_or("transcript route")?;
 let p=s.proof;
 let stmt=dot::Statement{left:p.y.clone(),right:s.commitments.value.clone(),total:signed(s.statement.attention)};
 dot::verify(backend,&stmt,&p.dot)?;
 let stmt=linear::Statement{roots:vec![p.attention_root.clone()],coefficients:vec![Scalar::new(1)],constant:signed(-s.statement.attention)};
 linear::verify(backend,&stmt,&p.attention_proof)?;s.dot=true;Ok(())
}
fn execute_verify_graph<'a>(identity:&[u8],state:&mut VerifyState<'a>)->Result<(),&'static str>{
 use zkie_graph::executable::{ExecutableNode,Phase,Program};
 let _audit=zkie_graph::claim_audit::begin()?;
 let (graph,order,_)=crate::attention_graph::compile(identity)?;let ports=graph_ports(&graph,order.len())?;
 let mut entries:Vec<(zkie_graph::NodeId,Box<dyn ExecutableNode<VerifyState<'a>,Error=&'static str>>)>=Vec::new();
 for &node in &order {
  let kind=graph.node_kind(node).ok_or("node")?;
  let action:VerifyAction=match (node.0,kind) {(5,zkie_graph::NodeKind::Op)=>verify_score,(8,zkie_graph::NodeKind::Op)=>verify_mask,
   (13,zkie_graph::NodeKind::Op)=>verify_softmax,(15,zkie_graph::NodeKind::Op)=>verify_dot,
   (6,zkie_graph::NodeKind::Data)=>verified_score,(9,zkie_graph::NodeKind::Data)=>verified_mask,
   (14,zkie_graph::NodeKind::Data)=>verified_y,(16,zkie_graph::NodeKind::Data)=>verified_output,
   (_,zkie_graph::NodeKind::Data)=>verify_data,_=>return Err("unmapped verify node")};
  let incoming=graph.edges().filter(|e|e.kind==zkie_graph::EdgeKind::Claim&&graph.port(e.to).is_some_and(|p|p.node==node))
   .filter_map(|e|graph.port(e.from).map(|p|p.node.0)).collect();
  entries.push((node,Box::new(VerifyNode{id:node.0,incoming,kind,ports:ports[node.0].clone(),action})));
 }
 let p=Program::new(graph,order,entries).map_err(|_|"verify graph")?;
 zkie_engine::serial::execute_program(&p,Phase::Verify,state).map_err(|_|"verify traversal")
}

fn routed_backends(params:Parameters,identity:&[u8],dag:zkie_graph::numeric_contract::ProofDagId,binding:&[u8])->Result<std::collections::HashMap<usize,Backend>,&'static str>{
 let (graph,_,_)=crate::attention_graph::compile(identity)?;
 let seeds=zkie_graph::transcript_router::fanout(&graph,dag,zkie_graph::NodeId(17),binding)?;
 let mut out=std::collections::HashMap::new();
 for (node,seed) in seeds {out.insert(node.0,Backend::new_bound(params,seed).map_err(|_|"routed backend")?);}
 Ok(out)
}

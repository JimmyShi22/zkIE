//! Two causal query rows with one combined 512-entry score and mask proof.
//! Research implementation; not a production or full GPT-2 Model.
use sha2::{Digest,Sha256};
use zkie_core::pcs::whir::{Backend,Commitment,Parameters,ProverData,Scalar};
use zkie_engine::{Model,ProvingInput,integer_context::RequestKey};
use zkie_graph::{numeric_contract::ProofDagId,max_research as max,exp_tail_research as tail,normalize_research as norm,
    product512_research as product,linear512_research as linear,linear_research as linear256,link512_research as link,
    softmax_proof_research as softmax,dot_research as dot};
const S:i64=-(1i64<<40);
const TABLE_HASH:[u8;32]=[0x15,0x70,0x04,0x48,0x62,0xc5,0x7e,0xb2,0x61,0x27,0xb3,0x0e,0xc7,0x09,0x7c,0x2f,
 0xe0,0xd3,0xc1,0x54,0x69,0xf3,0x28,0x3c,0x86,0x8a,0xcb,0x82,0x3c,0x05,0xb0,0x7e];
fn signed(v:i64)->Scalar{if v>=0 {Scalar::new(v as u64)}else{Scalar::new(0)-Scalar::new(v.unsigned_abs())}}
fn scalars(v:&[i64])->Vec<Scalar>{v.iter().map(|v|signed(*v)).collect()}
pub struct Input {pub query:[i64;2],pub valid:[usize;2]}
#[derive(Clone,Debug,PartialEq,Eq)] pub struct Output {pub y:[Vec<i64>;2],pub attention:[i64;2]}
struct RowWitness {x:Vec<i64>,max:max::Witness,exp:tail::Witness,norm:norm::Witness}
pub struct Witness {query:Vec<i64>,scores:Vec<i64>,mask:Vec<i64>,masked_product:Vec<i64>,masked:Vec<i64>,rows:Vec<RowWitness>,output:Output}
struct StaticData {keys:Vec<i64>,values:Vec<i64>,table:Vec<u64>,identity:Vec<u8>}
pub struct Commitments {key:Commitment,value:Commitment,table:Commitment,identity:Vec<u8>,dag:ProofDagId,
 key_data:Option<ProverData>,value_data:Option<ProverData>,table_data:Option<ProverData>}
impl Commitments {pub fn dag_id(&self)->ProofDagId{self.dag} pub fn public(&self)->Self{Self{key:self.key.clone(),value:self.value.clone(),table:self.table.clone(),
 identity:self.identity.clone(),dag:self.dag,key_data:None,value_data:None,table_data:None}}}
pub struct TwoQuery {b8:Backend,b9:Backend,p8:Parameters,static_data:Option<StaticData>,approved:Option<ProofDagId>,calls:std::cell::Cell<usize>}
pub struct Statement {pub query:[i64;2],pub valid:[usize;2],pub y:[Commitment;2],pub attention:[i64;2]}
#[derive(serde::Serialize,serde::Deserialize)]
struct RowProof {x:Commitment,y:Commitment,z:Commitment,t:Commitment,c:Commitment,attention_root:Commitment,
 link:link::Proof,softmax:softmax::Proof,dot:dot::Proof,attention_proof:linear256::Proof}
#[derive(serde::Serialize,serde::Deserialize)]
pub struct Proof {query:Commitment,scores:Commitment,mask:Commitment,masked_product:Commitment,masked:Commitment,
 score:product::Proof,mask_product:product::Proof,mask_relation:linear::Proof,rows:Vec<RowProof>}
impl Proof {pub fn output_roots(&self)->Result<[Commitment;2],&'static str>{
 if self.rows.len()!=2{return Err("shape");}Ok([self.rows[0].y.clone(),self.rows[1].y.clone()])
}}
fn commit(b:&Backend,v:&[Scalar])->Result<(Commitment,ProverData),&'static str>{b.commit(v,&mut b.context()).map_err(|_|"commit")}
fn frame(hash:&mut Sha256,b:&[u8]){hash.update((b.len() as u64).to_le_bytes());hash.update(b);}
fn registered(identity:&[u8],roots:&[&Commitment])->Result<ProofDagId,&'static str>{
 let (_,_,template)=crate::two_query_graph::compile(identity)?;
 let mut h=Sha256::new();h.update(b"zkie-two-query-research-registered-v1");h.update(template.0);frame(&mut h,identity);
 for root in roots {frame(&mut h,&bincode::serialize(root).map_err(|_|"root encoding")?);}
 Ok(ProofDagId(h.finalize().into()))
}
fn binding(c:&Commitments,input:&Input,output:&Output,roots:&[&Commitment])->Result<Vec<u8>,&'static str>{
 let mut h=Sha256::new();h.update(b"zkie-two-query-global-v1");h.update(c.dag.0);frame(&mut h,&c.identity);
 for q in input.query {h.update(q.to_le_bytes());}for n in input.valid {h.update((n as u64).to_le_bytes());}
 for v in output.attention {h.update(v.to_le_bytes());}
 for root in roots {frame(&mut h,&bincode::serialize(root).map_err(|_|"root encoding")?);}
 Ok(h.finalize().to_vec())
}
fn query_column(input:&Input)->Vec<i64>{(0..512).map(|i|input.query[i/256]).collect()}
fn mask_column(input:&Input)->Vec<i64>{(0..512).map(|i|i64::from(i%256<input.valid[i/256])).collect()}
fn key_column(keys:&[i64])->Vec<i64>{keys.iter().chain(keys).copied().collect()}
impl TwoQuery {
 pub fn new_prover(p:Parameters,keys:Vec<i64>,values:Vec<i64>,table:Vec<u64>)->Result<Self,&'static str>{
  if p.num_variables!=8||keys.len()!=256||values.len()!=256||table.len()!=256{return Err("shape");}
  if keys.iter().any(|&x|i128::from(x).abs()>=(1i128<<35))||values.iter().any(|&x|i128::from(x).abs()>=(1i128<<15)){return Err("static range");}
  let raw:Vec<_>=table.iter().flat_map(|v|v.to_le_bytes()).collect();
  if <[u8;32]>::from(Sha256::digest(&raw))!=TABLE_HASH{return Err("table");}
  let mut id=b"two-query-score512-row256-v1".to_vec();
  id.extend(p.version.to_le_bytes());id.extend((p.security_bits as u64).to_le_bytes());id.extend((p.pow_bits as u64).to_le_bytes());
  for x in &keys{id.extend(x.to_le_bytes());}for x in &values{id.extend(x.to_le_bytes());}id.extend(raw);
  let identity=Sha256::digest(id).to_vec();
  Ok(Self{b8:Backend::new(p).map_err(|_|"backend")?,b9:Backend::new(Parameters{num_variables:9,..p}).map_err(|_|"backend")?,p8:p,
   static_data:Some(StaticData{keys,values,table,identity}),approved:None,calls:std::cell::Cell::new(0)})
 }
 pub fn new_verifier(p:Parameters,approved:ProofDagId)->Result<Self,&'static str>{
  if p.num_variables!=8{return Err("shape");}
  Ok(Self{b8:Backend::new(p).map_err(|_|"backend")?,b9:Backend::new(Parameters{num_variables:9,..p}).map_err(|_|"backend")?,p8:p,
   static_data:None,approved:Some(approved),calls:std::cell::Cell::new(0)})
 }
 pub fn compute_calls(&self)->usize{self.calls.get()}
}
mod commit;
mod inference;
mod prover;
mod verifier;

impl Model for TwoQuery {
 type Input=Input;type Statement=Statement;type Output=Output;type Witness=Witness;
 type Commitments=Commitments;type Proof=Proof;type Error=&'static str;

 fn commit(&self)->Result<Self::Commitments,Self::Error>{self.commit_model()}
 fn request_key(&self,input:&Self::Input,c:&Self::Commitments)->Result<RequestKey,Self::Error>{self.request_key_model(input,c)}
 fn compute(&self,input:&Self::Input,c:&Self::Commitments)->Result<(Self::Output,Self::Witness),Self::Error>{self.compute_model(input,c)}
 fn prove_witness(&self,input:&Self::Input,c:&Self::Commitments,execution:ProvingInput<'_,Self::Output,Self::Witness>)->Result<Self::Proof,Self::Error>{self.prove_witness_model(input,c,execution)}
 fn verify(&self,statement:&Self::Statement,c:&Self::Commitments,proof:&Self::Proof)->Result<(),Self::Error>{self.verify_model(statement,c,proof)}
}


struct ComputeState<'a>{
 input:&'a Input,static_data:&'a StaticData,
 query:Option<Vec<i64>>,scores:Option<Vec<i64>>,mask:Option<Vec<i64>>,
 masked_product:Option<Vec<i64>>,masked:Option<Vec<i64>>,
 x:[Option<Vec<i64>>;2],rows:[Option<RowWitness>;2],attention:[Option<i64>;2],
}
type ComputeAction=for<'a> fn(&mut ComputeState<'a>)->Result<(),&'static str>;
struct ComputeNode{kind:zkie_graph::NodeKind,ports:Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>,action:ComputeAction}
impl<'a> zkie_graph::executable::ExecutableNode<ComputeState<'a>> for ComputeNode{
 type Error=&'static str;
 fn kind(&self)->zkie_graph::NodeKind{self.kind}
 fn claim_ports(&self)->Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>{self.ports.clone()}
 fn compute(&self,s:&mut ComputeState<'a>)->Result<(),Self::Error>{(self.action)(s)}
 fn prove(&self,_:&mut ComputeState<'a>)->Result<(),Self::Error>{Err("compute program")}
 fn verify(&self,_:&mut ComputeState<'a>)->Result<(),Self::Error>{Err("compute program")}
}
fn data(_: &mut ComputeState<'_>)->Result<(),&'static str>{Ok(())}
fn score(s:&mut ComputeState<'_>)->Result<(),&'static str>{
 let query=query_column(s.input);let keys=key_column(&s.static_data.keys);
 s.scores=Some(query.iter().zip(&keys).map(|(q,k)|q*k).collect());s.query=Some(query);Ok(())
}
fn mask(s:&mut ComputeState<'_>)->Result<(),&'static str>{
 let scores=s.scores.as_ref().ok_or("score")?;let mask=mask_column(s.input);
 let product:Vec<_>=scores.iter().zip(&mask).map(|(x,m)|x*m).collect();
 let masked=product.iter().zip(&mask).map(|(x,m)|x+S*(1-m)).collect();
 s.mask=Some(mask);s.masked_product=Some(product);s.masked=Some(masked);Ok(())
}
fn link0(s:&mut ComputeState<'_>)->Result<(),&'static str>{s.x[0]=Some(s.masked.as_ref().ok_or("mask")?[..256].to_vec());Ok(())}
fn link1(s:&mut ComputeState<'_>)->Result<(),&'static str>{s.x[1]=Some(s.masked.as_ref().ok_or("mask")?[256..].to_vec());Ok(())}
fn softmax_row(s:&mut ComputeState<'_>,i:usize)->Result<(),&'static str>{
 let x=s.x[i].as_ref().ok_or("projection")?.clone();let max=max::prepare(&x)?;
 let exp=tail::prepare(&max.z,&s.static_data.table)?;let norm=norm::prepare(&exp.output)?;
 s.rows[i]=Some(RowWitness{x,max,exp,norm});Ok(())
}
fn softmax0(s:&mut ComputeState<'_>)->Result<(),&'static str>{softmax_row(s,0)}
fn softmax1(s:&mut ComputeState<'_>)->Result<(),&'static str>{softmax_row(s,1)}
fn dot_row(s:&mut ComputeState<'_>,i:usize)->Result<(),&'static str>{
 let row=s.rows[i].as_ref().ok_or("softmax")?;
 s.attention[i]=Some(row.norm.output.iter().zip(&s.static_data.values).map(|(y,v)|y*v).sum());Ok(())
}
fn dot0(s:&mut ComputeState<'_>)->Result<(),&'static str>{dot_row(s,0)}
fn dot1(s:&mut ComputeState<'_>)->Result<(),&'static str>{dot_row(s,1)}
fn execute_compute_graph<'a>(input:&'a Input,static_data:&'a StaticData)->Result<(Output,Witness),&'static str>{
 use zkie_graph::executable::{ExecutableNode,Phase,Program,Slot};
 let (graph,order,_)=crate::two_query_graph::compile_compute(&static_data.identity)?;
 let mut ports=vec![Vec::new();order.len()];
 for (slot,e) in graph.edges().filter(|e|e.kind==zkie_graph::EdgeKind::Claim).enumerate(){
  for p in [e.from,e.to]{let n=graph.port(p).ok_or("port")?.node;ports[n.0].push((p,Slot(slot)));}
 }
 let mut nodes:Vec<(zkie_graph::NodeId,Box<dyn ExecutableNode<ComputeState<'a>,Error=&'static str>>)>=Vec::new();
 for &n in &order {
  let kind=graph.node_kind(n).ok_or("node")?;
  let action:ComputeAction=match (n.0,kind){
   (5,zkie_graph::NodeKind::Op)=>score,(8,zkie_graph::NodeKind::Op)=>mask,
   (10,zkie_graph::NodeKind::Op)=>link0,(15,zkie_graph::NodeKind::Op)=>softmax0,(17,zkie_graph::NodeKind::Op)=>dot0,
   (19,zkie_graph::NodeKind::Op)=>link1,(24,zkie_graph::NodeKind::Op)=>softmax1,(26,zkie_graph::NodeKind::Op)=>dot1,
   (_,zkie_graph::NodeKind::Data)=>data,_=>return Err("unmapped compute node")};
  nodes.push((n,Box::new(ComputeNode{kind,ports:ports[n.0].clone(),action})));
 }
 let p=Program::new(graph,order,nodes).map_err(|_|"compute graph")?;
 let mut s=ComputeState{input,static_data,query:None,scores:None,mask:None,masked_product:None,masked:None,
  x:[None,None],rows:[None,None],attention:[None,None]};
 zkie_engine::serial::execute_program(&p,Phase::Compute,&mut s).map_err(|_|"compute traversal")?;
 let a=s.rows[0].take().ok_or("row 0")?;let b=s.rows[1].take().ok_or("row 1")?;
 let output=Output{y:[a.norm.output.clone(),b.norm.output.clone()],attention:[s.attention[0].ok_or("dot 0")?,s.attention[1].ok_or("dot 1")?]};
 let witness=Witness{query:s.query.ok_or("query")?,scores:s.scores.ok_or("scores")?,mask:s.mask.ok_or("mask")?,
  masked_product:s.masked_product.ok_or("mask product")?,masked:s.masked.ok_or("masked")?,rows:vec![a,b],output:output.clone()};
 Ok((output,witness))
}

type RowPrepared=(Commitment,ProverData,Commitment,ProverData,Commitment,ProverData,Commitment,ProverData,Commitment,ProverData,Commitment,ProverData);
struct ProveState<'a>{
 backends:&'a std::collections::HashMap<usize,(Backend,Backend)>,commitments:&'a Commitments,witness:&'a Witness,output:&'a Output,static_data:&'a StaticData,
 query:&'a Commitment,qd:&'a ProverData,scores:&'a Commitment,sd:&'a ProverData,mask:&'a Commitment,md:&'a ProverData,
 masked_product:&'a Commitment,mpd:&'a ProverData,masked:&'a Commitment,xmd:&'a ProverData,rows:&'a [RowPrepared],
 score:Option<product::Proof>,mask_product:Option<product::Proof>,mask_relation:Option<linear::Proof>,
 links:[Option<link::Proof>;2],softmax:[Option<softmax::Proof>;2],dot:[Option<dot::Proof>;2],attention_proof:[Option<linear256::Proof>;2],
}
type ProveAction=for<'a> fn(&mut ProveState<'a>)->Result<(),&'static str>;
struct ProveNode{kind:zkie_graph::NodeKind,ports:Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>,action:ProveAction}
impl<'a> zkie_graph::executable::ExecutableNode<ProveState<'a>> for ProveNode{
 type Error=&'static str;fn kind(&self)->zkie_graph::NodeKind{self.kind}
 fn claim_ports(&self)->Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>{self.ports.clone()}
 fn compute(&self,_:&mut ProveState<'a>)->Result<(),Self::Error>{Err("prove program")}
 fn prove(&self,s:&mut ProveState<'a>)->Result<(),Self::Error>{(self.action)(s)}
 fn verify(&self,_:&mut ProveState<'a>)->Result<(),Self::Error>{Err("prove program")}
}
fn prove_data(_: &mut ProveState<'_>)->Result<(),&'static str>{Ok(())}
fn prove_score(s:&mut ProveState<'_>)->Result<(),&'static str>{
 let (_b8,b9)=s.backends.get(&(5)).ok_or("transcript route")?;
 let roots=product::Roots{left:s.query.clone(),right:s.commitments.key.clone(),output:s.scores.clone()};
 let data=product::Data{left:s.qd.clone(),right:s.commitments.key_data.clone().ok_or("key data")?,output:s.sd.clone()};
 s.score=Some(product::prove_static_right(b9,&roots,&data,&scalars(&s.witness.query),&scalars(&key_column(&s.static_data.keys)))?);Ok(())
}
fn prove_mask(s:&mut ProveState<'_>)->Result<(),&'static str>{
 let (_b8,b9)=s.backends.get(&(8)).ok_or("transcript route")?;
 let roots=product::Roots{left:s.mask.clone(),right:s.scores.clone(),output:s.masked_product.clone()};
 let data=product::Data{left:s.md.clone(),right:s.sd.clone(),output:s.mpd.clone()};
 s.mask_product=Some(product::prove(b9,&roots,&data,&scalars(&s.witness.mask),&scalars(&s.witness.scores))?);
 let stmt=linear::Statement{roots:vec![s.masked.clone(),s.masked_product.clone(),s.mask.clone()],
  coefficients:vec![signed(1),signed(-1),signed(S)],constant:signed(-S)};
 s.mask_relation=Some(linear::prove(b9,&stmt,&[s.xmd.clone(),s.mpd.clone(),s.md.clone()])?);Ok(())
}
fn prove_link_row(s:&mut ProveState<'_>,i:usize)->Result<(),&'static str>{
 let (b8,b9)=s.backends.get(&(if i==0{10}else{19})).ok_or("transcript route")?;
 let r=&s.rows[i];s.links[i]=Some(link::prove(b8,b9,s.masked,&r.0,s.xmd,&r.1,i as u8)?);Ok(())
}
fn prove_link0(s:&mut ProveState<'_>)->Result<(),&'static str>{prove_link_row(s,0)}
fn prove_link1(s:&mut ProveState<'_>)->Result<(),&'static str>{prove_link_row(s,1)}
fn prove_softmax_row(s:&mut ProveState<'_>,i:usize)->Result<(),&'static str>{
 let (b8,_b9)=s.backends.get(&(if i==0{15}else{24})).ok_or("transcript route")?;
 let r=&s.rows[i];let w=&s.witness.rows[i];
 let stmt=softmax::Statement{x:r.0.clone(),y:r.2.clone(),table:s.commitments.table.clone()};
 let data=softmax::Data{x:r.1.clone(),y:r.3.clone(),table:s.commitments.table_data.clone().ok_or("table data")?};
 s.softmax[i]=Some(softmax::prove_prepared(b8,&stmt,&data,&w.x,&s.static_data.table,&r.6,&r.7,&r.4,&r.5,&r.8,&r.9,&w.max,&w.exp,&w.norm)?);Ok(())
}
fn prove_softmax0(s:&mut ProveState<'_>)->Result<(),&'static str>{prove_softmax_row(s,0)}
fn prove_softmax1(s:&mut ProveState<'_>)->Result<(),&'static str>{prove_softmax_row(s,1)}
fn prove_dot_row(s:&mut ProveState<'_>,i:usize)->Result<(),&'static str>{
 let (b8,_b9)=s.backends.get(&(if i==0{17}else{26})).ok_or("transcript route")?;
 let r=&s.rows[i];let stmt=dot::Statement{left:r.2.clone(),right:s.commitments.value.clone(),total:signed(s.output.attention[i])};
 let data=dot::Data{left:r.3.clone(),right:s.commitments.value_data.clone().ok_or("value data")?};
 s.dot[i]=Some(dot::prove(b8,&stmt,&data,&scalars(&s.output.y[i]),&scalars(&s.static_data.values))?);
 let stmt=linear256::Statement{roots:vec![r.10.clone()],coefficients:vec![Scalar::new(1)],constant:signed(-s.output.attention[i])};
 s.attention_proof[i]=Some(linear256::prove(b8,&stmt,&[r.11.clone()])?);Ok(())
}
fn prove_dot0(s:&mut ProveState<'_>)->Result<(),&'static str>{prove_dot_row(s,0)}
fn prove_dot1(s:&mut ProveState<'_>)->Result<(),&'static str>{prove_dot_row(s,1)}
fn graph_ports(graph:&zkie_graph::Graph,count:usize)->Result<Vec<Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>>,&'static str>{
 use zkie_graph::executable::Slot;let mut ports=vec![Vec::new();count];
 for (i,e) in graph.edges().filter(|e|e.kind==zkie_graph::EdgeKind::Claim).enumerate(){
  for p in [e.from,e.to]{let n=graph.port(p).ok_or("port")?.node;ports[n.0].push((p,Slot(i)));}
 }Ok(ports)
}
fn execute_prove_graph<'a>(identity:&[u8],state:&mut ProveState<'a>)->Result<(),&'static str>{
 use zkie_graph::executable::{ExecutableNode,Phase,Program};
 let (g,order,_)=crate::two_query_graph::compile(identity)?;let ports=graph_ports(&g,order.len())?;
 let mut nodes:Vec<(zkie_graph::NodeId,Box<dyn ExecutableNode<ProveState<'a>,Error=&'static str>>)>=Vec::new();
 for &n in &order {
  let kind=g.node_kind(n).ok_or("node")?;
  let action:ProveAction=match (n.0,kind){
   (5,zkie_graph::NodeKind::Op)=>prove_score,(8,zkie_graph::NodeKind::Op)=>prove_mask,
   (10,zkie_graph::NodeKind::Op)=>prove_link0,(15,zkie_graph::NodeKind::Op)=>prove_softmax0,(17,zkie_graph::NodeKind::Op)=>prove_dot0,
   (19,zkie_graph::NodeKind::Op)=>prove_link1,(24,zkie_graph::NodeKind::Op)=>prove_softmax1,(26,zkie_graph::NodeKind::Op)=>prove_dot1,
   (_,zkie_graph::NodeKind::Data)=>prove_data,_=>return Err("unmapped prove node")};
  nodes.push((n,Box::new(ProveNode{kind,ports:ports[n.0].clone(),action})));
 }
 let p=Program::new(g,order,nodes).map_err(|_|"prove graph")?;
 zkie_engine::serial::execute_program(&p,Phase::Prove,state).map_err(|_|"prove traversal")
}
struct VerifyState<'a>{backends:&'a std::collections::HashMap<usize,(Backend,Backend)>,statement:&'a Statement,commitments:&'a Commitments,proof:&'a Proof,
 score:bool,mask:bool,links:[bool;2],softmax:[bool;2],dot:[bool;2]}
impl VerifyState<'_>{fn root_for(&self,id:usize)->Option<&Commitment>{let p=self.proof;let c=self.commitments;
 match id {0=>Some(&p.query),1=>Some(&c.key),2=>Some(&p.mask),3=>Some(&c.table),4=>Some(&c.value),6=>Some(&p.scores),
 9=>Some(&p.masked),11=>Some(&p.rows[0].x),12=>Some(&p.rows[0].c),13=>Some(&p.rows[0].z),14=>Some(&p.rows[0].t),16=>Some(&p.rows[0].y),18=>Some(&p.rows[0].attention_root),
 20=>Some(&p.rows[1].x),21=>Some(&p.rows[1].c),22=>Some(&p.rows[1].z),23=>Some(&p.rows[1].t),25=>Some(&p.rows[1].y),27=>Some(&p.rows[1].attention_root),_=>None}}}
type VerifyAction=for<'a> fn(&mut VerifyState<'a>)->Result<(),&'static str>;
struct VerifyNode{id:usize,incoming:Vec<usize>,kind:zkie_graph::NodeKind,ports:Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>,action:VerifyAction}
impl<'a> zkie_graph::executable::ExecutableNode<VerifyState<'a>> for VerifyNode{
 type Error=&'static str;fn kind(&self)->zkie_graph::NodeKind{self.kind}
 fn claim_ports(&self)->Vec<(zkie_graph::PortId,zkie_graph::executable::Slot)>{self.ports.clone()}
 fn compute(&self,_:&mut VerifyState<'a>)->Result<(),Self::Error>{Err("verify program")}
 fn prove(&self,_:&mut VerifyState<'a>)->Result<(),Self::Error>{Err("verify program")}
 fn verify(&self,s:&mut VerifyState<'a>)->Result<(),Self::Error>{
  if self.kind==zkie_graph::NodeKind::Op {zkie_graph::claim_audit::enter_operator(self.id)?;}
  (self.action)(s)?;
  if self.kind==zkie_graph::NodeKind::Data {
   if !self.incoming.is_empty(){let root=s.root_for(self.id).ok_or("unknown claim boundary")?;
    for op in &self.incoming {if !zkie_graph::claim_audit::observed(*op,root)? {return Err("missing authenticated claim");}}}
  }Ok(())
 }
}
fn verify_data(_: &mut VerifyState<'_>)->Result<(),&'static str>{Ok(())}
fn verify_score(s:&mut VerifyState<'_>)->Result<(),&'static str>{
 let (_b8,b9)=s.backends.get(&(5)).ok_or("transcript route")?;
 let p=s.proof;product::verify_static_right(b9,&product::Roots{left:p.query.clone(),right:s.commitments.key.clone(),output:p.scores.clone()},&p.score)?;
 s.score=true;Ok(())
}
fn verify_mask(s:&mut VerifyState<'_>)->Result<(),&'static str>{
 let (_b8,b9)=s.backends.get(&(8)).ok_or("transcript route")?;
 let p=s.proof;product::verify(b9,&product::Roots{left:p.mask.clone(),right:p.scores.clone(),output:p.masked_product.clone()},&p.mask_product)?;
 let stmt=linear::Statement{roots:vec![p.masked.clone(),p.masked_product.clone(),p.mask.clone()],
  coefficients:vec![signed(1),signed(-1),signed(S)],constant:signed(-S)};
 linear::verify(b9,&stmt,&p.mask_relation)?;s.mask=true;Ok(())
}
fn verify_link_row(s:&mut VerifyState<'_>,i:usize)->Result<(),&'static str>{
 let (b8,b9)=s.backends.get(&(if i==0{10}else{19})).ok_or("transcript route")?;
 let r=&s.proof.rows[i];link::verify(b8,b9,&s.proof.masked,&r.x,i as u8,&r.link)?;s.links[i]=true;Ok(())
}
fn verify_link0(s:&mut VerifyState<'_>)->Result<(),&'static str>{verify_link_row(s,0)}
fn verify_link1(s:&mut VerifyState<'_>)->Result<(),&'static str>{verify_link_row(s,1)}
fn verify_softmax_row(s:&mut VerifyState<'_>,i:usize)->Result<(),&'static str>{
 let (b8,_b9)=s.backends.get(&(if i==0{15}else{24})).ok_or("transcript route")?;
 let r=&s.proof.rows[i];softmax::verify_prepared(b8,&softmax::Statement{x:r.x.clone(),y:r.y.clone(),table:s.commitments.table.clone()},&r.t,&r.z,&r.c,&r.softmax)?;
 s.softmax[i]=true;Ok(())
}
fn verify_softmax0(s:&mut VerifyState<'_>)->Result<(),&'static str>{verify_softmax_row(s,0)}
fn verify_softmax1(s:&mut VerifyState<'_>)->Result<(),&'static str>{verify_softmax_row(s,1)}
fn verify_dot_row(s:&mut VerifyState<'_>,i:usize)->Result<(),&'static str>{
 let (b8,_b9)=s.backends.get(&(if i==0{17}else{26})).ok_or("transcript route")?;
 let r=&s.proof.rows[i];dot::verify(b8,&dot::Statement{left:r.y.clone(),right:s.commitments.value.clone(),total:signed(s.statement.attention[i])},&r.dot)?;
 let stmt=linear256::Statement{roots:vec![r.attention_root.clone()],coefficients:vec![Scalar::new(1)],constant:signed(-s.statement.attention[i])};
 linear256::verify(b8,&stmt,&r.attention_proof)?;s.dot[i]=true;Ok(())
}
fn verify_dot0(s:&mut VerifyState<'_>)->Result<(),&'static str>{verify_dot_row(s,0)}
fn verify_dot1(s:&mut VerifyState<'_>)->Result<(),&'static str>{verify_dot_row(s,1)}
fn execute_verify_graph<'a>(identity:&[u8],state:&mut VerifyState<'a>)->Result<(),&'static str>{
 use zkie_graph::executable::{ExecutableNode,Phase,Program};
 let _audit=zkie_graph::claim_audit::begin()?;
 let (g,order,_)=crate::two_query_graph::compile(identity)?;let ports=graph_ports(&g,order.len())?;
 let mut nodes:Vec<(zkie_graph::NodeId,Box<dyn ExecutableNode<VerifyState<'a>,Error=&'static str>>)>=Vec::new();
 for &n in &order {
  let kind=g.node_kind(n).ok_or("node")?;
  let action:VerifyAction=match (n.0,kind){
   (5,zkie_graph::NodeKind::Op)=>verify_score,(8,zkie_graph::NodeKind::Op)=>verify_mask,
   (10,zkie_graph::NodeKind::Op)=>verify_link0,(15,zkie_graph::NodeKind::Op)=>verify_softmax0,(17,zkie_graph::NodeKind::Op)=>verify_dot0,
   (19,zkie_graph::NodeKind::Op)=>verify_link1,(24,zkie_graph::NodeKind::Op)=>verify_softmax1,(26,zkie_graph::NodeKind::Op)=>verify_dot1,
   (_,zkie_graph::NodeKind::Data)=>verify_data,_=>return Err("unmapped verify node")};
  let incoming=g.edges().filter(|e|e.kind==zkie_graph::EdgeKind::Claim&&g.port(e.to).is_some_and(|p|p.node==n))
   .filter_map(|e|g.port(e.from).map(|p|p.node.0)).collect();
  nodes.push((n,Box::new(VerifyNode{id:n.0,incoming,kind,ports:ports[n.0].clone(),action})));
 }
 let p=Program::new(g,order,nodes).map_err(|_|"verify graph")?;
 zkie_engine::serial::execute_program(&p,Phase::Verify,state).map_err(|_|"verify traversal")
}

fn routed_backends(params:Parameters,identity:&[u8],dag:ProofDagId,binding:&[u8])->Result<std::collections::HashMap<usize,(Backend,Backend)>,&'static str>{
 let (graph,_,_)=crate::two_query_graph::compile(identity)?;
 let seeds=zkie_graph::transcript_router::fanout(&graph,dag,zkie_graph::NodeId(28),binding)?;
 let mut out=std::collections::HashMap::new();
 for (node,seed) in seeds {let a=Backend::new_bound(params,seed.clone()).map_err(|_|"routed backend")?;
  let b=Backend::new_bound(Parameters{num_variables:9,..params},seed).map_err(|_|"routed backend")?;out.insert(node.0,(a,b));}
 Ok(out)
}

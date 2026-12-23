//! Exact u16 arithmetic Model experiment. The verifier owns the full inputs
//! and registered weights. This POC does not establish private input bounds.
use std::collections::HashMap;
use p3_field::PrimeField64;
use sha2::{Digest,Sha256};
use zkie_core::pcs::whir::{Backend,Commitment,Parameters,ProverData,Scalar};
use zkie_engine::{Model,ProvingInput,integer_context::RequestKey};
use zkie_graph::{composable::{self,Add,Mul,Plan,Relation,Terminal,Virtual},executable::Slot,
 numeric_contract::{CompiledSpec,NumericPort,ProofDagId,ErrorBudget,Conversion,Rounding},EdgeKind};

#[derive(Clone,Copy,PartialEq,Eq)] pub enum Op { Mul, AddMul }
#[derive(Clone)] pub struct Input { pub a:Vec<u64>,pub b:Vec<u64> }
#[derive(Clone,PartialEq,Eq,Debug)] pub struct Output(pub Vec<u64>);
pub struct Statement {pub input:Input,pub output:Output}
pub struct Witness {tables:HashMap<Slot,Vec<Scalar>>}
pub struct Commitments {root:Commitment,data:Option<ProverData>,identity:Vec<u8>,dag:ProofDagId}
impl Commitments {pub fn dag_id(&self)->ProofDagId{self.dag} pub fn public(&self)->Self{Self{root:self.root.clone(),data:None,identity:self.identity.clone(),dag:self.dag}}}
pub struct Arithmetic {backend:Backend,op:Op,weights:Vec<u64>,identity:Vec<u8>,approved:Option<ProofDagId>,calls:std::cell::Cell<usize>}
fn nodes(op:Op)->(Vec<Box<dyn Relation>>,Slot,Vec<(Slot,Slot)>){
 let (w,a,b,mid,out,sum)=(Slot(0),Slot(1),Slot(2),Slot(3),Slot(4),Slot(5));
 match op {
  Op::Mul=>(vec![Box::new(Mul{out,left:w,right:a}),Box::new(Terminal{slot:w}),Box::new(Terminal{slot:a})],out,vec![]),
  Op::AddMul=>(vec![Box::new(Mul{out,left:mid,right:w}),Box::new(Virtual{out:mid,upstream:sum}),
   Box::new(Add{out:sum,left:a,right:b}),Box::new(Terminal{slot:w}),Box::new(Terminal{slot:a}),Box::new(Terminal{slot:b})],out,vec![(out,sum)])
 }
}
fn configured(op:Op,identity:&[u8],root:Option<&Commitment>)->Result<(Plan,ProofDagId),&'static str>{
 let (n,r,l)=nodes(op);let template=Plan::new(n,r,l)?;let graph=template.proof_graph_layout()?;
 let mut ports=Vec::new();
 for e in graph.edges().filter(|e|e.kind==EdgeKind::Claim){for id in [e.from,e.to]{
  let p=graph.port(id).ok_or("port")?;
  ports.push(NumericPort{node:p.node.0 as u64,port:id.0 as u64,min:0,max:(1i64<<34)-1,total_bits:36,fraction_bits:0,zero_point:0,
   rounding:Rounding::Exact,conversion:Conversion::Identity,
   budget:ErrorBudget{reference:"exact integer execution".into(),metric:"exact".into(),aggregation:"item".into(),
    domain:"public u16 inputs and registered u16 weights".into(),numerator:0,denominator:1,worst_case:true},
   evidence:"public inputs and registered static weights".into()});
 }}
 let mut static_data=identity.to_vec();if let Some(root)=root {static_data.extend(bincode::serialize(root).map_err(|_|"root encoding")?);}
 let spec=CompiledSpec{approved_graph:graph.canonical_topology(),model:vec![match op {Op::Mul=>0,Op::AddMul=>1}],
  relation_versions:template.relation_versions()?,static_commitments:static_data,rules:b"u16;256;exact;no-wrap;wire-v1".to_vec(),ports};
 let id=spec.id().map_err(|_|"numeric spec")?;let (n,r,l)=nodes(op);
 Ok((Plan::new_numeric_experimental(n,r,l,&spec)?,id))
}
fn scalar(v:&[u64])->Vec<Scalar>{v.iter().copied().map(Scalar::new).collect()}
fn valid(v:&[u64])->bool{v.len()==256&&v.iter().all(|&x|x<=u16::MAX as u64)}
impl Arithmetic {
 pub fn new(p:Parameters,op:Op,weights:Vec<u64>)->Result<Self,&'static str>{
  if p.num_variables!=8||!valid(&weights){return Err("weights");}
  let mut h=Sha256::new();h.update(b"v13-arithmetic-u16-v1");h.update([match op{Op::Mul=>0,Op::AddMul=>1}]);
  h.update(p.version.to_le_bytes());h.update((p.security_bits as u64).to_le_bytes());h.update((p.pow_bits as u64).to_le_bytes());
  for v in &weights {h.update(v.to_le_bytes());}
  Ok(Self{backend:Backend::new(p).map_err(|_|"backend")?,op,weights,identity:h.finalize().to_vec(),approved:None,calls:std::cell::Cell::new(0)})
 }
 pub fn new_verifier(p:Parameters,op:Op,weights:Vec<u64>,approved:ProofDagId)->Result<Self,&'static str>{
  let mut model=Self::new(p,op,weights)?;model.approved=Some(approved);Ok(model)
 }
 pub fn calls(&self)->usize{self.calls.get()}
 fn check(&self,input:&Input,c:&Commitments)->Result<(),&'static str>{
  if !valid(&input.a)||(self.op==Op::AddMul&&!valid(&input.b))||(self.op==Op::Mul&&!input.b.is_empty()){return Err("input range");}
  if c.identity!=self.identity||configured(self.op,&c.identity,Some(&c.root))?.1!=c.dag{return Err("configuration");}Ok(())
 }
}
mod commit;
mod inference;
mod prover;
mod verifier;

impl Model for Arithmetic {
 type Input=Input;type Output=Output;type Statement=Statement;type Witness=Witness;
 type Commitments=Commitments;type Proof=composable::Proof;type Error=&'static str;

 fn commit(&self)->Result<Self::Commitments,Self::Error>{self.commit_model()}
 fn request_key(&self,input:&Self::Input,c:&Self::Commitments)->Result<RequestKey,Self::Error>{self.request_key_model(input,c)}
 fn compute(&self,input:&Self::Input,c:&Self::Commitments)->Result<(Self::Output,Self::Witness),Self::Error>{self.compute_model(input,c)}
 fn prove_witness(&self,input:&Self::Input,c:&Self::Commitments,execution:ProvingInput<'_,Self::Output,Self::Witness>)->Result<Self::Proof,Self::Error>{self.prove_witness_model(input,c,execution)}
 fn verify(&self,statement:&Self::Statement,c:&Self::Commitments,proof:&Self::Proof)->Result<(),Self::Error>{self.verify_model(statement,c,proof)}
}

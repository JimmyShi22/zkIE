//! Experimental two-token LN1 Model. Q8 and signed input bounds are fixed.
//! Proofs are composed from 8 graph instances with shared committed inputs,
//! distinct per-row A/B commitments, and verifier-checked range relations.
use std::{collections::{BTreeMap,HashMap},cell::RefCell};
use sha2::{Digest,Sha256};
use zkie_core::pcs::whir::{Backend,Commitment,Parameters,ProverData,Scalar};
use zkie_engine::{Model,ProvingInput,integer_context::RequestKey};
use zkie_graph::{composable as comp,executable::Slot,numeric_bounds::Bound};
use zkie_graph::numeric_contract::{CompiledSpec,ProofDagId,NumericPort,ErrorBudget,Conversion,Rounding};
use zkie_graph::node_config::{FrozenNodeConfigs,NodeConfig,Parameter};
use crate::{Config,compute_row,graph::{self,GraphKind}};
const XN:[&str;6]=["x0","x1","x2","x3","x4","x5"];
const DN:[&str;10]=["x0","x1","x2","x3","x4","x5","a0","a1","b0","b1"];
const GN:[&str;6]=["gamma0","gamma1","gamma2","gamma3","gamma4","gamma5"];
const BN:[&str;6]=["beta0","beta1","beta2","beta3","beta4","beta5"];
const KINDS:[GraphKind;8]=[GraphKind::Mean,GraphKind::Scale,GraphKind::Output(0),GraphKind::Output(1),GraphKind::Output(2),GraphKind::Output(3),GraphKind::Output(4),GraphKind::Output(5)];
fn scalar(x:i64)->Scalar{if x>=0{Scalar::new(x as u64)}else{Scalar::new(0)-Scalar::new(x.unsigned_abs())}}
fn vals(v:&[i64])->Vec<Scalar>{v.iter().copied().map(scalar).collect()}
pub fn q8_config()->Config{Config{fx:8,fg:8,fb:8,fy:8,k:8,epsilon:503,target:1816186,l_min:64}}
pub fn q12_config()->Config{Config{fx:12,fg:12,fb:12,fy:12,k:12,epsilon:128849,target:464943848,l_min:64}}
pub(crate) fn input_width(c:Config)->u8{(c.fx+4) as u8}
pub(crate) fn input_min(c:Config)->i64{-(1i64<<(input_width(c)-1))}
pub(crate) fn b_width(c:Config)->u8{(128-(c.target/c.l_min).leading_zeros()) as u8}
pub(crate) fn floor_config(c:Config)->Result<zkie_core::protocols::constant_floor::Config,&'static str>{
 let scale=1u128.checked_shl(c.k).ok_or("scale")?;
 let input_delta=(1u128<<input_width(c))-1;
 let bmax=(1u128<<b_width(c))-1;
 let first=input_delta.checked_mul(bmax).ok_or("bound")?;
 let z=(first+scale-1)/scale;
 let weight=4096u128.checked_shl(c.fg.checked_sub(8).ok_or("precision")?).ok_or("weight")?;
 let second=z.checked_mul(weight).ok_or("bound")?;
 let maxnum=first.max(second);let maxquot=(maxnum+scale-1)/scale;
 let width=|v:u128|->Result<u8,&'static str>{let w=(129-v.leading_zeros()) as u8;if !(2..=62).contains(&w){Err("width")}else{Ok(w)}};
 let n=width(maxnum)?;let q=width(maxquot)?;
 Ok(zkie_core::protocols::constant_floor::Config{shift:c.k as u8,numerator_min:-(1i64<<(n-1)),numerator_bits:n,quotient_min:-(1i64<<(q-1)),quotient_bits:q})
}
pub(crate) fn output_limit(c:Config)->i64{
 let x=(1i128<<input_width(c))-1; let b=(1i128<<b_width(c))-1;
 let z=(x*b+(1i128<<c.k)-1)>>c.k;
 let weight=4096i128<<(c.fg-8);
 ((z*weight+(1i128<<c.fg)-1)>>c.fg) as i64+weight as i64
}
#[derive(Clone,Debug,PartialEq,Eq)]pub struct Input(pub Vec<Vec<i64>>);
#[derive(Clone,Debug,PartialEq,Eq)]pub struct Output(pub Vec<Vec<i64>>);
pub struct Statement{pub input:Input,pub output:Output}
pub struct Witness{pub a:[i64;2],pub b:[i64;2]}
pub struct Commitments{roots:BTreeMap<String,Commitment>,data:Option<BTreeMap<String,ProverData>>,specs:Vec<CompiledSpec>,dag:ProofDagId}
impl Commitments{pub fn dag_id(&self)->ProofDagId{self.dag}pub fn public(&self)->Self{Self{roots:self.roots.clone(),data:None,specs:self.specs.clone(),dag:self.dag}}}
#[derive(serde::Serialize,serde::Deserialize)] pub struct Ln1Proof{dag:[u8;32],dynamic:BTreeMap<String,Commitment>,ranges:Vec<zkie_graph::range8::Proof>,graphs:Vec<Vec<u8>>}
impl Ln1Proof{
 #[cfg(any(debug_assertions, feature = "research-test-hooks"))] pub fn research_replace_dynamic(&mut self,name:&str,root:Commitment)->Result<(),&'static str>{
  if !self.dynamic.contains_key(name){return Err("root");}self.dynamic.insert(name.into(),root);Ok(())
 }
 #[cfg(any(debug_assertions, feature = "research-test-hooks"))] pub fn research_swap_dynamic(&mut self,a:&str,b:&str)->Result<(),&'static str>{
  let x=self.dynamic.get(a).ok_or("root")?.clone();let y=self.dynamic.get(b).ok_or("root")?.clone();
  self.dynamic.insert(a.into(),y);self.dynamic.insert(b.into(),x);Ok(())
 }
 #[cfg(any(debug_assertions, feature = "research-test-hooks"))] pub fn research_wrong_opening(&mut self,index:usize)->Result<(),&'static str>{
  let bytes=self.graphs.get_mut(index).ok_or("graph")?;let mut p=comp::Proof::from_bytes(bytes)?;
  p.research_replace_terminal_opening()?;*bytes=p.to_bytes()?;Ok(())
 }
 #[cfg(any(debug_assertions, feature = "research-test-hooks"))] pub fn research_omit_item(&mut self,index:usize,item:usize)->Result<(),&'static str>{
  let bytes=self.graphs.get_mut(index).ok_or("graph")?;let mut p=comp::Proof::from_bytes(bytes)?;
  p.research_omit_item(item)?;*bytes=p.to_bytes()?;Ok(())
 }
 #[cfg(any(debug_assertions, feature = "research-test-hooks"))] pub fn research_omit_graph(&mut self)->Result<(),&'static str>{self.graphs.pop().ok_or("graph")?;Ok(())}
 pub fn to_bytes(&self)->Result<Vec<u8>,&'static str>{bincode::serialize(self).map_err(|_|"proof encode")}
 pub fn from_bytes(x:&[u8])->Result<Self,&'static str>{use bincode::Options;bincode::DefaultOptions::new().with_fixint_encoding().with_limit(512*1024*1024).reject_trailing_bytes().deserialize(x).map_err(|_|"proof decode")}
}
#[derive(Clone,Debug)]pub struct Timing{pub graph:String,pub phase:&'static str,pub node:u64,pub nanos:u128}
pub struct LayerNorm{active:RefCell<String>,backend:Backend,params:Parameters,gamma:Vec<i64>,beta:Vec<i64>,config:Config,approved:Option<ProofDagId>,timings:RefCell<Vec<Timing>>}
impl LayerNorm{
 pub fn new(gamma:Vec<i64>,beta:Vec<i64>,params:Parameters)->Result<Self,&'static str>{Self::new_with_config(gamma,beta,params,q8_config())}
 pub fn new_with_config(gamma:Vec<i64>,beta:Vec<i64>,params:Parameters,config:Config)->Result<Self,&'static str>{
  if config!=q8_config()&&config!=q12_config(){return Err("unsupported LN1 configuration");}
  let w=4096i64<<(config.fg-8);
  if gamma.len()!=768||beta.len()!=768||gamma.iter().chain(&beta).any(|x|!(-w..=w).contains(x)){return Err("weights");}
  if params.num_variables!=8{return Err("backend shape");}
  Ok(Self{active:RefCell::new("model".into()),backend:Backend::new(params).map_err(|_|"backend")?,params,gamma,beta,config,approved:None,timings:RefCell::new(Vec::new())})
 }
 pub fn new_verifier(gamma:Vec<i64>,beta:Vec<i64>,params:Parameters,approved:ProofDagId)->Result<Self,&'static str>{Self::new_verifier_with_config(gamma,beta,params,approved,q8_config())}
 pub fn new_verifier_with_config(gamma:Vec<i64>,beta:Vec<i64>,params:Parameters,approved:ProofDagId,config:Config)->Result<Self,&'static str>{let mut s=Self::new_with_config(gamma,beta,params,config)?;s.approved=Some(approved);Ok(s)}
 pub fn timings(&self)->Vec<Timing>{self.timings.borrow().clone()}
 fn record(&self,t:zkie_engine::timing::NodeTiming){self.timings.borrow_mut().push(Timing{graph:self.active.borrow().clone(),phase:t.phase,node:t.node,nanos:t.nanos});}
 fn input_ok(&self,input:&Input)->Result<(),&'static str>{let lo=input_min(self.config);let hi=-lo-1;if input.0.len()!=2||input.0.iter().any(|r|r.len()!=768||r.iter().any(|x|!(lo..=hi).contains(x))){Err("input domain")}else{Ok(())}}
 fn static_values(&self)->BTreeMap<String,Vec<i64>>{
  let mut m=BTreeMap::new();for (name,value) in [("count",768),("epsilon",self.config.epsilon as i64),("one",1),("lmin",self.config.l_min as i64),("target",self.config.target as i64),("scale",1i64<<self.config.k)]{m.insert(name.into(),vec![value;256]);}
  m.insert("mask0".into(),(0..256).map(|j|i64::from(j<128)).collect());m.insert("mask1".into(),(0..256).map(|j|i64::from(j>=128)).collect());
  for i in 0..6{m.insert(GN[i].into(),(0..256).map(|j|self.gamma[i*128+j%128]).collect());m.insert(BN[i].into(),(0..256).map(|j|self.beta[i*128+j%128]).collect());}m
 }
 fn key_for(kind:GraphKind,name:&str)->String{match (kind,name){(GraphKind::Output(i),"gamma")=>GN[i].into(),(GraphKind::Output(i),"beta")=>BN[i].into(),_=>name.into()}}
 fn spec(&self,kind:GraphKind,roots:&BTreeMap<String,Commitment>,values:&BTreeMap<String,Vec<i64>>)->Result<CompiledSpec,&'static str>{
  let built=graph::build_for_config(kind,None,self.config)?;let mut bounds=HashMap::<Slot,Bound>::new();
  for (name,slot) in &built.slots{
   let bound=if name.starts_with('x')||*name=="a0"||*name=="a1"{Bound{lo:input_min(self.config) as i128,hi:(-input_min(self.config)-1) as i128,frac:self.config.fx as u8}}
   else if *name=="b0"||*name=="b1"{Bound{lo:0,hi:((1i64<<b_width(self.config))-1) as i128,frac:self.config.fb as u8}}
   else {let v=values.get(&Self::key_for(kind,name)).ok_or("static metadata")?;
    let frac=match *name{"mask0"|"mask1"|"count"=>0,"epsilon"=>2*self.config.fx,"target"=>self.config.fx+self.config.fb,"scale"=>self.config.k,"gamma"=>self.config.fg,"beta"=>self.config.fy,_=>self.config.fx} as u8;
    Bound{lo:*v.iter().min().ok_or("empty")? as i128,hi:*v.iter().max().ok_or("empty")? as i128,frac}
   };bounds.insert(*slot,bound);
  }
  for (out,ins,_) in built.plan.numeric_nodes()?{if ins.is_empty(){if !bounds.contains_key(&out){return Err("terminal metadata");}continue;}
   let b=ins.iter().map(|s|bounds.get(s).copied().ok_or("bound")).collect::<Result<Vec<_>,_>>()?;
   bounds.insert(out,built.plan.infer_numeric_bound(out,&b)?);
  }
  let fixed=|b:Bound|Parameter::Fixed{total_bits:62,fraction_bits:b.frac,min:b.lo as i64,max:b.hi as i64,rounding:Rounding::Exact};
  let mut ns=Vec::new();for(slot,ins,version)in built.plan.numeric_nodes()?{
   let mut ps=vec![("output".to_string(),fixed(*bounds.get(&slot).ok_or("bound")?))];
   for(i,s)in ins.iter().enumerate(){ps.push((format!("input-{i}"),fixed(*bounds.get(s).ok_or("bound")?)));}
   if slot==built.root{
    let c=self.config;for (name,value) in [
     ("ln1.fx",c.fx as u64),("ln1.fg",c.fg as u64),("ln1.fb",c.fb as u64),("ln1.fy",c.fy as u64),("ln1.k",c.k as u64),
     ("ln1.epsilon",c.epsilon as u64),("ln1.target",c.target as u64),("ln1.l_min",c.l_min as u64)
    ]{ps.push((name.to_string(),Parameter::Unsigned(value)));}
   }
   ns.push(NodeConfig{instance:slot.0 as u64,relation:String::from_utf8(version.to_vec()).map_err(|_|"version")?,parameters:ps});
  }
  let node_configs=FrozenNodeConfigs::compile(ns).map_err(|_|"configs")?;
  let mut ports=Vec::new();for(node,port,slot)in built.plan.numeric_port_slots()?{let b=*bounds.get(&slot).ok_or("port bound")?;
   ports.push(NumericPort{node,port,min:b.lo as i64,max:b.hi as i64,total_bits:62,fraction_bits:b.frac,zero_point:0,rounding:Rounding::Exact,conversion:Conversion::Identity,
    budget:ErrorBudget{reference:"native FP32 quality".into(),metric:"absolute".into(),aggregation:"item".into(),domain:format!("bounded Q{} LN1",self.config.fx),numerator:1,denominator:1,worst_case:false},evidence:"static bounds and authenticated runtime inputs".into()});}
  let mut static_commitments=Vec::new();let mut names:Vec<_>=built.slots.keys().filter(|name|values.contains_key(&Self::key_for(kind,name))).copied().collect();names.sort();
  for name in names{let key=Self::key_for(kind,name);let r=roots.get(&key).ok_or("static root")?;let bytes=bincode::serialize(r).map_err(|_|"root")?;static_commitments.extend((name.len() as u64).to_le_bytes());static_commitments.extend(name.as_bytes());static_commitments.extend((bytes.len() as u64).to_le_bytes());static_commitments.extend(bytes);}
  let mut model=b"gpt2-124m-ln1-two-token-configurable-v2".to_vec();model.extend(self.params.version.to_le_bytes());model.extend((self.params.num_variables as u64).to_le_bytes());model.extend((self.params.security_bits as u64).to_le_bytes());model.extend((self.params.pow_bits as u64).to_le_bytes());
  let c=self.config;
  let rules=format!("kind={kind:?};N=768;fx={};fg={};fb={};fy={};K={};E={};T={};Lmin={};floor;input-width={};B-width={};output-limit={};range-v1;shared-roots-v1",c.fx,c.fg,c.fb,c.fy,c.k,c.epsilon,c.target,c.l_min,input_width(c),b_width(c),output_limit(c)).into_bytes();
  Ok(CompiledSpec{approved_graph:built.plan.topology_bytes()?,model,relation_versions:built.plan.relation_versions()?,static_commitments,rules,node_configs,ports})
 }
 fn dag(specs:&[CompiledSpec])->Result<ProofDagId,&'static str>{let mut h=Sha256::new();h.update(b"gpt2-124m-ln1-composed-v1");for s in specs{h.update(s.id().map_err(|_|"spec")?.0);}Ok(ProofDagId(h.finalize().into()))}
 fn packed(input:&Input)->BTreeMap<String,Vec<i64>>{let mut m=BTreeMap::new();for i in 0..6{m.insert(XN[i].into(),(0..256).map(|j|input.0[j/128][i*128+j%128]).collect());}m}
 fn graph_values(&self,kind:GraphKind,dynamic:&BTreeMap<String,Vec<i64>>,static_values:&BTreeMap<String,Vec<i64>>,slots:&HashMap<&'static str,Slot>)->Result<HashMap<Slot,Vec<Scalar>>,&'static str>{
  slots.iter().map(|(name,slot)|{let key=Self::key_for(kind,name);let v=dynamic.get(&key).or_else(||static_values.get(&key)).ok_or("table")?;Ok((*slot,vals(v)))}).collect()
 }
 fn run_graph(&self,kind:GraphKind,spec:&CompiledSpec,dynamic:&BTreeMap<String,Vec<i64>>)->Result<(graph::Built,HashMap<Slot,Vec<Scalar>>),&'static str>{
  self.active.replace(format!("{kind:?}"));let built=graph::build_for_config(kind,Some(spec),self.config)?;let entries=self.graph_values(kind,dynamic,&self.static_values(),&built.slots)?;
  let inputs:Vec<_>=entries.iter().map(|(s,v)|(*s,v.as_slice())).collect();
  let tables=built.plan.compute_from_terminals(&inputs,|p,s,phase|self.drive(p,s,phase))?;Ok((built,tables))
 }
 fn drive<C>(&self,p:&zkie_graph::executable::Program<C,&'static str>,s:&mut C,phase:zkie_graph::executable::Phase)->Result<(),&'static str>{
  zkie_engine::scheduler::execute(&zkie_engine::scheduler::Sequential,p,phase,s,Some(&mut |event|self.record(event))).map_err(|_|"graph traversal")
 }
 fn check(&self,c:&Commitments)->Result<(),&'static str>{
  if c.specs.len()!=8||Self::dag(&c.specs)?!=c.dag{return Err("identity");}
  let values=self.static_values();let mut roots=BTreeMap::new();
  for(name,v)in &values{let(r,_)=self.backend.commit(&vals(v),&mut self.backend.context()).map_err(|_|"static root")?;roots.insert(name.clone(),r);}
  if roots!=c.roots{return Err("static roots");}
  for (i,kind) in KINDS.iter().copied().enumerate(){if self.spec(kind,&roots,&values)?!=c.specs[i]{return Err("static spec");}}
  Ok(())
 }
}
fn dynamic_values(input:&Input,w:&Witness)->BTreeMap<String,Vec<i64>>{
 let mut m=LayerNorm::packed(input);
 for(name,value)in [("a0",w.a[0]),("a1",w.a[1]),("b0",w.b[0]),("b1",w.b[1])]{m.insert(name.into(),vec![value;256]);}m
}
fn root_map(kind:GraphKind,slots:&HashMap<&'static str,Slot>,dynamic:&BTreeMap<String,Commitment>,statics:&BTreeMap<String,Commitment>)->Result<HashMap<Slot,Commitment>,&'static str>{
 slots.iter().map(|(name,slot)|{let key=LayerNorm::key_for(kind,name);let r=dynamic.get(&key).or_else(||statics.get(&key)).ok_or("root")?;Ok((*slot,r.clone()))}).collect()
}
fn packed_output(out:&Output,kind:GraphKind,config:Config)->Result<Vec<Scalar>,&'static str>{
 let limit=output_limit(config);if out.0.len()!=2||out.0.iter().any(|r|r.len()!=768||r.iter().any(|x|!(-limit..=limit).contains(x))){return Err("output shape or domain");}
 Ok(match kind{GraphKind::Mean|GraphKind::Scale=>vec![scalar(0);256],GraphKind::Output(i)=>(0..256).map(|j|scalar(out.0[j/128][i*128+j%128])).collect()})
}
fn range_config(name:&str,c:Config)->(i64,u8){if name.starts_with('b'){(0,b_width(c))}else{(input_min(c),input_width(c))}}
impl Model for LayerNorm{
 type Input=Input;type Statement=Statement;type Output=Output;type Witness=Witness;type Commitments=Commitments;type Proof=Ln1Proof;type Error=&'static str;
 fn commit(&self)->Result<Commitments,Self::Error>{
  let mut roots=BTreeMap::new();let mut data=BTreeMap::new();let values=self.static_values();
  for(name,v)in &values{
   let(result,timing)=zkie_engine::timing::measure_node("commit",roots.len() as u64,||self.backend.commit(&vals(v),&mut self.backend.context()));
   let(r,d)=result.map_err(|_|"static commit")?;self.record(timing);roots.insert(name.clone(),r);data.insert(name.clone(),d);
  }
  let specs=KINDS.iter().copied().map(|k|self.spec(k,&roots,&values)).collect::<Result<Vec<_>,_>>()?;
  let dag=Self::dag(&specs)?;for(i,kind)in KINDS.iter().copied().enumerate(){graph::build_for_config(kind,Some(&specs[i]),self.config)?.plan.prepare_compute()?;}
  Ok(Commitments{roots,data:Some(data),specs,dag})
 }
 fn request_key(&self,input:&Input,c:&Commitments)->Result<RequestKey,Self::Error>{
  self.input_ok(input)?;self.check(c)?;let mut bytes=Vec::new();for row in &input.0{for x in row{bytes.extend(x.to_le_bytes());}}
  let static_commitments=bincode::serialize(&c.roots).map_err(|_|"roots")?;
  Ok(RequestKey{dag:c.dag,static_commitments,input:bytes,parameters:Vec::new(),randomness:Vec::new(),segment_state:Vec::new()})
 }
 fn compute(&self,input:&Input,c:&Commitments)->Result<(Output,Witness),Self::Error>{
  self.input_ok(input)?;self.check(c)?;let gamma:Vec<i128>=self.gamma.iter().map(|&v|v as i128).collect();let beta:Vec<i128>=self.beta.iter().map(|&v|v as i128).collect();
  let mut a=[0;2];let mut b=[0;2];let mut expected=Vec::new();
  for (i,row) in input.0.iter().enumerate(){let x:Vec<i128>=row.iter().map(|&v|v as i128).collect();let result=compute_row(&x,&gamma,&beta,self.config)?;a[i]=i64::try_from(result.a).map_err(|_|"mean")?;b[i]=i64::try_from(result.b).map_err(|_|"scale")?;expected.push(result.y.iter().map(|&v|i64::try_from(v).map_err(|_|"output")).collect::<Result<Vec<_>,_>>()?);}
  let w=Witness{a,b};let dynamic=dynamic_values(input,&w);let mut out=vec![vec![0i64;768];2];
  for (i,kind)in KINDS.iter().copied().enumerate(){let(built,tables)=self.run_graph(kind,&c.specs[i],&dynamic)?;let y=tables.get(&built.root).ok_or("root")?;
   match kind{GraphKind::Mean|GraphKind::Scale=>if y.iter().any(|x|*x!=scalar(0)){return Err("integer constraint");},
    GraphKind::Output(k)=>for j in 0..256{let expected_value=expected[j/128][k*128+j%128];if y[j]!=scalar(expected_value){return Err("integer output");}out[j/128][k*128+j%128]=expected_value;}}
  }
  Ok((Output(out),w))
 }
 fn prove_witness(&self,input:&Input,c:&Commitments,execution:ProvingInput<'_,Output,Witness>)->Result<Ln1Proof,Self::Error>{
  self.check(c)?;let(output,witness)=execution.values();let dynamic=dynamic_values(input,witness);
  let mut roots=BTreeMap::new();let mut data=BTreeMap::new();
  for name in DN{let(r,d)=self.backend.commit(&vals(dynamic.get(name).ok_or("dynamic")?),&mut self.backend.context()).map_err(|_|"dynamic commit")?;roots.insert(name.to_string(),r);data.insert(name.to_string(),d);}
  self.active.replace("range".into());let mut ranges=Vec::new();
  for (i,name) in DN.into_iter().enumerate(){let(min,width)=range_config(name,self.config);
   let(r,t)=zkie_engine::timing::measure_node("prove",i as u64,||zkie_graph::range8::prove(&self.backend,&roots[name],data[name].clone(),&dynamic[name],min,width));self.record(t);ranges.push(r?);
  }
  let static_data=c.data.as_ref().ok_or("static opening data")?;let mut proofs=Vec::new();
  for(i,kind)in KINDS.iter().copied().enumerate(){
   let(built,tables)=self.run_graph(kind,&c.specs[i],&dynamic)?;let expected=packed_output(output,kind,self.config)?;
   if tables.get(&built.root)!=Some(&expected){return Err("graph output");}
   let graph_roots=root_map(kind,&built.slots,&roots,&c.roots)?;
   let mut openings=HashMap::new();for(name,slot)in &built.slots{let key=Self::key_for(kind,name);let d=data.get(&key).or_else(||static_data.get(&key)).ok_or("opening")?;openings.insert(*slot,d.clone());}
   let w=comp::Witness{tables:tables.iter().map(|(s,v)|(*s,v.as_slice())).collect(),openings};
   self.active.replace(format!("{kind:?}"));let proof=built.plan.prove(&self.backend,&graph_roots,w,&expected,|p,s,phase|self.drive(p,s,phase))?;proofs.push(proof.to_bytes()?);
  }
  Ok(Ln1Proof{dag:c.dag.0,dynamic:roots,ranges,graphs:proofs})
 }
 fn verify(&self,statement:&Statement,c:&Commitments,p:&Ln1Proof)->Result<(),Self::Error>{
  self.input_ok(&statement.input)?;self.check(c)?;
  if self.approved!=Some(c.dag)||p.dag!=c.dag.0||p.graphs.len()!=8||p.ranges.len()!=DN.len()||p.dynamic.len()!=DN.len(){return Err("proof identity");}
  for(name,v)in Self::packed(&statement.input){let(r,_)=self.backend.commit(&vals(&v),&mut self.backend.context()).map_err(|_|"input commitment")?;if p.dynamic.get(&name)!=Some(&r){return Err("input root");}}
  self.active.replace("range".into());
  for(i,(name,range))in DN.into_iter().zip(&p.ranges).enumerate(){let(min,width)=range_config(name,self.config);
   let(r,t)=zkie_engine::timing::measure_node("verify",i as u64,||zkie_graph::range8::verify(&self.backend,p.dynamic.get(name).ok_or("dynamic root")?,min,width,range));self.record(t);r?;
  }
  for(i,kind)in KINDS.iter().copied().enumerate(){let built=graph::build_for_config(kind,Some(&c.specs[i]),self.config)?;
   let roots=root_map(kind,&built.slots,&p.dynamic,&c.roots)?;let output=packed_output(&statement.output,kind,self.config)?;
   let proof=comp::Proof::from_bytes(&p.graphs[i])?;
   self.active.replace(format!("{kind:?}"));built.plan.verify(&self.backend,&roots,&output,&proof,|p,s,phase|self.drive(p,s,phase))?;
  }Ok(())
 }
}

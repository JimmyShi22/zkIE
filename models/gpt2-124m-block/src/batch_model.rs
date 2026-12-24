//! Batched real GPT-2 LN1; each 256-lane polynomial spans the whole token batch.
use std::{collections::{BTreeMap,HashMap},cell::RefCell};
use sha2::{Digest,Sha256};
use zkie_core::pcs::whir::{Backend,Commitment,Parameters,ProverData,Scalar};
use zkie_engine::{Model,ProvingInput,integer_context::RequestKey};
use zkie_graph::{composable as comp,executable::Slot,numeric_bounds::Bound};
use zkie_graph::numeric_contract::{CompiledSpec,ProofDagId,NumericPort,ErrorBudget,Conversion,Rounding};
use zkie_graph::node_config::{FrozenNodeConfigs,NodeConfig,Parameter};
use crate::{Config,compute_row,batch_graph::{self,Layout,Kind},model::{q8_config,q12_config,input_width,input_min,b_width,output_limit}};
fn scalar(x:i64)->Scalar{if x>=0{Scalar::new(x as u64)}else{Scalar::new(0)-Scalar::new(x.unsigned_abs())}}
fn vals(v:&[i64])->Vec<Scalar>{v.iter().copied().map(scalar).collect()}
#[derive(Clone,Debug,PartialEq,Eq)]pub struct Input(pub Vec<Vec<i64>>);
#[derive(Clone,Debug,PartialEq,Eq)]pub struct Output(pub Vec<Vec<i64>>);
pub struct Statement{pub input:Input,pub output:Output}
pub struct Witness{pub a:Vec<i64>,pub b:Vec<i64>,tables:Vec<HashMap<Slot,Vec<Scalar>>>}
pub struct Commitments{roots:BTreeMap<String,Commitment>,data:Option<BTreeMap<String,ProverData>>,specs:Vec<CompiledSpec>,dag:ProofDagId}
impl Commitments{pub fn dag_id(&self)->ProofDagId{self.dag} pub fn public(&self)->Self{Self{roots:self.roots.clone(),data:None,specs:self.specs.clone(),dag:self.dag}}}
#[derive(serde::Serialize,serde::Deserialize)]pub struct Proof{dag:[u8;32],dynamic:BTreeMap<String,Commitment>,ranges:Vec<zkie_graph::range8::Proof>,graphs:Vec<Vec<u8>>}
impl Proof {
 pub fn to_bytes(&self)->Result<Vec<u8>,&'static str>{bincode::serialize(self).map_err(|_|"proof encode")}
 pub fn from_bytes(bytes:&[u8])->Result<Self,&'static str>{use bincode::Options;bincode::DefaultOptions::new().with_fixint_encoding().with_limit(8*1024*1024*1024).reject_trailing_bytes().deserialize(bytes).map_err(|_|"proof decode")}
 #[cfg(any(debug_assertions,feature="research-test-hooks"))] pub fn omit_graph(&mut self)->Result<(),&'static str>{self.graphs.pop().ok_or("graph")?;Ok(())}
 #[cfg(any(debug_assertions,feature="research-test-hooks"))] pub fn replace_dynamic(&mut self,name:&str,root:Commitment)->Result<(),&'static str>{if !self.dynamic.contains_key(name){return Err("root");}self.dynamic.insert(name.into(),root);Ok(())}
 #[cfg(any(debug_assertions,feature="research-test-hooks"))] pub fn omit_item(&mut self,index:usize,item:usize)->Result<(),&'static str>{let bytes=self.graphs.get_mut(index).ok_or("graph")?;let mut p=comp::Proof::from_bytes(bytes)?;p.research_omit_item(item)?;*bytes=p.to_bytes()?;Ok(())}
 #[cfg(any(debug_assertions,feature="research-test-hooks"))] pub fn wrong_opening(&mut self,index:usize)->Result<(),&'static str>{let bytes=self.graphs.get_mut(index).ok_or("graph")?;let mut p=comp::Proof::from_bytes(bytes)?;p.research_replace_terminal_opening()?;*bytes=p.to_bytes()?;Ok(())}
}
#[derive(Clone,Debug)]pub struct Timing{pub graph:String,pub phase:&'static str,pub node:u64,pub nanos:u128}
pub struct LayerNorm{active:RefCell<String>,backend:Backend,params:Parameters,gamma:Vec<i64>,beta:Vec<i64>,config:Config,layout:Layout,approved:Option<ProofDagId>,timings:RefCell<Vec<Timing>>}
impl LayerNorm {
 pub fn new(gamma:Vec<i64>,beta:Vec<i64>,params:Parameters,config:Config,tokens:usize)->Result<Self,&'static str>{
  if config!=q8_config()&&config!=q12_config(){return Err("unsupported precision");}
  let w=4096i64<<(config.fg-8);if gamma.len()!=768||beta.len()!=768||gamma.iter().chain(&beta).any(|x|!(-w..=w).contains(x)){return Err("weights");}
  let layout=Layout::new(tokens)?;if (1usize.checked_shl(params.num_variables as u32))!=Some(layout.lanes){return Err("backend shape");}
  Ok(Self{active:RefCell::new("model".into()),backend:Backend::new(params).map_err(|_|"backend")?,params,gamma,beta,config,layout,approved:None,timings:RefCell::new(Vec::new())})
 }
 pub fn verifier(gamma:Vec<i64>,beta:Vec<i64>,params:Parameters,config:Config,tokens:usize,approved:ProofDagId)->Result<Self,&'static str>{
  let mut m=Self::new(gamma,beta,params,config,tokens)?;m.approved=Some(approved);Ok(m)
 }
 pub fn timings(&self)->Vec<Timing>{self.timings.borrow().clone()}
 fn record(&self,t:zkie_engine::timing::NodeTiming){self.timings.borrow_mut().push(Timing{graph:self.active.borrow().clone(),phase:t.phase,node:t.node,nanos:t.nanos});}
 fn kinds(&self)->Vec<Kind>{let mut v=vec![Kind::Mean,Kind::Scale];v.extend((0..self.layout.chunks).map(Kind::Output));v}
 fn names(&self)->Vec<String>{let mut v:Vec<_>=(0..self.layout.chunks).map(|i|format!("x{i}")).collect();v.extend(["a".into(),"b".into()]);v}
 fn input_ok(&self,input:&Input)->Result<(),&'static str>{let lo=input_min(self.config);let hi=-lo-1;if input.0.len()!=self.layout.tokens||input.0.iter().any(|r|r.len()!=768||r.iter().any(|x|!(lo..=hi).contains(x))){Err("input domain")}else{Ok(())}}
 fn static_values(&self)->BTreeMap<String,Vec<i64>>{
  let mut m=BTreeMap::new();for(name,value)in[("count",768),("epsilon",self.config.epsilon as i64),("one",1),("lmin",self.config.l_min as i64),("target",self.config.target as i64)]{m.insert(name.into(),vec![value;self.layout.lanes]);}
  let f=self.layout.features_per_chunk;
  for i in 0..self.layout.chunks{m.insert(format!("gamma{i}"),(0..self.layout.lanes).map(|j|self.gamma[i*f+j%f]).collect());m.insert(format!("beta{i}"),(0..self.layout.lanes).map(|j|self.beta[i*f+j%f]).collect());}m
 }
 fn spec(&self,kind:Kind,roots:&BTreeMap<String,Commitment>,values:&BTreeMap<String,Vec<i64>>)->Result<CompiledSpec,&'static str>{
  let built=batch_graph::build(self.layout,kind,self.config,None)?;let mut bounds=HashMap::<Slot,Bound>::new();
  for(name,slot)in &built.slots{
   let bound=if name.starts_with('x')||name=="a"{Bound{lo:input_min(self.config) as i128,hi:(-input_min(self.config)-1) as i128,frac:self.config.fx as u8}}
   else if name=="b"{Bound{lo:0,hi:((1i64<<b_width(self.config))-1) as i128,frac:self.config.fb as u8}}
   else{let v=values.get(name).ok_or("static metadata")?;let frac=if name=="count"{0}else if name=="epsilon"{2*self.config.fx}else if name=="target"{self.config.fx+self.config.fb}else if name.starts_with("gamma"){self.config.fg}else if name.starts_with("beta"){self.config.fy}else{self.config.fx} as u8;
    Bound{lo:*v.iter().min().ok_or("empty")? as i128,hi:*v.iter().max().ok_or("empty")? as i128,frac}};
   bounds.insert(*slot,bound);
  }
  for(out,ins,_)in built.plan.numeric_nodes()?{if ins.is_empty(){if !bounds.contains_key(&out){return Err("terminal metadata");}continue;}let b=ins.iter().map(|s|bounds.get(s).copied().ok_or("bound")).collect::<Result<Vec<_>,_>>()?;bounds.insert(out,built.plan.infer_numeric_bound(out,&b)?);}
  let fixed=|b:Bound|Parameter::Fixed{total_bits:62,fraction_bits:b.frac,min:b.lo as i64,max:b.hi as i64,rounding:Rounding::Exact};
  let mut ns=Vec::new();for(slot,ins,version)in built.plan.numeric_nodes()?{
   let mut ps=vec![("output".to_string(),fixed(*bounds.get(&slot).ok_or("bound")?))];for(i,s)in ins.iter().enumerate(){ps.push((format!("input-{i}"),fixed(*bounds.get(s).ok_or("bound")?)));}
   if slot==built.root{let c=self.config;for(name,value)in[("tokens",self.layout.tokens as u64),("features",self.layout.features_per_chunk as u64),("fx",c.fx as u64),("fg",c.fg as u64),("fb",c.fb as u64),("fy",c.fy as u64),("k",c.k as u64),("epsilon",c.epsilon as u64),("target",c.target as u64),("lmin",c.l_min as u64)]{ps.push((name.into(),Parameter::Unsigned(value)));}}
   ns.push(NodeConfig{instance:slot.0 as u64,relation:String::from_utf8(version.to_vec()).map_err(|_|"version")?,parameters:ps});
  }
  let node_configs=FrozenNodeConfigs::compile(ns).map_err(|_|"configs")?;
  let mut ports=Vec::new();for(node,port,slot)in built.plan.numeric_port_slots()?{let b=*bounds.get(&slot).ok_or("port")?;ports.push(NumericPort{node,port,min:b.lo as i64,max:b.hi as i64,total_bits:62,fraction_bits:b.frac,zero_point:0,rounding:Rounding::Exact,conversion:Conversion::Identity,budget:ErrorBudget{reference:"native FP32 quality".into(),metric:"absolute".into(),aggregation:"item".into(),domain:format!("bounded Q{} LN1",self.config.fx),numerator:1,denominator:1,worst_case:false},evidence:"static bounds and authenticated runtime inputs".into()});}
  let mut static_commitments=Vec::new();for name in built.slots.keys().filter(|name|values.contains_key(*name)){let r=roots.get(name).ok_or("static root")?;let bytes=bincode::serialize(r).map_err(|_|"root")?;static_commitments.extend((name.len() as u64).to_le_bytes());static_commitments.extend(name.as_bytes());static_commitments.extend((bytes.len() as u64).to_le_bytes());static_commitments.extend(bytes);}
  let mut model=b"gpt2-ln1-token-batch-v1".to_vec();for n in [self.params.version as u64,self.params.num_variables as u64,self.params.security_bits as u64,self.params.pow_bits as u64,self.layout.tokens as u64]{model.extend(n.to_le_bytes());}
  let c=self.config;let rules=format!("kind={kind:?};tokens={};features={};N=768;fx={};fg={};fb={};fy={};k={};E={};T={};Lmin={};input-width={};B-width={};output-limit={};floor;vector-roots-v1",self.layout.tokens,self.layout.features_per_chunk,c.fx,c.fg,c.fb,c.fy,c.k,c.epsilon,c.target,c.l_min,input_width(c),b_width(c),output_limit(c)).into_bytes();
  Ok(CompiledSpec{approved_graph:built.plan.topology_bytes()?,model,relation_versions:built.plan.relation_versions()?,static_commitments,rules,node_configs,ports})
 }
 fn dag(specs:&[CompiledSpec])->Result<ProofDagId,&'static str>{let mut h=Sha256::new();h.update(b"gpt2-ln1-batched-composed-v1");for s in specs{h.update(s.id().map_err(|_|"spec")?.0);}Ok(ProofDagId(h.finalize().into()))}
 fn packed(&self,input:&Input)->BTreeMap<String,Vec<i64>>{let mut m=BTreeMap::new();let f=self.layout.features_per_chunk;for i in 0..self.layout.chunks{m.insert(format!("x{i}"),(0..self.layout.lanes).map(|j|input.0[j/f][i*f+j%f]).collect());}m}
 fn dynamic_values(&self,input:&Input,w:&Witness)->BTreeMap<String,Vec<i64>>{let mut m=self.packed(input);let f=self.layout.features_per_chunk;for(name,v)in[("a",&w.a),("b",&w.b)]{m.insert(name.into(),(0..self.layout.lanes).map(|j|if j%f==0{v[j/f]}else{0}).collect());}m}
 fn graph_values(&self,built:&batch_graph::Built,dynamic:&BTreeMap<String,Vec<i64>>,statics:&BTreeMap<String,Vec<i64>>)->Result<HashMap<Slot,Vec<Scalar>>,&'static str>{built.slots.iter().map(|(name,slot)|Ok((*slot,vals(dynamic.get(name).or_else(||statics.get(name)).ok_or("table")?)))).collect()}
 fn run_graph(&self,kind:Kind,spec:&CompiledSpec,dynamic:&BTreeMap<String,Vec<i64>>)->Result<(batch_graph::Built,HashMap<Slot,Vec<Scalar>>),&'static str>{
  self.active.replace(format!("{kind:?}"));let built=batch_graph::build(self.layout,kind,self.config,Some(spec))?;let entries=self.graph_values(&built,dynamic,&self.static_values())?;
  let inputs:Vec<_>=entries.iter().map(|(s,v)|(*s,v.as_slice())).collect();let tables=built.plan.compute_from_terminals(&inputs,|p,s,phase|self.drive(p,s,phase))?;Ok((built,tables))
 }
 fn drive<C>(&self,p:&zkie_graph::executable::Program<C,&'static str>,s:&mut C,phase:zkie_graph::executable::Phase)->Result<(),&'static str>{zkie_engine::scheduler::execute(&zkie_engine::scheduler::Sequential,p,phase,s,Some(&mut|event|self.record(event))).map_err(|_|"graph traversal")}
 fn check(&self,c:&Commitments)->Result<(),&'static str>{
  let kinds=self.kinds();if c.specs.len()!=kinds.len()||Self::dag(&c.specs)?!=c.dag{return Err("identity");}
  let values=self.static_values();let mut roots=BTreeMap::new();for(name,v)in &values{let(r,_)=self.backend.commit(&vals(v),&mut self.backend.context()).map_err(|_|"static root")?;roots.insert(name.clone(),r);}if roots!=c.roots{return Err("static roots");}
  for(i,kind)in kinds.into_iter().enumerate(){if self.spec(kind,&roots,&values)?!=c.specs[i]{return Err("static spec");}}Ok(())
 }
 fn packed_output(&self,out:&Output,kind:Kind)->Result<Vec<Scalar>,&'static str>{let limit=output_limit(self.config);if out.0.len()!=self.layout.tokens||out.0.iter().any(|r|r.len()!=768||r.iter().any(|x|!(-limit..=limit).contains(x))){return Err("output domain");}
  let f=self.layout.features_per_chunk;Ok(match kind{Kind::Mean|Kind::Scale=>vec![scalar(0);self.layout.lanes],Kind::Output(i)=>(0..self.layout.lanes).map(|j|scalar(out.0[j/f][i*f+j%f])).collect()})
 }
 fn range_config(&self,name:&str)->(i64,u8){if name=="b"{(0,b_width(self.config))}else{(input_min(self.config),input_width(self.config))}}
}
fn root_map(slots:&BTreeMap<String,Slot>,dynamic:&BTreeMap<String,Commitment>,statics:&BTreeMap<String,Commitment>)->Result<HashMap<Slot,Commitment>,&'static str>{slots.iter().map(|(name,slot)|Ok((*slot,dynamic.get(name).or_else(||statics.get(name)).ok_or("root")?.clone()))).collect()}
impl Model for LayerNorm{
 type Input=Input;type Statement=Statement;type Output=Output;type Witness=Witness;type Commitments=Commitments;type Proof=Proof;type Error=&'static str;
 fn commit(&self)->Result<Commitments,Self::Error>{
  let mut roots=BTreeMap::new();let mut data=BTreeMap::new();let values=self.static_values();for(name,v)in &values{let(result,timing)=zkie_engine::timing::measure_node("commit",roots.len() as u64,||self.backend.commit(&vals(v),&mut self.backend.context()));let(r,d)=result.map_err(|_|"static commit")?;self.record(timing);roots.insert(name.clone(),r);data.insert(name.clone(),d);}
  let specs=self.kinds().into_iter().map(|k|self.spec(k,&roots,&values)).collect::<Result<Vec<_>,_>>()?;let dag=Self::dag(&specs)?;
  for(i,kind)in self.kinds().into_iter().enumerate(){batch_graph::build(self.layout,kind,self.config,Some(&specs[i]))?.plan.prepare_compute()?;}
  Ok(Commitments{roots,data:Some(data),specs,dag})
 }
 fn request_key(&self,input:&Input,c:&Commitments)->Result<RequestKey,Self::Error>{self.input_ok(input)?;self.check(c)?;let mut bytes=Vec::new();for row in &input.0{for x in row{bytes.extend(x.to_le_bytes());}}Ok(RequestKey{dag:c.dag,static_commitments:bincode::serialize(&c.roots).map_err(|_|"roots")?,input:bytes,parameters:Vec::new(),randomness:Vec::new(),segment_state:Vec::new()})}
 fn compute(&self,input:&Input,c:&Commitments)->Result<(Output,Witness),Self::Error>{
  self.input_ok(input)?;self.check(c)?;let gamma:Vec<i128>=self.gamma.iter().map(|&v|v as i128).collect();let beta:Vec<i128>=self.beta.iter().map(|&v|v as i128).collect();let(mut a,mut b,mut expected)=(Vec::new(),Vec::new(),Vec::new());
  for row in &input.0{let x:Vec<i128>=row.iter().map(|&v|v as i128).collect();let r=compute_row(&x,&gamma,&beta,self.config)?;a.push(i64::try_from(r.a).map_err(|_|"mean")?);b.push(i64::try_from(r.b).map_err(|_|"scale")?);expected.push(r.y.iter().map(|&v|i64::try_from(v).map_err(|_|"output")).collect::<Result<Vec<_>,_>>()?);}
  let mut w=Witness{a,b,tables:Vec::new()};let dynamic=self.dynamic_values(input,&w);let out=Output(expected);
  for(i,kind)in self.kinds().into_iter().enumerate(){let(built,tables)=self.run_graph(kind,&c.specs[i],&dynamic)?;if tables.get(&built.root)!=Some(&self.packed_output(&out,kind)?){return Err("integer constraint");}w.tables.push(tables);}
  Ok((out,w))
 }
 fn prove_witness(&self,input:&Input,c:&Commitments,execution:ProvingInput<'_,Output,Witness>)->Result<Proof,Self::Error>{
  self.check(c)?;let(output,witness)=execution.values();if witness.a.len()!=self.layout.tokens||witness.b.len()!=self.layout.tokens||witness.tables.len()!=self.kinds().len(){return Err("witness shape");}let dynamic=self.dynamic_values(input,witness);let mut roots=BTreeMap::new();let mut data=BTreeMap::new();let names=self.names();
  for name in &names{let(r,d)=self.backend.commit(&vals(dynamic.get(name).ok_or("dynamic")?),&mut self.backend.context()).map_err(|_|"dynamic commit")?;roots.insert(name.clone(),r);data.insert(name.clone(),d);}
  self.active.replace("range".into());let mut ranges=Vec::new();for(i,name)in names.iter().enumerate(){let(min,width)=self.range_config(name);let(r,t)=zkie_engine::timing::measure_node("prove",i as u64,||zkie_graph::range8::prove(&self.backend,&roots[name],data[name].clone(),&dynamic[name],min,width));self.record(t);ranges.push(r?);}
  let static_data=c.data.as_ref().ok_or("static opening data")?;let mut proofs=Vec::new();
  for(i,kind)in self.kinds().into_iter().enumerate(){let built=batch_graph::build(self.layout,kind,self.config,Some(&c.specs[i]))?;let tables=&witness.tables[i];let expected=self.packed_output(output,kind)?;if tables.get(&built.root)!=Some(&expected){return Err("graph output");}
   let graph_roots=root_map(&built.slots,&roots,&c.roots)?;let mut openings=HashMap::new();for(name,slot)in &built.slots{openings.insert(*slot,data.get(name).or_else(||static_data.get(name)).ok_or("opening")?.clone());}
   let w=comp::Witness{tables:tables.iter().map(|(s,v)|(*s,v.as_slice())).collect(),openings};self.active.replace(format!("{kind:?}"));let proof=built.plan.prove(&self.backend,&graph_roots,w,&expected,|p,s,phase|self.drive(p,s,phase))?;proofs.push(proof.to_bytes()?);
  }
  Ok(Proof{dag:c.dag.0,dynamic:roots,ranges,graphs:proofs})
 }
 fn verify(&self,statement:&Statement,c:&Commitments,p:&Proof)->Result<(),Self::Error>{
  self.input_ok(&statement.input)?;self.check(c)?;let names=self.names();let kinds=self.kinds();
  if self.approved!=Some(c.dag)||p.dag!=c.dag.0||p.graphs.len()!=kinds.len()||p.ranges.len()!=names.len()||p.dynamic.len()!=names.len(){return Err("proof identity");}
  for(name,v)in self.packed(&statement.input){let(r,_)=self.backend.commit(&vals(&v),&mut self.backend.context()).map_err(|_|"input commitment")?;if p.dynamic.get(&name)!=Some(&r){return Err("input root");}}
  self.active.replace("range".into());for(i,(name,range))in names.iter().zip(&p.ranges).enumerate(){let(min,width)=self.range_config(name);let(r,t)=zkie_engine::timing::measure_node("verify",i as u64,||zkie_graph::range8::verify(&self.backend,p.dynamic.get(name).ok_or("dynamic root")?,min,width,range));self.record(t);r?;}
  for(i,kind)in kinds.into_iter().enumerate(){let built=batch_graph::build(self.layout,kind,self.config,Some(&c.specs[i]))?;let roots=root_map(&built.slots,&p.dynamic,&c.roots)?;let output=self.packed_output(&statement.output,kind)?;let proof=comp::Proof::from_bytes(&p.graphs[i])?;self.active.replace(format!("{kind:?}"));built.plan.verify(&self.backend,&roots,&output,&proof,|p,s,phase|self.drive(p,s,phase))?;}Ok(())
 }
}

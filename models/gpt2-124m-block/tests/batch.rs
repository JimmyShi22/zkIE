use serde_json::Value;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_gpt2_124m_block::{batch_model::{LayerNorm,Input,Output,Statement,Proof},model::q12_config};
fn arr(v:&Value)->Vec<i64>{v.as_array().unwrap().iter().map(|x|x.as_i64().unwrap()).collect()}
fn fixture()->Value{serde_json::from_str(include_str!("fixtures/batch64-q12.json")).unwrap()}
fn setup(n:usize)->(Vec<i64>,Vec<i64>,Input,Output){
 let f=fixture();let x=f["X"].as_array().unwrap().iter().take(n).map(arr).collect();let y=f["Y"].as_array().unwrap().iter().take(n).map(arr).collect();
 (arr(&f["G"]),arr(&f["beta"]),Input(x),Output(y))
}
#[test]fn batch_native_model(){
 let n:usize=std::env::var("ZKIE_BATCH_TOKENS").unwrap_or("2".into()).parse().unwrap();
 let (gamma,beta,input,expected)=setup(n);let params=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let m=LayerNorm::new(gamma.clone(),beta.clone(),params,q12_config(),n).unwrap();
 assert!(LayerNorm::new(gamma.clone(),beta.clone(),params,q12_config(),512).is_err());
 let t=std::time::Instant::now();let c=m.commit().unwrap();eprintln!("tokens={n} commit={:?} dag={:?}",t.elapsed(),c.dag_id());
 let t=std::time::Instant::now();let ctx=m.inference(&input,&c).unwrap();eprintln!("inference={:?}",t.elapsed());assert_eq!(ctx.for_request(&m.request_key(&input,&c).unwrap()).unwrap().0,&expected);
 let t=std::time::Instant::now();let (output,proof)=m.prove(&input,&c,Some(&ctx)).unwrap();eprintln!("prove={:?}",t.elapsed());assert_eq!(output,expected);
 let bytes=proof.to_bytes().unwrap();eprintln!("proof_bytes={}",bytes.len());if let Ok(path)=std::env::var("ZKIE_BATCH_PROOF"){std::fs::write(path,&bytes).unwrap();}
 let verifier=LayerNorm::verifier(gamma,beta,params,q12_config(),n,c.dag_id()).unwrap();
 let stmt=Statement{input:input.clone(),output:output.clone()};let t=std::time::Instant::now();verifier.verify(&stmt,&c.public(),&proof).unwrap();eprintln!("verify={:?}",t.elapsed());
 let prover_timing=m.timings();let verifier_timing=verifier.timings();
 let mut wrong=Statement{input:input.clone(),output:output.clone()};wrong.output.0[0][0]+=1;assert!(verifier.verify(&wrong,&c.public(),&proof).is_err());
 let mut wrong=Statement{input:input.clone(),output:output.clone()};wrong.input.0[0][0]+=1;assert!(verifier.verify(&wrong,&c.public(),&proof).is_err());
 let mut bad=Proof::from_bytes(&bytes).unwrap();bad.omit_graph().unwrap();assert!(verifier.verify(&stmt,&c.public(),&bad).is_err());
 let mut bad=Proof::from_bytes(&bytes).unwrap();bad.omit_item(0,0).unwrap();assert!(verifier.verify(&stmt,&c.public(),&bad).is_err());
 let mut bad=Proof::from_bytes(&bytes).unwrap();bad.wrong_opening(0).unwrap();assert!(verifier.verify(&stmt,&c.public(),&bad).is_err());
 {use zkie_core::pcs::whir::{Backend,Scalar};let be=Backend::new(params).unwrap();let(zero,_)=be.commit(&vec![Scalar::new(0);256],&mut be.context()).unwrap();
  for key in ["a","b"]{let mut bad=Proof::from_bytes(&bytes).unwrap();bad.replace_dynamic(key,zero.clone()).unwrap();assert!(verifier.verify(&stmt,&c.public(),&bad).is_err());}}
 if let Ok(path)=std::env::var("ZKIE_BATCH_LAYOUT"){use std::fmt::Write;use zkie_gpt2_124m_block::batch_graph::{build,Kind,Layout};let layout=Layout::new(n).unwrap();let mut text=String::from("graph,node,slot,relation\n");let mut kinds=vec![Kind::Mean,Kind::Scale];kinds.extend((0..layout.chunks).map(Kind::Output));for kind in kinds{let nodes=build(layout,kind,q12_config(),None).unwrap().plan.numeric_nodes().unwrap();let count=nodes.len();for(i,(slot,_,version))in nodes.into_iter().enumerate(){writeln!(&mut text,"{:?},{},{},{}",kind,count-i-1,slot.0,std::str::from_utf8(version).unwrap()).unwrap();}}std::fs::write(path,text).unwrap();}
 if let Ok(path)=std::env::var("ZKIE_BATCH_TIMINGS"){use std::fmt::Write;let mut text=String::from("party,graph,phase,node,nanos\n");for(p,entries)in[("prover",prover_timing),("verifier",verifier_timing)]{for e in entries{writeln!(&mut text,"{p},{},{},{},{}",e.graph,e.phase,e.node,e.nanos).unwrap();}}std::fs::write(path,text).unwrap();}
}
#[test]#[ignore="run with saved proof in a fresh process"]
fn batch_saved_proof(){
 let n:usize=std::env::var("ZKIE_BATCH_TOKENS").unwrap().parse().unwrap();let(gamma,beta,input,output)=setup(n);let params=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let m=LayerNorm::new(gamma.clone(),beta.clone(),params,q12_config(),n).unwrap();let c=m.commit().unwrap();
 let verifier=LayerNorm::verifier(gamma,beta,params,q12_config(),n,c.dag_id()).unwrap();
 let proof=Proof::from_bytes(&std::fs::read(std::env::var("ZKIE_BATCH_PROOF").unwrap()).unwrap()).unwrap();let t=std::time::Instant::now();
 verifier.verify(&Statement{input,output},&c.public(),&proof).unwrap();eprintln!("independent_verify={:?}",t.elapsed());
}

#[test]fn q12_zero_variance_epsilon(){
 let params=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let gamma=vec![4096;768];let beta=vec![0;768];let input=Input(vec![vec![123;768];2]);
 let m=LayerNorm::new(gamma.clone(),beta.clone(),params,q12_config(),2).unwrap();let c=m.commit().unwrap();
 let ctx=m.inference(&input,&c).unwrap();let (out,w)=ctx.for_request(&m.request_key(&input,&c).unwrap()).unwrap();
 assert_eq!(w.a,vec![123;2]);assert_eq!(w.b,vec![(q12_config().target/359) as i64;2]);assert_eq!(out.0,vec![vec![0;768];2]);
 let (out,proof)=m.prove(&input,&c,Some(&ctx)).unwrap();
 let verifier=LayerNorm::verifier(gamma,beta,params,q12_config(),2,c.dag_id()).unwrap();
 verifier.verify(&Statement{input,output:out},&c.public(),&proof).unwrap();
}

#[test]fn q12_extreme_input_domain_proves_without_wrap(){
 let params=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let gamma=vec![4096;768];let beta=vec![0;768];let row:Vec<i64>=(0..768).map(|i|if i%2==0{-32768}else{32767}).collect();let input=Input(vec![row.clone(),row]);
 let m=LayerNorm::new(gamma.clone(),beta.clone(),params,q12_config(),2).unwrap();let c=m.commit().unwrap();
 let ctx=m.inference(&input,&c).unwrap();let (_,w)=ctx.for_request(&m.request_key(&input,&c).unwrap()).unwrap();assert_eq!(w.a,vec![-1;2]);
 let (out,proof)=m.prove(&input,&c,Some(&ctx)).unwrap();
 let verifier=LayerNorm::verifier(gamma,beta,params,q12_config(),2,c.dag_id()).unwrap();
 verifier.verify(&Statement{input,output:out},&c.public(),&proof).unwrap();
}

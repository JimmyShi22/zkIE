use serde_json::Value;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_gpt2_124m_block::model::{LayerNorm,Input,Output,Statement,Ln1Proof};
fn arr(v:&Value)->Vec<i64>{v.as_array().unwrap().iter().map(|x|x.as_i64().unwrap()).collect()}
#[test]fn native_input_model_commit_and_inference(){
 let f:Value=serde_json::from_str(include_str!("fixtures/validation.json")).unwrap();let rows=&f["cases"][0]["rows"];
 let gamma=arr(&rows[0]["G"]);let beta=arr(&rows[0]["beta"]);let x=Input(vec![arr(&rows[0]["X"]),arr(&rows[1]["X"])]);
 let expected=Output(vec![arr(&rows[0]["Y"]),arr(&rows[1]["Y"])]);
 let p=Parameters{version:1,num_variables:9,security_bits:32,pow_bits:10};let m=LayerNorm::new(gamma.clone(),beta.clone(),p).unwrap();
 let mut unsupported=zkie_gpt2_124m_block::model::q8_config();unsupported.l_min+=1;
 assert!(LayerNorm::new_with_config(gamma.clone(),beta.clone(),p,unsupported).is_err());
 let t=std::time::Instant::now();let c=m.commit().unwrap();eprintln!("commit={:?} dag={:?}",t.elapsed(),c.dag_id());
 let mut invalid=x.clone();invalid.0[0][0]=2048;assert!(m.request_key(&invalid,&c).is_err());
 let key=m.request_key(&x,&c).unwrap();let t=std::time::Instant::now();let ctx=m.inference(&x,&c).unwrap();eprintln!("inference={:?}",t.elapsed());
 assert_eq!(ctx.for_request(&key).unwrap().0,&expected);
 let t=std::time::Instant::now();let (out,proof)=m.prove(&x,&c,Some(&ctx)).unwrap();eprintln!("prove={:?}",t.elapsed());assert_eq!(out,expected);
 let bytes=proof.to_bytes().unwrap();eprintln!("proof_bytes={}",bytes.len());
 if let Ok(path)=std::env::var("ZKIE_LN1_PROOF"){std::fs::write(path,&bytes).unwrap();}
 let verifier=LayerNorm::new_verifier(gamma,beta,p,c.dag_id()).unwrap();
 let proof=Ln1Proof::from_bytes(&bytes).unwrap();let stmt=Statement{input:x.clone(),output:out.clone()};
 let t=std::time::Instant::now();verifier.verify(&stmt,&c.public(),&proof).unwrap();eprintln!("verify={:?}",t.elapsed());
 if let Ok(path)=std::env::var("ZKIE_LN1_LAYOUT"){
  use std::fmt::Write;use zkie_gpt2_124m_block::graph::{build,GraphKind};
  let mut text=String::from("graph,node,slot,relation\n");
  for kind in [GraphKind::Mean,GraphKind::Scale,GraphKind::Output(0),GraphKind::Output(1),GraphKind::Output(2),GraphKind::Output(3),GraphKind::Output(4),GraphKind::Output(5)]{
   let nodes=build(kind).unwrap().plan.numeric_nodes().unwrap();let n=nodes.len();
   for (i,(slot,_,version)) in nodes.into_iter().enumerate(){writeln!(&mut text,"{:?},{},{},{}",kind,n-i-1,slot.0,std::str::from_utf8(version).unwrap()).unwrap();}
  }std::fs::write(path,text).unwrap();
 }
 if let Ok(path)=std::env::var("ZKIE_LN1_TIMINGS"){
  use std::fmt::Write;
  let mut text=String::from("party,graph,phase,node,nanos\n");
  for (party,entries) in [("prover",m.timings()),("verifier",verifier.timings())] {
   for e in entries {writeln!(&mut text,"{},{},{},{},{}",party,e.graph,e.phase,e.node,e.nanos).unwrap();}
  } std::fs::write(path,text).unwrap();
 }
 let mut wrong=Statement{input:x.clone(),output:out.clone()};wrong.output.0[0][0]+=1;assert!(verifier.verify(&wrong,&c.public(),&proof).is_err());
 let mut wrong=Statement{input:x.clone(),output:out.clone()};wrong.input.0[0][0]+=1;assert!(verifier.verify(&wrong,&c.public(),&proof).is_err());
 #[cfg(any(debug_assertions,feature="research-test-hooks"))] {

 {use zkie_core::pcs::whir::{Backend,Scalar};let be=Backend::new(p).unwrap();let(zero,_)=be.commit(&vec![Scalar::new(0);512],&mut be.context()).unwrap();
  for key in ["a","b"]{let mut bad=Ln1Proof::from_bytes(&bytes).unwrap();bad.replace_dynamic(key,zero.clone()).unwrap();assert!(verifier.verify(&stmt,&c.public(),&bad).is_err());}
 }
 let mut bad=Ln1Proof::from_bytes(&bytes).unwrap();bad.omit_graph().unwrap();assert!(verifier.verify(&stmt,&c.public(),&bad).is_err());
 let mut bad=Ln1Proof::from_bytes(&bytes).unwrap();bad.wrong_opening(0).unwrap();assert!(verifier.verify(&stmt,&c.public(),&bad).is_err());
 let mut bad=Ln1Proof::from_bytes(&bytes).unwrap();bad.omit_item(0,0).unwrap();assert!(verifier.verify(&stmt,&c.public(),&bad).is_err());
 }
 eprintln!("node_events_prover={} node_events_verifier={}",m.timings().len(),verifier.timings().len());
}


#[test]#[ignore = "run separately with saved proof"]
fn verify_saved_in_fresh_process(){
 let f:Value=serde_json::from_str(include_str!("fixtures/validation.json")).unwrap();let rows=&f["cases"][0]["rows"];
 let gamma=arr(&rows[0]["G"]);let beta=arr(&rows[0]["beta"]);
 let input=Input(vec![arr(&rows[0]["X"]),arr(&rows[1]["X"])]);
 let output=Output(vec![arr(&rows[0]["Y"]),arr(&rows[1]["Y"])]);
 let params=Parameters{version:1,num_variables:9,security_bits:32,pow_bits:10};
 let m=LayerNorm::new(gamma.clone(),beta.clone(),params).unwrap();let c=m.commit().unwrap();
 let verifier=LayerNorm::new_verifier(gamma,beta,params,c.dag_id()).unwrap();
 let bytes=std::fs::read(std::env::var("ZKIE_LN1_PROOF").unwrap()).unwrap();
 let proof=Ln1Proof::from_bytes(&bytes).unwrap();let t=std::time::Instant::now();
 verifier.verify(&Statement{input,output},&c.public(),&proof).unwrap();
 eprintln!("independent process verify={:?} proof_bytes={}",t.elapsed(),bytes.len());
}

#[test]fn native_q12_two_token_model(){
 use zkie_gpt2_124m_block::model::{q12_config,q8_config};
 let f:Value=serde_json::from_str(include_str!("fixtures/validation.json")).unwrap();let rows=&f["cases"][2]["rows"];
 assert_eq!(f["cases"][2]["bits"],12);
 let gamma=arr(&rows[0]["G"]);let beta=arr(&rows[0]["beta"]);let input=Input(vec![arr(&rows[0]["X"]),arr(&rows[1]["X"])]);
 let expected=Output(vec![arr(&rows[0]["Y"]),arr(&rows[1]["Y"])]);
 let params=Parameters{version:1,num_variables:9,security_bits:32,pow_bits:10};
 let m=LayerNorm::new_with_config(gamma.clone(),beta.clone(),params,q12_config()).unwrap();
 let t=std::time::Instant::now();let c=m.commit().unwrap();eprintln!("commit={:?} dag={:?}",t.elapsed(),c.dag_id());
 let t=std::time::Instant::now();let ctx=m.inference(&input,&c).unwrap();eprintln!("inference={:?}",t.elapsed());
 assert_eq!(ctx.for_request(&m.request_key(&input,&c).unwrap()).unwrap().0,&expected);
 let t=std::time::Instant::now();let (output,proof)=m.prove(&input,&c,Some(&ctx)).unwrap();eprintln!("prove={:?}",t.elapsed());
 assert_eq!(output,expected);let bytes=proof.to_bytes().unwrap();eprintln!("proof_bytes={}",bytes.len());
 if let Ok(path)=std::env::var("ZKIE_LN1_Q12_PROOF"){std::fs::write(path,&bytes).unwrap();}
 let verifier=LayerNorm::new_verifier_with_config(gamma,beta,params,c.dag_id(),q12_config()).unwrap();
 let stmt=Statement{input:input.clone(),output:output.clone()};
 let t=std::time::Instant::now();verifier.verify(&stmt,&c.public(),&proof).unwrap();eprintln!("verify={:?}",t.elapsed());
 let mut wrong=Statement{input:input.clone(),output:output.clone()};wrong.output.0[0][0]+=1;
 assert!(verifier.verify(&wrong,&c.public(),&proof).is_err());
 #[cfg(any(debug_assertions,feature="research-test-hooks"))] {
 let be=zkie_core::pcs::whir::Backend::new(params).unwrap();let(zero,_)=be.commit(&vec![zkie_core::pcs::whir::Scalar::new(0);512],&mut be.context()).unwrap();
 let mut bad=Ln1Proof::from_bytes(&bytes).unwrap();bad.replace_dynamic("a",zero).unwrap();assert!(verifier.verify(&stmt,&c.public(),&bad).is_err());
 }
 let badconfig=LayerNorm::new_with_config(vec![256;768],vec![0;768],params,q8_config()).unwrap();
 assert!(badconfig.verify(&stmt,&c.public(),&proof).is_err());
}

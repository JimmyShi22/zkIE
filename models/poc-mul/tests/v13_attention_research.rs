use std::time::Instant;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_poc_mul::v13_attention_research::{Attention,Statement,Input};
#[test]
fn complete_restricted_attention_model_reuses_integer_context(){
 let p=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let scale=1i64<<23;let keys:Vec<_>=(0..256).map(|i|-(if i<252 {i} else {i+4} as i64)*scale+123).collect();
 let values:Vec<_>=(0..256).map(|i|i as i64%7-3).collect();
 let raw=include_bytes!("../../../research/v13-step3/results/table-a4-b22.u64le");
 let table:Vec<_>=raw.chunks_exact(8).map(|c|u64::from_le_bytes(c.try_into().unwrap())).collect();
 let prover=Attention::new_prover(p,keys,values.clone(),table).unwrap();
 let input=Input{query:1,valid:256};
 let start=Instant::now();let c=prover.commit().unwrap();let commit=start.elapsed();
 let start=Instant::now();let context=prover.inference(&input,&c).unwrap();let inference=start.elapsed();
 let key=prover.request_key(&input,&c).unwrap();
 let expected=context.for_request(&key).unwrap().0.clone();
 let reference:Vec<i64>=include_str!("../../../research/v13-step3/results/attention-tail-reference-y.txt").lines().map(|s|s.parse().unwrap()).collect();
 assert_eq!(expected.y,reference);
 let expected_dot:i64=reference.iter().zip(&values).map(|(a,b)|a*b).sum();assert_eq!(expected.attention,expected_dot);
 let start=Instant::now();let (output,proof)=prover.prove(&input,&c,Some(&context)).unwrap();let proving=start.elapsed();
 assert_eq!(prover.compute_calls(),1);assert_eq!(output,expected);
 let bytes=bincode::serialize(&proof).unwrap();
 let proof:zkie_poc_mul::v13_attention_research::Proof=bincode::deserialize(&bytes).unwrap();
 let verifier=Attention::new_verifier(p,c.dag_id()).unwrap();let public=c.public();
 let statement=Statement{query:1,valid:256,y:proof.output_root(),attention:output.attention};
 let start=Instant::now();assert!(verifier.verify(&statement,&public,&proof).is_ok());let verification=start.elapsed();
 let unapproved=Attention::new_verifier(p,zkie_graph::numeric_contract::ProofDagId([0;32])).unwrap();
 assert!(unapproved.verify(&statement,&public,&proof).is_err());
 assert_eq!(verifier.compute_calls(),0);
 let wrong=Statement{query:1,valid:256,y:proof.output_root(),attention:output.attention+1};
 assert!(verifier.verify(&wrong,&public,&proof).is_err());
 let wrong=Statement{query:2,valid:256,y:proof.output_root(),attention:output.attention};
 assert!(verifier.verify(&wrong,&public,&proof).is_err());
 let status=std::fs::read_to_string("/proc/self/status").unwrap_or_default();
 let peak=status.lines().find(|line|line.starts_with("VmHWM:")).unwrap_or("VmHWM unavailable");
 println!("commit={:?} inference={:?} proving={:?} verification={:?} proof_bytes={} {}",commit,inference,proving,verification,bytes.len(),peak);
}

#[test]
fn causal_prefix_masks_all_invalid_positions() {
 let p=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let scale=1i64<<23;let keys:Vec<_>=(0..256).map(|i|-(if i<252 {i} else {i+4} as i64)*scale+123).collect();
 let values:Vec<_>=(0..256).map(|i|i as i64%7-3).collect();
 let raw=include_bytes!("../../../research/v13-step3/results/table-a4-b22.u64le");
 let table:Vec<_>=raw.chunks_exact(8).map(|c|u64::from_le_bytes(c.try_into().unwrap())).collect();
 let model=Attention::new_prover(p,keys,values.clone(),table).unwrap();let c=model.commit().unwrap();
 let input=Input{query:1,valid:128};let context=model.inference(&input,&c).unwrap();
 let expected:Vec<i64>=include_str!("../../../research/v13-step3/results/attention-mask128-reference-y.txt").lines().map(|v|v.parse().unwrap()).collect();
 let (out,proof)=model.prove(&input,&c,Some(&context)).unwrap();assert_eq!(out.y,expected);
 assert!(out.y[128..].iter().all(|y|*y==0));
 let verifier=Attention::new_verifier(p,c.dag_id()).unwrap();
 let s=Statement{query:1,valid:128,y:proof.output_root(),attention:out.attention};
 assert!(verifier.verify(&s,&c.public(),&proof).is_ok());
 let wrong=Statement{query:1,valid:129,y:proof.output_root(),attention:out.attention};
 assert!(verifier.verify(&wrong,&c.public(),&proof).is_err());
 let invalid=Input{query:1,valid:0};assert!(model.inference(&invalid,&c).is_err());
}

#[test]
fn single_valid_key_and_domain_boundaries() {
 let p=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let raw=include_bytes!("../../../research/v13-step3/results/table-a4-b22.u64le");
 let table:Vec<_>=raw.chunks_exact(8).map(|c|u64::from_le_bytes(c.try_into().unwrap())).collect();
 let mut bad_keys=vec![0i64;256];bad_keys[0]=1i64<<35;
 assert!(Attention::new_prover(p,bad_keys,vec![0;256],table.clone()).is_err());
 let mut bad_values=vec![0i64;256];bad_values[0]=1i64<<15;
 assert!(Attention::new_prover(p,vec![0;256],bad_values,table.clone()).is_err());
 let model=Attention::new_prover(p,vec![0;256],vec![1;256],table).unwrap();
 let c=model.commit().unwrap();
 assert!(model.inference(&Input{query:9,valid:1},&c).is_err());
 assert!(model.inference(&Input{query:1,valid:257},&c).is_err());
 let input=Input{query:1,valid:1};let ctx=model.inference(&input,&c).unwrap();
 let (out,proof)=model.prove(&input,&c,Some(&ctx)).unwrap();
 assert_eq!(out.y[0],1<<22);assert!(out.y[1..].iter().all(|&y|y==0));assert_eq!(out.attention,1<<22);
 let verifier=Attention::new_verifier(p,c.dag_id()).unwrap();
 assert!(verifier.verify(&Statement{query:1,valid:1,y:proof.output_root(),attention:out.attention},&c.public(),&proof).is_ok());
}

#[test]
fn stale_context_triggers_new_integer_compute() {
 let p=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let raw=include_bytes!("../../../research/v13-step3/results/table-a4-b22.u64le");
 let table:Vec<_>=raw.chunks_exact(8).map(|c|u64::from_le_bytes(c.try_into().unwrap())).collect();
 let model=Attention::new_prover(p,vec![0;256],vec![1;256],table).unwrap();
 let c=model.commit().unwrap();let previous=Input{query:1,valid:128};
 let ctx=model.inference(&previous,&c).unwrap();assert_eq!(model.compute_calls(),1);
 let next=Input{query:0,valid:128};
 let (out,proof)=model.prove(&next,&c,Some(&ctx)).unwrap();
 assert_eq!(model.compute_calls(),2);assert!(out.y[..128].iter().all(|v|*v==32768));
 assert!(out.y[128..].iter().all(|v|*v==0));
 let verifier=Attention::new_verifier(p,c.dag_id()).unwrap();
 assert!(verifier.verify(&Statement{query:0,valid:128,y:proof.output_root(),attention:out.attention},&c.public(),&proof).is_ok());
}

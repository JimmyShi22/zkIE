use std::time::Instant;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_poc_mul::v13_two_query_research::{TwoQuery,Input,Statement,Proof};
#[test]
fn two_causal_rows_share_score_and_mask_proofs(){
 let p=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let scale=1i64<<23;let keys:Vec<_>=(0..256).map(|i|-(if i<252 {i} else {i+4} as i64)*scale+123).collect();
 let values:Vec<_>=(0..256).map(|i|i as i64%7-3).collect();
 let raw=include_bytes!("../../../research/v13-step3/results/table-a4-b22.u64le");
 let table:Vec<_>=raw.chunks_exact(8).map(|c|u64::from_le_bytes(c.try_into().unwrap())).collect();
 let model=TwoQuery::new_prover(p,keys,values.clone(),table).unwrap();
 let start=Instant::now();let c=model.commit().unwrap();let commit=start.elapsed();
 let input=Input{query:[1,0],valid:[128,256]};
 let start=Instant::now();let ctx=model.inference(&input,&c).unwrap();let inference=start.elapsed();
 let key=model.request_key(&input,&c).unwrap();let expected=ctx.for_request(&key).unwrap().0.clone();
 let changed_query=Input{query:[2,0],valid:[128,256]};
 let changed_mask=Input{query:[1,0],valid:[129,256]};
 assert!(ctx.for_request(&model.request_key(&changed_query,&c).unwrap()).is_none());
 assert!(ctx.for_request(&model.request_key(&changed_mask,&c).unwrap()).is_none());

 let row0:Vec<i64>=include_str!("../../../research/v13-step3/results/attention-mask128-reference-y.txt").lines().map(|v|v.parse().unwrap()).collect();
 assert_eq!(expected.y[0],row0);assert!(expected.y[1].iter().all(|v|*v==16384));
 for i in 0..2 {assert_eq!(expected.attention[i],expected.y[i].iter().zip(&values).map(|(y,v)|y*v).sum());}
 let start=Instant::now();let (out,proof)=model.prove(&input,&c,Some(&ctx)).unwrap();let proving=start.elapsed();
 assert_eq!(model.compute_calls(),1);assert_eq!(out,expected);
 let bytes=bincode::serialize(&proof).unwrap();let proof:Proof=bincode::deserialize(&bytes).unwrap();
 let verifier=TwoQuery::new_verifier(p,c.dag_id()).unwrap();let roots=proof.output_roots().unwrap();
 let statement=Statement{query:[1,0],valid:[128,256],y:roots.clone(),attention:out.attention};
 let start=Instant::now();assert!(verifier.verify(&statement,&c.public(),&proof).is_ok());let verify=start.elapsed();
 let unapproved=TwoQuery::new_verifier(p,zkie_graph::numeric_contract::ProofDagId([0;32])).unwrap();
 assert!(unapproved.verify(&statement,&c.public(),&proof).is_err());
 let wrong=Statement{query:[1,0],valid:[128,256],y:[roots[1].clone(),roots[0].clone()],attention:out.attention};
 assert!(verifier.verify(&wrong,&c.public(),&proof).is_err());
 let wrong=Statement{query:[1,0],valid:[129,256],y:roots.clone(),attention:out.attention};
 assert!(verifier.verify(&wrong,&c.public(),&proof).is_err());
 let wrong=Statement{query:[1,0],valid:[128,256],y:roots,attention:[out.attention[0]+1,out.attention[1]]};
 assert!(verifier.verify(&wrong,&c.public(),&proof).is_err());
 let status=std::fs::read_to_string("/proc/self/status").unwrap_or_default();
 let peak=status.lines().find(|v|v.starts_with("VmHWM:")).unwrap_or("unavailable");
 println!("commit={:?} inference={:?} proving={:?} verification={:?} proof_bytes={} {}",commit,inference,proving,verify,bytes.len(),peak);
}

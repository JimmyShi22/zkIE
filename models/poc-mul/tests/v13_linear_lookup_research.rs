use std::time::Instant;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_poc_mul::v13_linear_lookup_research::{LinearLookup,Input,Output,Statement};
#[test]
fn exact_linear_lookup_has_bound_index_table_and_request(){
 let p=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let table:Vec<u64>=(0..256).map(|x|(x*x+7) as u64).collect();
 let model=LinearLookup::new(p,table.clone()).unwrap();
 let start=Instant::now();let c=model.commit().unwrap();let commit=start.elapsed();let verifier=LinearLookup::new_verifier(p,table.clone(),c.dag_id()).unwrap();let input=Input{a:(0..256).map(|x|(x%128) as u8).collect(),b:vec![127;256]};
 let start=Instant::now();let ctx=model.inference(&input,&c).unwrap();let inference=start.elapsed();
 let start=Instant::now();let (output,proof)=model.prove(&input,&c,Some(&ctx)).unwrap();let proving=start.elapsed();
 assert_eq!(model.calls(),1);
 let expected=Output(input.a.iter().map(|v|table[*v as usize+127]).collect());assert_eq!(output,expected);
 let start=Instant::now();assert!(verifier.verify(&Statement{input:input.clone(),output:output.clone()},&c.public(),&proof).is_ok());let verification=start.elapsed();
 let unapproved=LinearLookup::new_verifier(p,table.clone(),zkie_graph::numeric_contract::ProofDagId([0;32])).unwrap();
 assert!(unapproved.verify(&Statement{input:input.clone(),output:output.clone()},&c.public(),&proof).is_err());
 println!("commit={:?} inference={:?} proving={:?} verification={:?} proof_bytes={}",commit,inference,proving,verification,bincode::serialize(&proof).unwrap().len());
 let mut wrong=output.clone();wrong.0[1]+=1;
 assert!(verifier.verify(&Statement{input:input.clone(),output:wrong},&c.public(),&proof).is_err());
 let mut changed=input.clone();changed.a[1]+=1;
 assert!(verifier.verify(&Statement{input:changed.clone(),output:output.clone()},&c.public(),&proof).is_err());
 let (fresh,_)=model.prove(&changed,&c,Some(&ctx)).unwrap();assert_eq!(model.calls(),2);assert_ne!(fresh,output);
 let mut bad=input.clone();bad.a[0]=128;assert!(model.inference(&bad,&c).is_err());
 let mut other=table;other[0]+=1;let wrong_model=LinearLookup::new_verifier(p,other,c.dag_id()).unwrap();
 assert!(wrong_model.verify(&Statement{input,output},&c.public(),&proof).is_err());
}

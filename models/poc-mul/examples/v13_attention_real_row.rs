//! Captured score input, quantized V, and scalar-query research Model.
use std::time::Instant;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_poc_mul::v13_attention_research::{Attention,Statement,Proof,Input};
fn main(){
 let path=std::env::args().nth(1).expect("integer row input");
 let text=std::fs::read_to_string(path).expect("read row");
 let all:Vec<i64>=text.split_whitespace().map(|s|s.parse().expect("integer")).collect();
 assert_eq!(all.len(),513);
 let valid=usize::try_from(all[0]).expect("valid");
 let keys=all[1..257].to_vec();let values=all[257..].to_vec();
 let raw=include_bytes!("../../../research/v13-step3/results/table-a4-b22.u64le");
 let table:Vec<_>=raw.chunks_exact(8).map(|c|u64::from_le_bytes(c.try_into().unwrap())).collect();
 let p=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let model=Attention::new_prover(p,keys,values,table).expect("model");
 let input=Input{query:1,valid};
 let start=Instant::now();let c=model.commit().expect("commit");let commit=start.elapsed();
 let start=Instant::now();let ctx=model.inference(&input,&c).expect("inference");let inference=start.elapsed();
 let start=Instant::now();let (out,proof)=model.prove(&input,&c,Some(&ctx)).expect("prove");let prove=start.elapsed();
 let bytes=bincode::serialize(&proof).expect("serialize");
 let proof:Proof=bincode::deserialize(&bytes).expect("deserialize");
 let verifier=Attention::new_verifier(p,c.dag_id()).expect("verifier");
 let stmt=Statement{query:1,valid,y:proof.output_root(),attention:out.attention};
 let start=Instant::now();verifier.verify(&stmt,&c.public(),&proof).expect("verify");let verify=start.elapsed();
 println!("times_ns {} {} {} {}",commit.as_nanos(),inference.as_nanos(),prove.as_nanos(),verify.as_nanos());
 println!("proof_bytes {}",bytes.len());
 println!("attention {}",out.attention);
 println!("y {}",out.y.iter().map(|x|x.to_string()).collect::<Vec<_>>().join(","));
 let status=std::fs::read_to_string("/proc/self/status").unwrap_or_default();
 println!("peak {}",status.lines().find(|x|x.starts_with("VmHWM:")).unwrap_or("unavailable"));
}

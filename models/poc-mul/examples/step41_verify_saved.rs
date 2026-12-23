//! Independently verifies a saved research proof and public statement.
//! Recreates static commitments only; it does not rerun inference.
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_graph::numeric_contract::ProofDagId;
use zkie_poc_mul::v13_full_block_research::{Block,BlockProof,Input,Output,Statement};
fn main(){
 let args:Vec<_>=std::env::args().skip(1).collect();
 if args.len()!=3{eprintln!("usage: step41_verify_saved PROOF_PATH SEED APPROVED_DAG_HEX");std::process::exit(2);}
 let seed:u64=args[1].parse().expect("seed");
 assert_eq!(args[2].len(),64,"approved graph identity length");
 let mut approved=[0u8;32];
 for (i,v) in approved.iter_mut().enumerate(){*v=u8::from_str_radix(&args[2][2*i..2*i+2],16).expect("approved graph identity");}
 let proof=BlockProof::from_bytes(&std::fs::read(&args[0]).expect("proof file")).expect("proof encoding");
 let (dag,input,output):([u8;32],Vec<Vec<i64>>,Vec<i64>)=
  bincode::deserialize(&std::fs::read(format!("{}.statement",args[0])).expect("statement file")).expect("statement encoding");
 assert_eq!(dag,approved,"statement graph identity");
 let params=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let committer=Block::new(seed,params).expect("model");let c=committer.commit().expect("commit");
 assert_eq!(c.dag_id(),ProofDagId(approved),"approved graph identity");
 let verifier=Block::new_verifier(seed,params,ProofDagId(approved)).expect("verifier");
 let statement=Statement{input:Input(input),output:Output(output)};
 let start=std::time::Instant::now();verifier.verify(&statement,&c.public(),&proof).expect("verification");
 println!("saved_proof_verified elapsed={:?}",start.elapsed());
}

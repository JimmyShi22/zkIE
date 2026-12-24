// Verify a saved research proof and public statement in a fresh process.
// Recreates static commitments only; does not rerun inference.
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_gpt2_block::model::{Block, BlockProof, Input, Output, Statement};
use zkie_graph::numeric::contract::ProofDagId;
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: gpt2_step41_verify_saved PROOF_PATH SEED APPROVED_DAG_HEX".into());
    }
    let seed: u64 = args[1].parse()?;
    let hex = args[2].as_bytes();
    if hex.len() != 64 {
        return Err("approved graph identity length".into());
    }
    let mut approved = [0u8; 32];
    for (i, v) in approved.iter_mut().enumerate() {
        *v = u8::from_str_radix(std::str::from_utf8(&hex[2 * i..2 * i + 2])?, 16)?;
    }
    let proof = BlockProof::from_bytes(&std::fs::read(&args[0])?).map_err(|_| "proof encoding")?;
    let (dag, input, output): ([u8; 32], Vec<Vec<i64>>, Vec<i64>) =
        bincode::deserialize(&std::fs::read(format!("{}.statement", args[0]))?)?;
    if dag != approved {
        return Err("statement graph identity mismatch".into());
    }
    let params = Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    };
    let committer = Block::new(seed, params)?;
    let c = committer.commit()?;
    if c.dag_id() != ProofDagId(approved) {
        return Err("approved graph identity mismatch".into());
    }
    let verifier = Block::new_verifier(seed, params, ProofDagId(approved))?;
    let statement = Statement {
        input: Input(input),
        output: Output(output),
    };
    let start = std::time::Instant::now();
    verifier.verify(&statement, &c.public(), &proof)?;
    println!("saved_proof_verified elapsed={:?}", start.elapsed());
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("verification failed: {error}");
        std::process::exit(1);
    }
}

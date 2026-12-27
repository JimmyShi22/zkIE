//! Real-weight LN + QKV Model entry points and independent-process verifier.
mod common;
use common::stage_model::Gpt2LnQkv;
use std::path::Path;
use std::time::Instant;
use zkie_engine::Model;
use zkie_gpt2_124m_block::model::{
    block::Input,
    component_test_support::qkv::{Output, Proof, Statement},
};
fn read_i64(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).expect("fixture");
    assert_eq!(data.len() % 8, 0);
    data.chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn output_bits() -> u8 {
    std::env::var("ZKIE_QKV_OUTPUT_BITS")
        .unwrap_or_else(|_| "12".into())
        .parse()
        .unwrap()
}
fn fixture() -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, Input, Output) {
    let path = std::env::var("ZKIE_QKV_DIR").expect("fixture directory");
    let path = Path::new(&path);
    let raw = read_i64(&path.join("validation-X.i64le"));
    let weights = read_i64(&path.join("validation-W.i64le"));
    let bias = read_i64(&path.join("validation-B.i64le"));
    let filename = if output_bits() == 24 {
        "validation-Y24.i64le"
    } else {
        "validation-Y.i64le"
    };
    let output = read_i64(&path.join(filename));
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/batch64-q12.json")).unwrap();
    let values = |v: &serde_json::Value| -> Vec<i64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect()
    };
    (
        values(&fixture["G"]),
        values(&fixture["beta"]),
        weights,
        bias,
        Input(raw.chunks_exact(768).map(|x| x.to_vec()).collect()),
        Output(output),
    )
}
#[test]
#[ignore = "requires verified external real-weight fixture"]
fn real_64_qkv_inference() {
    let (g, b, w, q, input, expected) = fixture();
    let m = Gpt2LnQkv::new_with_output_fraction(g, b, w, q, 64, 32, 10, output_bits()).unwrap();
    let c = m.commit().unwrap();
    let ctx = m.inference(&input, &c).unwrap();
    let (out, _) = ctx
        .for_request(&m.request_key(&input, &c).unwrap())
        .unwrap();
    assert_eq!(*out, expected);
}
#[test]
#[ignore = "requires verified external real-weight fixture and substantial resources"]
fn real_64_qkv_model() {
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let (g, b, w, q, input, expected) = fixture();
    let m = Gpt2LnQkv::new_with_output_fraction(
        g.clone(),
        b.clone(),
        w.clone(),
        q.clone(),
        64,
        32,
        10,
        output_bits(),
    )
    .unwrap();
    let t = Instant::now();
    let c = m.commit().unwrap();
    eprintln!("commit={:?} dag={:02x?}", t.elapsed(), c.dag_id().0);
    eprintln!("commit_metrics={:?}", zkie_core::metrics::snapshot());
    zkie_core::metrics::reset();
    let t = Instant::now();
    let ctx = m.inference(&input, &c).unwrap();
    eprintln!("inference={:?}", t.elapsed());
    eprintln!("inference_metrics={:?}", zkie_core::metrics::snapshot());
    zkie_core::metrics::reset();
    let t = Instant::now();
    let (out, proof) = m.prove(&input, &c, Some(&ctx)).unwrap();
    eprintln!("prove={:?}", t.elapsed());
    eprintln!("prove_metrics={:?}", zkie_core::metrics::snapshot());
    zkie_core::metrics::reset();
    assert_eq!(out, expected);
    let bytes = proof.to_bytes().unwrap();
    eprintln!("proof_bytes={}", bytes.len());
    eprintln!("ln_qkv_proof_bytes={:?}", proof.component_sizes().unwrap());
    if let Ok(path) = std::env::var("ZKIE_QKV_PROOF") {
        std::fs::write(path, &bytes).unwrap();
    }
    let mut wrong_weights = w.clone();
    wrong_weights[0] ^= 1;
    let wrong_static = Gpt2LnQkv::verifier_with_output_fraction(
        g.clone(),
        b.clone(),
        wrong_weights,
        q.clone(),
        64,
        32,
        10,
        c.dag_id(),
        output_bits(),
    )
    .unwrap();
    let alternative = if output_bits() == 24 { 12 } else { 24 };
    let wrong_precision = Gpt2LnQkv::verifier_with_output_fraction(
        g.clone(),
        b.clone(),
        w.clone(),
        q.clone(),
        64,
        32,
        10,
        c.dag_id(),
        alternative,
    )
    .unwrap();
    let verifier =
        Gpt2LnQkv::verifier_with_output_fraction(g, b, w, q, 64, 32, 10, c.dag_id(), output_bits())
            .unwrap();
    let statement = Statement {
        input: input.clone(),
        output: out.clone(),
    };
    assert!(wrong_precision
        .verify(&statement, &c.public(), &proof)
        .is_err());
    eprintln!("negative_cross_precision=rejected");
    assert!(wrong_static
        .verify(&statement, &c.public(), &proof)
        .is_err());
    eprintln!("negative_wrong_static_weight=rejected");
    let t = Instant::now();
    verifier.verify(&statement, &c.public(), &proof).unwrap();
    eprintln!("verify={:?}", t.elapsed());
    eprintln!("verify_metrics={:?}", zkie_core::metrics::snapshot());
    zkie_core::metrics::reset();
    eprintln!("prover_node_timings={:?}", m.timings());
    eprintln!("verifier_node_timings={:?}", verifier.timings());
    #[cfg(feature = "research-test-hooks")]
    {
        let mut omitted = Proof::from_bytes(&bytes).unwrap();
        omitted.omit_linear_chunk();
        assert!(verifier.verify(&statement, &c.public(), &omitted).is_err());
        eprintln!("negative_omitted_chunk=rejected");
        let mut omitted_ln = Proof::from_bytes(&bytes).unwrap();
        omitted_ln.omit_ln_graph().unwrap();
        assert!(verifier
            .verify(&statement, &c.public(), &omitted_ln)
            .is_err());
        eprintln!("negative_omitted_ln_graph=rejected");
    }
    let mut wrong = out.clone();
    wrong.0[0] += 1;
    assert!(verifier
        .verify(
            &Statement {
                input: input.clone(),
                output: wrong
            },
            &c.public(),
            &proof
        )
        .is_err());
    eprintln!("negative_wrong_output=rejected");
    let mut wrong_input = input.clone();
    wrong_input.0[0][0] += 1;
    assert!(verifier
        .verify(
            &Statement {
                input: wrong_input,
                output: out
            },
            &c.public(),
            &proof
        )
        .is_err());
    eprintln!("negative_wrong_input=rejected");
}
#[test]
#[ignore = "requires saved proof and verified external real-weight fixture"]
fn verify_saved_qkv_proof() {
    let (g, b, w, q, input, output) = fixture();
    let m = Gpt2LnQkv::new_with_output_fraction(
        g.clone(),
        b.clone(),
        w.clone(),
        q.clone(),
        64,
        32,
        10,
        output_bits(),
    )
    .unwrap();
    let c = m.commit().unwrap();
    let verifier =
        Gpt2LnQkv::verifier_with_output_fraction(g, b, w, q, 64, 32, 10, c.dag_id(), output_bits())
            .unwrap();
    let bytes = std::fs::read(std::env::var("ZKIE_QKV_PROOF").expect("proof path")).unwrap();
    let proof = Proof::from_bytes(&bytes).unwrap();
    let t = Instant::now();
    verifier
        .verify(&Statement { input, output }, &c.public(), &proof)
        .unwrap();
    eprintln!("independent_verify={:?}", t.elapsed());
}

//! Real captured-input model and independent-process verification.
mod common;
use common::stage_model::Gpt2AttentionScore;
use std::{path::Path, time::Instant};
use zkie_engine::Model;
use zkie_gpt2_124m_block::model::{
    block::Input,
    component_test_support::attention_score::{Output, Proof, Statement},
};
fn read(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).expect("fixture");
    assert_eq!(data.len() % 8, 0);
    data.chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn fixture() -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, Input, Output) {
    let dir = std::env::var("ZKIE_QKV_DIR").expect("qkv fixture directory");
    let p = Path::new(&dir);
    let raw = read(&p.join("validation-X.i64le"));
    let w = read(&p.join("validation-W.i64le"));
    let bias = read(&p.join("validation-B.i64le"));
    let score = read(Path::new(
        &std::env::var("ZKIE_SCORE_REFERENCE").expect("score reference"),
    ));
    let f: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/batch64-q12.json")).unwrap();
    let values = |v: &serde_json::Value| -> Vec<i64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect()
    };
    (
        values(&f["G"]),
        values(&f["beta"]),
        w,
        bias,
        Input(raw.chunks_exact(768).map(|x| x.to_vec()).collect()),
        Output(score),
    )
}
#[test]
#[ignore = "requires captured real-weight fixtures"]
fn real_64_score_inference() {
    let (g, b, w, bias, input, expected) = fixture();
    let m = Gpt2AttentionScore::new(g, b, w, bias, 64, 32, 10).unwrap();
    let c = m.commit().unwrap();
    eprintln!("score_dag={:02x?}", c.dag_id().0);
    let ctx = m.inference(&input, &c).unwrap();
    let (out, _) = ctx
        .for_request(&m.request_key(&input, &c).unwrap())
        .unwrap();
    assert_eq!(*out, expected);
    eprintln!("reference_equal_elements={}", out.0.len());
}
#[test]
#[ignore = "requires captured real-weight fixtures and substantial resources"]
fn real_64_score_model() {
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let (g, b, w, bias, input, expected) = fixture();
    let m =
        Gpt2AttentionScore::new(g.clone(), b.clone(), w.clone(), bias.clone(), 64, 32, 10).unwrap();
    let t = Instant::now();
    let c = m.commit().unwrap();
    eprintln!(
        "commit={:?} dag={:02x?} qkv_dag={:02x?}",
        t.elapsed(),
        c.dag_id().0,
        c.qkv_dag_id().0
    );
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
    std::fs::write(
        std::env::var("ZKIE_SCORE_PROOF").expect("proof path"),
        &bytes,
    )
    .unwrap();
    let verifier =
        Gpt2AttentionScore::verifier(g, b, w, bias, 64, 32, 10, c.qkv_dag_id(), c.dag_id())
            .unwrap();
    let statement = Statement {
        input: input.clone(),
        output: out.clone(),
    };
    let t = Instant::now();
    verifier.verify(&statement, &c.public(), &proof).unwrap();
    eprintln!("verify={:?}", t.elapsed());
    eprintln!("verify_metrics={:?}", zkie_core::metrics::snapshot());
    eprintln!("prover_node_timings={:?}", m.timings());
    eprintln!("verifier_node_timings={:?}", verifier.timings());
    #[cfg(feature = "research-test-hooks")]
    {
        let mut p = Proof::from_bytes(&bytes).unwrap();
        p.omit_score();
        assert!(verifier.verify(&statement, &c.public(), &p).is_err());
        eprintln!("missing_score=rejected");
        let mut p = Proof::from_bytes(&bytes).unwrap();
        p.swap_operands();
        assert!(verifier.verify(&statement, &c.public(), &p).is_err());
        eprintln!("operand_view_swap=rejected");
        let mut p = Proof::from_bytes(&bytes).unwrap();
        p.omit_range();
        assert!(verifier.verify(&statement, &c.public(), &p).is_err());
        eprintln!("missing_range=rejected");
        let mut p = Proof::from_bytes(&bytes).unwrap();
        p.omit_view();
        assert!(verifier.verify(&statement, &c.public(), &p).is_err());
        eprintln!("missing_view=rejected");
        let mut p = Proof::from_bytes(&bytes).unwrap();
        p.swap_openings();
        assert!(verifier.verify(&statement, &c.public(), &p).is_err());
        eprintln!("wrong_bias_opening=rejected");
        let mut p = Proof::from_bytes(&bytes).unwrap();
        p.omit_qkv();
        assert!(verifier.verify(&statement, &c.public(), &p).is_err());
        eprintln!("missing_qkv=rejected");
        let mut p = Proof::from_bytes(&bytes).unwrap();
        p.omit_ln().unwrap();
        assert!(verifier.verify(&statement, &c.public(), &p).is_err());
        eprintln!("missing_ln=rejected");
    }
    let mut wrong = out;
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
    eprintln!("wrong_output=rejected");
    let mut wrong = input;
    wrong.0[0][0] += 1;
    assert!(verifier
        .verify(
            &Statement {
                input: wrong,
                output: expected
            },
            &c.public(),
            &proof
        )
        .is_err());
    eprintln!("wrong_input=rejected");
}
#[test]
#[ignore = "requires captured fixtures and saved proof"]
fn verify_saved_score_proof() {
    let (g, b, w, bias, input, output) = fixture();
    let m =
        Gpt2AttentionScore::new(g.clone(), b.clone(), w.clone(), bias.clone(), 64, 32, 10).unwrap();
    let c = m.commit().unwrap();
    let verifier =
        Gpt2AttentionScore::verifier(g, b, w, bias, 64, 32, 10, c.qkv_dag_id(), c.dag_id())
            .unwrap();
    let p = Proof::from_bytes(
        &std::fs::read(std::env::var("ZKIE_SCORE_PROOF").expect("proof path")).unwrap(),
    )
    .unwrap();
    let t = Instant::now();
    verifier
        .verify(&Statement { input, output }, &c.public(), &p)
        .unwrap();
    eprintln!("independent_verify={:?}", t.elapsed());
}

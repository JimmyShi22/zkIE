//! Historical Softmax-stage regression tests; the complete Block entry is full_block_model.
mod common;
use common::stage_model::Gpt2CausalSoftmax;
use std::path::Path;
use zkie_engine::Model;
use zkie_gpt2_124m_block::model::block::Input;
use zkie_graph::node::op_node::causal_softmax::Config;
use common::io::{hex, read};
fn digest(f: u8) -> [u8; 32] {
    hex(match f {
        10 => "7f1b0f9f0a5a24cb2c506f327245fa8b7e48e98a8369781f280b3a556420c089",
        12 => "d20aa4fefc144ce9a98b53a282376a6220f25c0c3b35d0cda6f2299752f57f70",
        14 => "8418ce9061aec687d30340410940565b60dce197c369d262dcba4c2c238d74b2",
        _ => panic!("precision"),
    })
}
fn fixture(f: u8) -> (Gpt2CausalSoftmax, Input, Vec<i64>) {
    fixture_with_threads(f, 16)
}
fn fixture_with_threads(f: u8, threads: usize) -> (Gpt2CausalSoftmax, Input, Vec<i64>) {
    fixture_for_bucket(f, threads, 64)
}
fn fixture_for_bucket(
    f: u8,
    threads: usize,
    tokens: usize,
) -> (Gpt2CausalSoftmax, Input, Vec<i64>) {
    let q = std::env::var("ZKIE_QKV_DIR").unwrap();
    let q = Path::new(&q);
    let input = read(&q.join("validation-X.i64le"));
    let w = read(&q.join("validation-W.i64le"));
    let bias = read(&q.join("validation-B.i64le"));
    let native: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/batch64-q12.json")).unwrap();
    let values = |key: &str| -> Vec<i64> {
        native[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect()
    };
    let dir = std::env::var("ZKIE_SOFTMAX_NUMERIC").unwrap();
    let dir = Path::new(&dir);
    let table = read(&dir.join(format!("exp-q{f}-q20.i64le")));
    let cfg = Config {
        heads: 12,
        tokens,
        score_fraction_bits: 51,
        score_bound_bits: 60,
        c_extra: 1i64 << 55,
        range_chunk_bits: 0,
        exp_fraction_bits: f,
        probability_fraction_bits: 20,
        rounding:
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        exp_clip_magnitude: 16,
        normalization_tolerance: Config::recommended_tolerance_for_tokens(f, tokens).unwrap(),
        probability_error_budget: Config::required_error_budget_for_tokens(
            f,
            Config::recommended_tolerance_for_tokens(f, tokens).unwrap(),
            tokens,
        )
        .unwrap(),
        output_table_sha256: digest(f),
    };
    let resources = zkie_gpt2_124m_block::config::execution::ExecutionConfig {
        pcs_threads: threads,
    }
    .resources()
    .unwrap();
    let model = Gpt2CausalSoftmax::new(
        values("G"),
        values("beta"),
        w,
        bias,
        tokens,
        32,
        10,
        cfg,
        table,
        &resources,
    )
    .unwrap();
    (
        model,
        Input(input.chunks_exact(768).map(|r| r.to_vec()).collect()),
        read(&dir.join(format!("P-q{f}-q20.i64le"))),
    )
}
#[test]
#[ignore = "requires captured real 64-token fixtures"]
fn real_model_commit_and_inference_three_configs() {
    let mut ids = Vec::new();
    for f in [10, 12, 14] {
        let (m, input, expected) = fixture(f);
        let c = m.commit().unwrap();
        ids.push(c.dag_id());
        let ctx = m.inference(&input, &c).unwrap();
        let (out, _) = ctx
            .for_request(&m.request_key(&input, &c).unwrap())
            .unwrap();
        assert_eq!(out.0, expected);
        eprintln!(
            "q{f}: commit/inference matched {} tensor positions",
            out.0.len()
        );
    }
    assert!(ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2]);
}
fn verifier(
    f: u8,
    c: &zkie_gpt2_124m_block::model::component_test_support::causal_softmax::Commitments,
    resources: &zkie_engine::execution::resources::ExecutionResources,
) -> Gpt2CausalSoftmax {
    verifier_for_bucket(f, c, resources, 64)
}
fn verifier_for_bucket(
    f: u8,
    c: &zkie_gpt2_124m_block::model::component_test_support::causal_softmax::Commitments,
    resources: &zkie_engine::execution::resources::ExecutionResources,
    tokens: usize,
) -> Gpt2CausalSoftmax {
    let q = std::env::var("ZKIE_QKV_DIR").unwrap();
    let q = Path::new(&q);
    let w = read(&q.join("validation-W.i64le"));
    let bias = read(&q.join("validation-B.i64le"));
    let native: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/batch64-q12.json")).unwrap();
    let values = |key: &str| -> Vec<i64> {
        native[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect()
    };
    let dir = std::env::var("ZKIE_SOFTMAX_NUMERIC").unwrap();
    let dir = Path::new(&dir);
    let table = read(&dir.join(format!("exp-q{f}-q20.i64le")));
    let cfg = Config {
        heads: 12,
        tokens,
        score_fraction_bits: 51,
        score_bound_bits: 60,
        c_extra: 1i64 << 55,
        range_chunk_bits: 0,
        exp_fraction_bits: f,
        probability_fraction_bits: 20,
        rounding:
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        exp_clip_magnitude: 16,
        normalization_tolerance: Config::recommended_tolerance_for_tokens(f, tokens).unwrap(),
        probability_error_budget: Config::required_error_budget_for_tokens(
            f,
            Config::recommended_tolerance_for_tokens(f, tokens).unwrap(),
            tokens,
        )
        .unwrap(),
        output_table_sha256: digest(f),
    };
    Gpt2CausalSoftmax::verifier(
        values("G"),
        values("beta"),
        w,
        bias,
        tokens,
        32,
        10,
        cfg,
        table,
        c.qkv_dag_id(),
        c.score_dag_id(),
        c.dag_id(),
        resources,
    )
    .unwrap()
}
fn selected_bits() -> u8 {
    std::env::var("ZKIE_SOFTMAX_BITS").unwrap().parse().unwrap()
}
#[test]
#[ignore = "requires real fixtures and substantial serial resources"]
fn real_model_commit_inference_prove_verify() {
    use std::time::Instant;
    use zkie_gpt2_124m_block::model::{
        block::Statement, component_test_support::causal_softmax::Proof,
    };
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let f = selected_bits();
    let (m, input, expected) = fixture(f);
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
    let (out, p) = m.prove(&input, &c, Some(&ctx)).unwrap();
    eprintln!("prove={:?}", t.elapsed());
    eprintln!("prove_metrics={:?}", zkie_core::metrics::snapshot());
    zkie_core::metrics::reset();
    assert_eq!(out.0, expected);
    eprintln!("reference_equal={} valid=24960 masked=24192", out.0.len());
    let bytes = p.to_bytes().unwrap();
    eprintln!("proof_bytes={}", bytes.len());
    std::fs::write(std::env::var("ZKIE_SOFTMAX_PROOF").unwrap(), &bytes).unwrap();
    let v = verifier(f, &c, &m.execution_resources());
    let statement = Statement {
        input: input.clone(),
        output: out.clone(),
    };
    let t = Instant::now();
    v.verify(&statement, &c.public(), &p).unwrap();
    eprintln!("verify={:?}", t.elapsed());
    eprintln!("verify_metrics={:?}", zkie_core::metrics::snapshot());
    eprintln!("prover_node_timings={:?}", m.timings());
    eprintln!("verifier_node_timings={:?}", v.timings());
    #[cfg(feature = "research-test-hooks")]
    {
        let mut x = Proof::from_bytes(&bytes).unwrap();
        x.research_omit_score();
        assert!(v.verify(&statement, &c.public(), &x).is_err());
        eprintln!("missing_score=rejected");
        let mut x = Proof::from_bytes(&bytes).unwrap();
        x.research_omit_softmax();
        assert!(v.verify(&statement, &c.public(), &x).is_err());
        eprintln!("missing_softmax=rejected");
        let mut x = Proof::from_bytes(&bytes).unwrap();
        x.research_wrong_c();
        assert!(v.verify(&statement, &c.public(), &x).is_err());
        eprintln!("wrong_c=rejected");
        let mut x = Proof::from_bytes(&bytes).unwrap();
        x.research_wrong_exp();
        assert!(v.verify(&statement, &c.public(), &x).is_err());
        eprintln!("wrong_exp=rejected");
        let mut x = Proof::from_bytes(&bytes).unwrap();
        x.research_wrong_tail();
        assert!(v.verify(&statement, &c.public(), &x).is_err());
        eprintln!("wrong_tail=rejected");
        let mut x = Proof::from_bytes(&bytes).unwrap();
        x.research_omit_normalization_range();
        assert!(v.verify(&statement, &c.public(), &x).is_err());
        eprintln!("missing_normalization_range=rejected");
        let mut x = Proof::from_bytes(&bytes).unwrap();
        x.research_omit_score_range();
        assert!(v.verify(&statement, &c.public(), &x).is_err());
        eprintln!("missing_score_range=rejected");
        let mut x = Proof::from_bytes(&bytes).unwrap();
        x.research_wrong_score_opening();
        assert!(v.verify(&statement, &c.public(), &x).is_err());
        eprintln!("wrong_score_opening=rejected");
        let mut wrong = Proof::from_bytes(&bytes).unwrap();
        wrong.research_wrong_mask();
        assert!(v.verify(&statement, &c.public(), &wrong).is_err());
        eprintln!("wrong_mask=rejected");
    }
    let mut wrong = out.clone();
    wrong.0[0] += 1;
    assert!(v
        .verify(
            &Statement {
                input: input.clone(),
                output: wrong
            },
            &c.public(),
            &p
        )
        .is_err());
    eprintln!("wrong_output=rejected");
    let mut wrong = out;
    wrong.0[1] = 1;
    assert!(v
        .verify(
            &Statement {
                input,
                output: wrong
            },
            &c.public(),
            &p
        )
        .is_err());
    eprintln!("future_mask_output=rejected");
}
#[test]
#[ignore = "requires saved proof and captured real fixtures"]
fn independent_saved_softmax_verify() {
    use zkie_gpt2_124m_block::model::{
        block::{Output, Statement},
        component_test_support::causal_softmax::Proof,
    };
    let f = selected_bits();
    let (m, input, expected) = fixture(f);
    let c = m.commit().unwrap();
    let v = verifier(f, &c, &m.execution_resources());
    let bytes = std::fs::read(std::env::var("ZKIE_SOFTMAX_PROOF").unwrap()).unwrap();
    let p = Proof::from_bytes(&bytes).unwrap();
    let t = std::time::Instant::now();
    v.verify(
        &Statement {
            input,
            output: Output(expected),
        },
        &c.public(),
        &p,
    )
    .unwrap();
    eprintln!("independent_verify={:?} bytes={}", t.elapsed(), bytes.len());
}

#[test]
#[ignore = "requires captured real 64-token fixtures"]
fn execution_configuration_preserves_model_identity_and_output() {
    use zkie_gpt2_124m_block::config::execution::ExecutionConfig;
    assert!(ExecutionConfig { pcs_threads: 0 }.resources().is_err());
    let (serial, input, expected) = fixture_with_threads(14, 1);
    let c = serial.commit().unwrap();
    let key = serial.request_key(&input, &c).unwrap();
    let context = serial.inference(&input, &c).unwrap();
    let serial_output = context.for_request(&key).unwrap().0.clone();
    assert_eq!(serial_output.0, expected);
    drop(context);
    drop(c);
    drop(serial);
    let (parallel, input, _) = fixture_with_threads(14, 16);
    let c = parallel.commit().unwrap();
    let parallel_key = parallel.request_key(&input, &c).unwrap();
    assert_eq!(key, parallel_key);
    let context = parallel.inference(&input, &c).unwrap();
    assert_eq!(
        serial_output,
        *context.for_request(&parallel_key).unwrap().0
    );
    eprintln!("one_vs_sixteen_threads=identity_commitments_output_match");
}

#[test]
#[ignore = "requires an earlier serialized proof"]
fn previous_proof_format_is_explicitly_rejected() {
    let bytes = std::fs::read(std::env::var("ZKIE_OLD_SOFTMAX_PROOF").unwrap()).unwrap();
    assert!(
        zkie_gpt2_124m_block::model::component_test_support::causal_softmax::Proof::from_bytes(
            &bytes
        )
        .is_err()
    );
}

#[test]
#[ignore = "requires saved proof and captured real fixtures"]
fn rejects_output_beyond_declared_probability_budget() {
    use zkie_gpt2_124m_block::model::{
        block::{Output, Statement},
        component_test_support::causal_softmax::Proof,
    };
    let f = selected_bits();
    let (m, input, mut expected) = fixture(f);
    let c = m.commit().unwrap();
    let v = verifier(f, &c, &m.execution_resources());
    let bytes = std::fs::read(std::env::var("ZKIE_SOFTMAX_PROOF").unwrap()).unwrap();
    let p = Proof::from_bytes(&bytes).unwrap();
    let old = expected[0];
    expected[0] = if old > (1 << 19) { 0 } else { 1 << 20 };
    assert!(
        (expected[0] - old).unsigned_abs()
            > u64::from(
                Config::required_error_budget(f, Config::recommended_tolerance(f).unwrap())
                    .unwrap()
            )
    );
    assert!(v
        .verify(
            &Statement {
                input,
                output: Output(expected)
            },
            &c.public(),
            &p
        )
        .is_err());
    eprintln!("output_beyond_budget=rejected");
}

#[test]
#[ignore = "requires captured real fixtures, 60-token independent reference, and substantial resources"]
fn real_60_token_prefix_model() {
    use std::time::Instant;
    use zkie_gpt2_124m_block::model::{
        block::{Output, Statement},
        component_test_support::causal_softmax::Proof,
    };
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let (m, mut input, _) = fixture(14);
    input.0.truncate(60);
    let expected = read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()));
    assert_eq!(expected.len(), 12 * 64 * 64);
    let t = Instant::now();
    let c = m.commit().unwrap();
    eprintln!("commit={:?} dag={:02x?}", t.elapsed(), c.dag_id().0);
    eprintln!("commit_metrics={:?}", zkie_core::metrics::snapshot());
    zkie_core::metrics::reset();
    let mut same_padded_59 = input.clone();
    same_padded_59.0.truncate(59);
    let mut same_padded_60 = same_padded_59.clone();
    same_padded_60.0.push(vec![0; 768]);
    assert_ne!(
        m.request_key(&same_padded_59, &c).unwrap(),
        m.request_key(&same_padded_60, &c).unwrap()
    );
    let mut empty = input.clone();
    empty.0.clear();
    assert!(m.request_key(&empty, &c).is_err());
    let mut overflow = input.clone();
    overflow.0.resize(65, vec![0; 768]);
    assert!(m.request_key(&overflow, &c).is_err());
    let t = Instant::now();
    let ctx = m.inference(&input, &c).unwrap();
    eprintln!("inference={:?}", t.elapsed());
    eprintln!("inference_metrics={:?}", zkie_core::metrics::snapshot());
    zkie_core::metrics::reset();
    assert!(m.prove(&same_padded_59, &c, Some(&ctx)).is_err());
    let t = Instant::now();
    let (out, p) = m.prove(&input, &c, Some(&ctx)).unwrap();
    eprintln!("prove={:?}", t.elapsed());
    eprintln!("prove_metrics={:?}", zkie_core::metrics::snapshot());
    zkie_core::metrics::reset();
    assert_eq!(out.0, expected);
    for h in 0..12 {
        for i in 0..64 {
            for j in 0..64 {
                if i >= 60 || j >= 60 || j > i {
                    assert_eq!(out.0[(h * 64 + i) * 64 + j], 0);
                }
            }
        }
    }
    eprintln!("reference_equal=196608 valid=21960 future=21240 padding=5952");
    let bytes = p.to_bytes().unwrap();
    std::fs::write(std::env::var("ZKIE_SOFTMAX_PROOF").unwrap(), &bytes).unwrap();
    eprintln!("proof_bytes={}", bytes.len());
    let v = verifier(14, &c, &m.execution_resources());
    let statement = Statement {
        input: input.clone(),
        output: out.clone(),
    };
    let t = Instant::now();
    v.verify(&statement, &c.public(), &p).unwrap();
    eprintln!("verify={:?}", t.elapsed());
    eprintln!("verify_metrics={:?}", zkie_core::metrics::snapshot());
    eprintln!("prover_node_timings={:?}", m.timings());
    eprintln!("verifier_node_timings={:?}", v.timings());
    let mut shorter = input.clone();
    shorter.0.truncate(59);
    assert!(v
        .verify(
            &Statement {
                input: shorter,
                output: out.clone()
            },
            &c.public(),
            &p
        )
        .is_err());
    eprintln!("wrong_length=rejected");
    let mut wrong = out.clone();
    wrong.0[60 * 64] = 1;
    assert!(v
        .verify(
            &Statement {
                input: input.clone(),
                output: wrong
            },
            &c.public(),
            &p
        )
        .is_err());
    eprintln!("padding_output=rejected");
    let mut wrong = out.clone();
    wrong.0[1] = 1;
    assert!(v
        .verify(
            &Statement {
                input: input.clone(),
                output: wrong
            },
            &c.public(),
            &p
        )
        .is_err());
    eprintln!("future_output=rejected");
    #[cfg(feature = "research-test-hooks")]
    {
        let mut q = Proof::from_bytes(&bytes).unwrap();
        q.research_wrong_c();
        assert!(v.verify(&statement, &c.public(), &q).is_err());
        eprintln!("wrong_c=rejected");
        let mut q = Proof::from_bytes(&bytes).unwrap();
        q.research_wrong_mask();
        assert!(v.verify(&statement, &c.public(), &q).is_err());
        eprintln!("wrong_mask=rejected");
        let mut q = Proof::from_bytes(&bytes).unwrap();
        q.research_wrong_exp();
        assert!(v.verify(&statement, &c.public(), &q).is_err());
        eprintln!("wrong_exp=rejected");
        let mut q = Proof::from_bytes(&bytes).unwrap();
        q.research_omit_score();
        assert!(v.verify(&statement, &c.public(), &q).is_err());
        eprintln!("missing_score=rejected");
        let mut q = Proof::from_bytes(&bytes).unwrap();
        q.research_omit_normalization_range();
        assert!(v.verify(&statement, &c.public(), &q).is_err());
        eprintln!("missing_normalization=rejected");
    }
    let _ = Output(Vec::new());
}

#[test]
#[ignore = "requires saved 60-token proof and captured real fixtures"]
fn independent_saved_60_token_verify() {
    use zkie_gpt2_124m_block::model::{
        block::{Output, Statement},
        component_test_support::causal_softmax::Proof,
    };
    let (m, mut input, _) = fixture(14);
    input.0.truncate(60);
    let expected = read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()));
    let c = m.commit().unwrap();
    let v = verifier(14, &c, &m.execution_resources());
    let bytes = std::fs::read(std::env::var("ZKIE_SOFTMAX_PROOF").unwrap()).unwrap();
    let proof = Proof::from_bytes(&bytes).unwrap();
    let t = std::time::Instant::now();
    v.verify(
        &Statement {
            input,
            output: Output(expected),
        },
        &c.public(),
        &proof,
    )
    .unwrap();
    eprintln!(
        "independent_60_verify={:?} bytes={}",
        t.elapsed(),
        bytes.len()
    );
}

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn real_16_bucket_rectangular_proof() {
    use zkie_gpt2_124m_block::model::block::Statement;
    let (m, mut input, _) = fixture_for_bucket(14, 16, 16);
    input.0.truncate(16);
    let c = m.commit().unwrap();
    let ctx = m.inference(&input, &c).unwrap();
    let (out, p) = m.prove(&input, &c, Some(&ctx)).unwrap();
    let v = verifier_for_bucket(14, &c, &m.execution_resources(), 16);
    v.verify(&Statement { input, output: out }, &c.public(), &p)
        .unwrap();
}

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn real_512_bucket_construct() {
    let (m, input, expected64) = fixture_for_bucket(14, 16, 512);
    let c = m.commit().unwrap();
    let ctx = m.inference(&input, &c).unwrap();
    let (output, _) = ctx
        .for_request(&m.request_key(&input, &c).unwrap())
        .unwrap();
    assert_eq!(output.0.len(), 12 * 512 * 512);
    for h in 0..12 {
        for i in 0..512 {
            for j in 0..512 {
                let actual = output.0[(h * 512 + i) * 512 + j];
                if i < 64 && j < 64 {
                    assert_eq!(actual, expected64[(h * 64 + i) * 64 + j]);
                } else {
                    assert_eq!(actual, 0);
                }
            }
        }
    }
}

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn exp_table_commitment_is_equal_across_buckets() {
    let mut expected = None;
    for tokens in [16, 64, 512] {
        let (m, _, _) = fixture_for_bucket(14, 16, tokens);
        let c = m.commit().unwrap();
        if let Some(ref root) = expected {
            assert!(root == c.output_table_commitment());
        } else {
            expected = Some(c.output_table_commitment().clone());
        }
    }
}


//! End-to-end model tests require the captured real GPT-2 fixtures.
mod common;
use common::stage_model::Gpt2CausalSoftmax;
use std::path::Path;
use zkie_engine::Model;
use zkie_gpt2_124m_block::model::block::Input;
use zkie_graph::node::op_node::causal_softmax::Config;
fn read(path: &Path) -> Vec<i64> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn hex(s: &str) -> [u8; 32] {
    let mut out = [0; 32];
    for (i, c) in s.as_bytes().chunks_exact(2).enumerate() {
        out[i] = u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap();
    }
    out
}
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

fn published_fixture() -> (
    zkie_gpt2_124m_block::config::parameters::ModelParameters,
    Input,
) {
    use zkie_gpt2_124m_block::config::parameters::ModelParameters;
    let q = std::env::var("ZKIE_QKV_DIR").unwrap();
    let q = Path::new(&q);
    let input = read(
        &std::env::var("ZKIE_BLOCK_INPUT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| q.join("validation-X.i64le")),
    );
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
    let mut input = Input(input.chunks_exact(768).map(|r| r.to_vec()).collect());
    let length: usize = std::env::var("ZKIE_BLOCK_LENGTH")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(60);
    assert!(
        input.0.len() >= length,
        "captured input shorter than requested length"
    );
    input.0.truncate(length);
    let q7 = std::env::var("ZKIE_PROJECTION_Q7").as_deref() == Ok("1");
    let probability_bits: u8 = std::env::var("ZKIE_PROBABILITY_BITS")
        .ok()
        .map(|x| x.parse().unwrap())
        .unwrap_or(zkie_gpt2_124m_block::config::parameters::DEFAULT_PROBABILITY_BITS);
    let table_path = std::env::var("ZKIE_SOFTMAX_TABLE").ok();
    let table = match table_path {
        Some(ref path) => read(Path::new(path)),
        None => read(&Path::new(&dir).join(format!("exp-q14-q{probability_bits}.i64le"))),
    };
    use sha2::{Digest, Sha256};
    let mut table_hash = Sha256::new();
    for value in &table {
        table_hash.update(value.to_le_bytes());
    }
    let table_digest = table_hash.finalize().into();
    let gelu_table = read(Path::new(
        &std::env::var("ZKIE_GELU_TABLE").expect("GELU table path"),
    ));
    let mut gh = Sha256::new();
    for v in &gelu_table {
        gh.update(v.to_le_bytes());
    }
    let gelu_precision = zkie_graph::node::op_node::gelu::tensor::Config {
        variant: zkie_graph::node::op_node::gelu::tensor::Variant::ReluEvenCorrectionV3,
        rounding:
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        source_fraction_bits: 24,
        input_fraction_bits: 12,
        output_fraction_bits: 14,
        cutoff: 5,
        input_abs_bound: 1378585286400,
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Chunks16,
        table_sha256: gh.finalize().into(),
    };
    let p = ModelParameters {
        layer_index: 0,
        softmax_c_extra: 1i64 << 55,
        softmax_range_chunk_bits: 16,
        output_range_strategy: zkie_core::protocols::range::strategy::Strategy::Chunks16,
        operand_range_strategy: zkie_core::protocols::range::strategy::Strategy::Chunks16,
        score_operand_bits: std::env::var("ZKIE_SCORE_OPERAND_BITS")
            .ok()
            .map(|s| s.parse().unwrap())
            .unwrap_or(28),
        softmax_rounding:
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        shared_rescale_rounding:
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        output_rescale_rounding:
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        mlp_output_weights: read(
            &Path::new(&std::env::var("ZKIE_MLP_OUTPUT_NUMERIC").unwrap()).join("weight-q12.i64le"),
        ),
        mlp_output_bias: read(
            &Path::new(&std::env::var("ZKIE_MLP_OUTPUT_NUMERIC").unwrap()).join("bias-q12.i64le"),
        ),
        mlp_output_precision: zkie_gpt2_124m_block::config::precision::mlp_output_q26(),
        gelu_table,
        gelu_precision,
        gamma: values("G"),
        beta: values("beta"),
        ln1_precision: zkie_gpt2_124m_block::config::Config {
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Chunks16,
            ..zkie_gpt2_124m_block::config::q12_config()
        },
        ln2_gamma: read(
            &Path::new(&std::env::var("ZKIE_LN2_NUMERIC").unwrap()).join("gamma-q12.i64le"),
        ),
        ln2_beta: read(
            &Path::new(&std::env::var("ZKIE_LN2_NUMERIC").unwrap()).join("beta-q12.i64le"),
        ),
        ln2_precision: zkie_gpt2_124m_block::config::Config {
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Chunks16,
            ..zkie_gpt2_124m_block::config::ln2_q12_config()
        },
        weights: read(&q.join("validation-W.i64le")),
        bias: read(&q.join("validation-B.i64le")),
        output_weights: read(
            &Path::new(&std::env::var("ZKIE_PROJECTION_NUMERIC").unwrap()).join(if q7 {
                "weight-q7.i64le"
            } else {
                "weight-q12.i64le"
            }),
        ),
        output_bias: read(
            &Path::new(&std::env::var("ZKIE_PROJECTION_NUMERIC").unwrap()).join(
                if probability_bits == 20 {
                    "bias-q51.i64le"
                } else {
                    "bias.i64le"
                },
            ),
        ),
        output_precision: if q7 {
            zkie_gpt2_124m_block::config::precision::output_projection_q51_q7()
        } else if probability_bits == 20 {
            zkie_gpt2_124m_block::config::precision::output_projection_q51()
        } else {
            zkie_gpt2_124m_block::config::precision::output_projection_natural(probability_bits)
                .unwrap()
        },
        mlp_weights: read(
            &Path::new(&std::env::var("ZKIE_MLP_NUMERIC").unwrap()).join("weight-q12.i64le"),
        ),
        mlp_bias: read(
            &Path::new(&std::env::var("ZKIE_MLP_NUMERIC").unwrap()).join("bias-q12.i64le"),
        ),
        mlp_precision: zkie_gpt2_124m_block::config::precision::mlp_projection_q24(),
        exp_bits: 14,
        probability_bits,
        exp_clip_magnitude: std::env::var("ZKIE_EXP_CLIP")
            .ok()
            .map(|s| s.parse().unwrap())
            .unwrap_or(16),
        table_digest,
        table,
        security: std::env::var("ZKIE_PCS_SECURITY")
            .map(|s| s.parse().expect("ZKIE_PCS_SECURITY integer"))
            .unwrap_or(32),
        pow: std::env::var("ZKIE_PCS_POW")
            .map(|s| s.parse().expect("ZKIE_PCS_POW integer"))
            .unwrap_or(10),
        resources: zkie_gpt2_124m_block::config::execution::ExecutionConfig {
            pcs_threads: std::env::var("ZKIE_PCS_THREADS")
                .map(|s| s.parse().expect("ZKIE_PCS_THREADS integer"))
                .unwrap_or_else(|_| {
                    zkie_gpt2_124m_block::config::execution::ExecutionConfig::default().pcs_threads
                }),
        }
        .resources_with_pcs(zkie_engine::pcs::PcsConfig {
            max_stacked_variables: std::env::var("ZKIE_MAX_STACKED_VARIABLES")
                .map(|s| s.parse().expect("stacking variables integer"))
                .unwrap_or(20),
        })
        .unwrap(),
    };
    (p, input)
}
#[cfg(feature = "research-test-hooks")]
fn check_pcs_parameters(p: &zkie_gpt2_124m_block::config::parameters::ModelParameters) {
    let audit = zkie_core::pcs::whir::research_parameter_audit();
    assert!(!audit.is_empty());
    assert!(audit
        .iter()
        .all(|a| a.version == 1 && a.security_bits == p.security && a.pow_bits == p.pow));
    eprintln!("pcs_parameter_audit={audit:?}");
}

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn real_60_independent_bucket_model() {
    let memory = |label: &str| {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            let lines: Vec<_> = status
                .lines()
                .filter(|l| l.starts_with("VmRSS:") || l.starts_with("VmHWM:"))
                .collect();
            eprintln!("memory_stage={label} {lines:?}");
        }
    };
    use std::time::Instant;
    use zkie_gpt2_124m_block::model::block::{Gpt2Block, Statement};
    let (p, input) = published_fixture();
    eprintln!(
        "pcs_instance_parameters security={} pow={} threads={}",
        p.security,
        p.pow,
        p.resources.threads()
    );
    let length = input.0.len();
    let bucket = [16usize, 64, 512]
        .into_iter()
        .find(|&t| t >= length)
        .unwrap();
    let init = Instant::now();
    let m = Gpt2Block::new(&p, input.0.len()).unwrap();
    eprintln!("selected_model_init={:?}", init.elapsed());
    assert_eq!(m.bucket(), bucket);
    assert_eq!(m.initialized_buckets(), [bucket]);
    #[cfg(feature = "research-test-hooks")]
    eprintln!("mlp_output_contract={:?}", m.research_mlp_output_contract());
    #[cfg(feature = "research-test-hooks")]
    eprintln!("residual_contract_t64={:?}", m.research_residual_contract());
    assert_eq!(
        m.actual_domains(),
        (
            16 * bucket * bucket,
            p.table.len().next_power_of_two(),
            p.table.len().next_power_of_two()
        )
    );
    eprintln!(
        "initialized_buckets={:?} query_table_multiplicity={:?}",
        m.initialized_buckets(),
        m.actual_domains()
    );
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let t = Instant::now();
    let c = m.commit().unwrap();
    eprintln!(
        "independent_bucket_commit={:?} bucket={} metrics={:?}",
        t.elapsed(),
        c.bucket(),
        zkie_core::metrics::snapshot()
    );
    eprintln!("commit_domains={:?}", zkie_core::metrics::domain_snapshot());
    eprintln!("commit_scopes={:?}", zkie_core::metrics::scoped_snapshot());
    memory("after_commit");
    std::fs::write(
        std::env::var("ZKIE_PUBLISHED_COMMITMENT").unwrap(),
        c.to_public_bytes().unwrap(),
    )
    .unwrap();
    std::fs::write(std::env::var("ZKIE_PUBLISHED_ID").unwrap(), c.identity().0).unwrap();
    zkie_core::metrics::reset();
    let t = Instant::now();
    let ctx = m.inference(&input, &c).unwrap();
    eprintln!("independent_bucket_inference={:?}", t.elapsed());
    #[cfg(feature = "research-test-hooks")]
    {
        let (_, w) = ctx
            .for_request(&m.request_key(&input, &c).unwrap())
            .unwrap();
        assert_eq!(
            w.research_gelu_output(input.0.len()),
            read(Path::new(&std::env::var("ZKIE_GELU_REFERENCE").unwrap()))
        );
        eprintln!("gelu_independent_reference_equal={}", bucket * 3072);
        if let Ok(dir) = std::env::var("ZKIE_STAGE_REFERENCE") {
            for (name, values) in w.research_stages(input.0.len()) {
                let mut reference = read(&Path::new(&dir).join(format!("{name}.i64le")));
                if name == "score" {
                    // Raw scores against padding keys are not consumed. The
                    // archived T64 oracle contains captured rows 60..64 there,
                    // while the request pads its input with zero. Compare all
                    // active L*L scores; canonicalize only declared padding.
                    for h in 0..12 {
                        for row in 0..bucket {
                            if row >= length {
                                reference
                                    [(h * bucket + row) * bucket..(h * bucket + row + 1) * bucket]
                                    .fill(0);
                            } else {
                                reference[(h * bucket + row) * bucket + length
                                    ..(h * bucket + row + 1) * bucket]
                                    .fill(0);
                            }
                        }
                    }
                }
                assert_eq!(values.len(), reference.len(), "stage {name} shape");
                if let Some(index) = values.iter().zip(&reference).position(|(a, b)| a != b) {
                    panic!(
                        "stage {name} first mismatch at {index}: actual={} expected={}",
                        values[index], reference[index]
                    );
                }
                eprintln!("stage_reference_equal={name} elements={}", values.len());
            }
        }
    }

    eprintln!("inference_metrics={:?}", zkie_core::metrics::snapshot());
    eprintln!(
        "inference_scopes={:?}",
        zkie_core::metrics::scoped_snapshot()
    );
    let mut other = input.clone();
    other.0.truncate(16);
    assert!(m.request_key(&other, &c).is_err());
    let mut shorter = input.clone();
    shorter.0.truncate(length - 1);
    assert!(m.prove(&shorter, &c, Some(&ctx)).is_err());
    zkie_core::metrics::reset();
    let t = Instant::now();
    zkie_engine::execution::claims::diagnostics::start();
    #[cfg(feature = "research-test-hooks")]
    if let Ok(cap) = std::env::var("ZKIE_GLOBAL_STACKING_ONLY") {
        let (output, witness) = ctx
            .for_request(&m.request_key(&input, &c).unwrap())
            .unwrap();
        m.research_global_stacking(&input, output, witness, &c, cap.parse().unwrap())
            .unwrap();
        return;
    }
    let (out, proof) = m.prove(&input, &c, Some(&ctx)).unwrap();
    eprintln!(
        "engine_claims_prove={:?}",
        zkie_engine::execution::claims::diagnostics::finish()
    );
    eprintln!(
        "independent_bucket_prove={:?} metrics={:?}",
        t.elapsed(),
        zkie_core::metrics::snapshot()
    );
    eprintln!("prove_domains={:?}", zkie_core::metrics::domain_snapshot());
    eprintln!("prove_scopes={:?}", zkie_core::metrics::scoped_snapshot());
    memory("after_prove");
    assert_eq!(
        out.0,
        read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()))
    );
    let bytes = proof.to_bytes().unwrap();
    #[cfg(feature = "research-test-hooks")]
    {
        let sizes = proof.research_serialization_sizes(false).unwrap();
        assert_eq!(sizes.total(), bytes.len() as u64);
        eprintln!("serialization_categories={sizes:?}");
    }
    std::fs::write(std::env::var("ZKIE_PUBLISHED_PROOF").unwrap(), &bytes).unwrap();
    let registry = zkie_engine::execution::publication::ApprovedBuckets::new(
        zkie_gpt2_124m_block::config::buckets::bucket_set().unwrap(),
        &[(bucket, c.identity())],
    )
    .unwrap();
    let t = Instant::now();
    zkie_core::metrics::reset();
    let v = Gpt2Block::verifier_for_request(&p, &c.public(), &registry, length).unwrap();
    eprintln!(
        "verifier_init={:?} metrics={:?}",
        t.elapsed(),
        zkie_core::metrics::snapshot()
    );
    assert!(Gpt2Block::verifier_for_request(&p, &c.public(), &registry, 16).is_err());
    let statement = Statement {
        input: input.clone(),
        output: out.clone(),
    };
    let t = Instant::now();
    zkie_core::metrics::reset();
    v.verify(&statement, &c.public(), &proof).unwrap();
    eprintln!(
        "independent_bucket_verify={:?} proof_bytes={} metrics={:?}",
        t.elapsed(),
        bytes.len(),
        zkie_core::metrics::snapshot()
    );
    eprintln!("verify_domains={:?}", zkie_core::metrics::domain_snapshot());
    eprintln!("verify_scopes={:?}", zkie_core::metrics::scoped_snapshot());
    eprintln!("node_timings={:?} dag={:?}", m.timings(), c.dag_id());
    eprintln!("verifier_node_timings={:?}", v.timings());
    memory("after_verify_before_controls");
    if let Ok(path) = std::env::var("ZKIE_PREVIOUS_BLOCK_PROOF") {
        match zkie_gpt2_124m_block::model::block::Proof::from_bytes(&std::fs::read(path).unwrap()) {
            Ok(old) => assert!(v.verify(&statement, &c.public(), &old).is_err()),
            Err(_) => (), // Explicit protocol-format version mismatch is rejection.
        }
        eprintln!("previous_round_proof_binding=rejected");
    }

    let contract = m.io_contract();
    let active = &out.0[..length * 768];
    eprintln!("block_io_contract={contract:?} static_entails_next_input={} observed_min={} observed_max={} sample_fits_next_input={}",
        contract.guarantees_same_input_range(), active.iter().min().unwrap(), active.iter().max().unwrap(),
        active.iter().all(|&x| x >= contract.input_min && x <= contract.input_max));
    let mut changed_input = input.clone();
    changed_input.0[0][0] += 1;
    assert!(v
        .verify(
            &Statement {
                input: changed_input,
                output: out.clone()
            },
            &c.public(),
            &proof
        )
        .is_err());
    let mut changed_output = out.clone();
    changed_output.0[0] += 1;
    assert!(v
        .verify(
            &Statement {
                input: input.clone(),
                output: changed_output
            },
            &c.public(),
            &proof
        )
        .is_err());
    #[cfg(feature = "research-test-hooks")]
    {
        let mut bad_scale =
            Gpt2Block::verifier_for_request(&p, &c.public(), &registry, length).unwrap();
        let mut bad_ln2_scale =
            Gpt2Block::verifier_for_request(&p, &c.public(), &registry, length).unwrap();
        bad_ln2_scale.research_wrong_ln2_scale();
        assert!(bad_ln2_scale
            .verify(&statement, &c.public(), &proof)
            .is_err());
        let mut omitted_input_verifier =
            Gpt2Block::verifier_for_request(&p, &c.public(), &registry, length).unwrap();
        omitted_input_verifier.research_omit_residual_input();
        assert!(omitted_input_verifier
            .verify(&statement, &c.public(), &proof)
            .is_err());
        bad_scale.research_wrong_residual_scale();
        assert!(bad_scale.verify(&statement, &c.public(), &proof).is_err());
        eprintln!(
            "residual_wrong_input_omitted_x_missing_projection_and_applicable_scale_or_reciprocal_config=rejected"
        );
    }
    let mut shorter_statement = Statement {
        input: shorter,
        output: out.clone(),
    };
    assert!(v.verify(&shorter_statement, &c.public(), &proof).is_err());
    shorter_statement.input = input.clone();
    shorter_statement.output.0[1] = 1;
    assert!(v.verify(&shorter_statement, &c.public(), &proof).is_err());
    assert!(out.0[length * 768..].iter().all(|&x| x == 0));
    let mut padded = out;
    padded.0[length * 768] = 1;
    assert!(v
        .verify(
            &Statement {
                input,
                output: padded
            },
            &c.public(),
            &proof
        )
        .is_err());
    #[cfg(feature = "research-test-hooks")]
    {
        use zkie_gpt2_124m_block::model::block::Proof;
        let mut controls: Vec<fn(&mut Proof)> = vec![
            Proof::research_wrong_residual2_skip,
            Proof::research_omit_residual2_branch,
            Proof::research_wrong_residual2_merge,
            Proof::research_omit_mlp_output,
            Proof::research_omit_mlp_output_relation,
            Proof::research_omit_gelu_merge,
            Proof::research_wrong_gelu_index,
            Proof::research_wrong_gelu_rounding,
            Proof::research_omit_gelu,
            Proof::research_omit_gelu_chunk,
            Proof::research_omit_mlp,
            Proof::research_omit_mlp_relation,
            Proof::research_omit_ln2,
            Proof::research_wrong_bucket,
            Proof::research_wrong_publication,
            Proof::research_wrong_c,
            Proof::research_wrong_mask,
            Proof::research_wrong_exp,
            Proof::research_omit_score,
            Proof::research_wrong_score_opening,
            Proof::research_wrong_value_view,
            Proof::research_omit_score_range,
            Proof::research_wrong_score_claim,
            Proof::research_wrong_range_claim,
            Proof::research_wrong_lookup_index,
            Proof::research_omit_normalization,
            Proof::research_omit_projection,
            Proof::research_wrong_projection_floor,
            Proof::research_omit_projection_view,
            Proof::research_omit_projection_linear,
            Proof::research_omit_attention,
            Proof::research_omit_value_range,
            Proof::research_wrong_p_merge,
            Proof::research_omit_p_merge,
            Proof::research_omit_p_reduction,
        ];
        controls.extend([
            Proof::research_omit_ln2_floor,
            Proof::research_wrong_ln2_merge,
            Proof::research_wrong_ln2_remainder,
            Proof::research_wrong_ln2_input_root,
            Proof::research_wrong_ln2_a,
            Proof::research_wrong_ln2_b,
        ]);
        eprintln!("proof_mutation_controls={}", controls.len());
        for (control_index, mutate) in controls.into_iter().enumerate() {
            eprintln!("proof_control_index={control_index}");
            let mut bad = Proof::from_bytes(&bytes).unwrap();
            mutate(&mut bad);
            assert!(v.verify(&statement, &c.public(), &bad).is_err());
        }
        use zkie_core::protocols::division::constant_floor::Rounding;
        for which in 0..6 {
            let mut bad = p.clone();
            match which {
                0 => bad.ln1_precision.requantization = Rounding::NearestTiesPositiveInfinity,
                1 => bad.ln2_precision.requantization = Rounding::NearestTiesPositiveInfinity,
                2 => bad.shared_rescale_rounding = Rounding::Floor,
                3 => bad.output_rescale_rounding = Rounding::Floor,
                4 => bad.softmax_rounding = Rounding::Floor,
                _ => bad.gelu_precision.rounding = Rounding::Floor,
            }
            assert!(
                Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err(),
                "rounding instance {which}"
            );
        }
        eprintln!("instance_rounding_binding_controls=6 rejected");
        let mut wrong_range_strategy = p.clone();
        wrong_range_strategy.softmax_range_chunk_bits = 0;
        assert!(Gpt2Block::verifier(&wrong_range_strategy, &c.public(), c.identity()).is_err());
        eprintln!("chunk_range_configuration_binding=rejected");
        for choice in 0..5 {
            let mut wrong = p.clone();
            let bits = zkie_core::protocols::range::strategy::Strategy::Bits;
            match choice {
                0 => wrong.gelu_precision.range_strategy = bits,
                1 => wrong.operand_range_strategy = bits,
                2 => wrong.output_range_strategy = bits,
                3 => wrong.ln1_precision.range_strategy = bits,
                _ => wrong.ln2_precision.range_strategy = bits,
            };
            assert!(Gpt2Block::verifier(&wrong, &c.public(), c.identity()).is_err());
        }
        eprintln!("general_range_instance_binding=5 rejected");

        let mut other_layer = p.clone();
        other_layer.layer_index = 1;
        assert!(Gpt2Block::verifier(&other_layer, &c.public(), c.identity()).is_err());
        eprintln!("layer_publication_binding=rejected");
        let mut bad = p.clone();
        bad.gelu_precision.output_fraction_bits = 16;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.gelu_table[1] += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_output_weights[0] += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_output_bias[0] += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_output_precision.bias_fraction_bits += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_output_precision.input_fraction_bits += 1;
        assert!(Gpt2Block::new(&bad, length).is_err());
        let mut bad = p.clone();
        bad.mlp_weights[0] += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_bias[0] += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_precision.bias_fraction_bits += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_precision.output_fraction_bits += 1;
        assert!(Gpt2Block::new(&bad, length).is_err());
        let mut bad_ln2_gamma = p.clone();
        bad_ln2_gamma.ln2_gamma[0] += 1;
        assert!(Gpt2Block::verifier(&bad_ln2_gamma, &c.public(), c.identity()).is_err());
        let mut bad_ln2_beta = p.clone();
        bad_ln2_beta.ln2_beta[0] += 1;
        assert!(Gpt2Block::verifier(&bad_ln2_beta, &c.public(), c.identity()).is_err());
        let mut bad_ln2_config = p.clone();
        bad_ln2_config.ln2_precision.input_bits += 1;
        // Normalization-derived bound is independent of input width; the
        // changed instance is nevertheless incompatible with the publication.
        assert!(Gpt2Block::verifier(&bad_ln2_config, &c.public(), c.identity()).is_err());
        let mut invalid_ln2_config = p.clone();
        invalid_ln2_config.ln2_precision.input_bits = 1;
        assert!(Gpt2Block::new(&invalid_ln2_config, statement.input.0.len()).is_err());
        let mut bad_table = p.clone();
        let middle = bad_table.table.len() / 2;
        bad_table.table[middle] += 1;
        assert!(Gpt2Block::new(&bad_table, statement.input.0.len()).is_err());
        assert!(Gpt2Block::verifier(&bad_table, &c.public(), c.identity()).is_err());
        let mut wrong_clip = p.clone();
        wrong_clip.exp_clip_magnitude = if p.exp_clip_magnitude == 12 { 16 } else { 12 };
        assert!(Gpt2Block::new(&wrong_clip, statement.input.0.len()).is_err());
        assert!(Gpt2Block::verifier(&wrong_clip, &c.public(), c.identity()).is_err());
        eprintln!("exp_clip_instance_binding=rejected");
        let mut bad_probability_bits = p.clone();
        bad_probability_bits.probability_bits = if p.probability_bits == 15 { 14 } else { 15 };
        assert!(Gpt2Block::verifier(&bad_probability_bits, &c.public(), c.identity()).is_err());
        if let (Ok(peer_bits), Ok(peer_table), Ok(peer_numeric)) = (
            std::env::var("ZKIE_CROSS_BITS"),
            std::env::var("ZKIE_CROSS_TABLE"),
            std::env::var("ZKIE_CROSS_NUMERIC"),
        ) {
            use sha2::{Digest, Sha256};
            let mut peer = p.clone();
            peer.probability_bits = peer_bits.parse().unwrap();
            peer.output_precision =
                zkie_gpt2_124m_block::config::precision::output_projection_natural(
                    peer.probability_bits,
                )
                .unwrap();
            peer.output_bias = read(&Path::new(&peer_numeric).join("bias.i64le"));
            peer.table = read(Path::new(&peer_table));
            let mut h = Sha256::new();
            for value in &peer.table {
                h.update(value.to_le_bytes());
            }
            peer.table_digest = h.finalize().into();
            let peer_model = Gpt2Block::new(&peer, statement.input.0.len()).unwrap();
            let peer_c = peer_model.commit().unwrap();
            assert_ne!(peer_c.dag_id(), c.dag_id());
            let peer_v = Gpt2Block::verifier(&peer, &peer_c.public(), peer_c.identity()).unwrap();
            assert!(peer_v.verify(&statement, &peer_c.public(), &proof).is_err());
            eprintln!("cross_probability_config_proof=rejected");
        }
        let mut bad_precision = p.clone();
        bad_precision.output_precision.rescale_shift = 4;
        assert!(Gpt2Block::new(&bad_precision, statement.input.0.len()).is_err());
        assert!(Gpt2Block::verifier(&bad_precision, &c.public(), c.identity()).is_err());
        if let Ok(peer_dir) = std::env::var("ZKIE_PROJECTION_PEER") {
            let mut peer = p.clone();
            let q7 = p.output_precision.rescale_shift != 0;
            peer.output_precision = if q7 {
                zkie_gpt2_124m_block::config::precision::output_projection_q51_q7()
            } else {
                zkie_gpt2_124m_block::config::precision::output_projection_q51()
            };
            peer.output_weights = read(&Path::new(&peer_dir).join(if q7 {
                "weight-q7.i64le"
            } else {
                "weight-q12.i64le"
            }));
            assert!(Gpt2Block::verifier(&peer, &c.public(), c.identity()).is_err());
            eprintln!("cross_precision_and_weights_verifier=rejected");
        }
        let mut bad_params = p.clone();
        bad_params.output_weights[0] += 1;
        assert!(Gpt2Block::verifier(&bad_params, &c.public(), c.identity()).is_err());
        let mut bad_params = p.clone();
        bad_params.output_bias[0] += 1;
        assert!(Gpt2Block::verifier(&bad_params, &c.public(), c.identity()).is_err());
        let mut bad_c = c.public();
        bad_c.research_wrong_identity();
        assert!(v.verify(&statement, &bad_c, &proof).is_err());
        eprintln!(
            "selected_ln2_controls_wrong_weights_config_and_existing_negative_controls=rejected"
        );
    }
    for (security, pow) in [(p.security + 1, p.pow), (p.security, p.pow + 1)] {
        let mut incompatible = p.clone();
        incompatible.security = security;
        incompatible.pow = pow;
        assert!(Gpt2Block::verifier(&incompatible, &c.public(), c.identity()).is_err());
    }
    eprintln!("pcs_parameter_binding_controls=2 rejected");
    #[cfg(feature = "research-test-hooks")]
    check_pcs_parameters(&p);
    memory("after_negative_controls");
    eprintln!(
        "reference_equal={} wrong_length_output_padding_cross_context=rejected",
        bucket * 768
    );
}

#[test]
#[ignore = "requires saved independent bucket proof and captured GPT-2 fixture"]
fn independent_bucket_saved_proof_verifier() {
    use zkie_engine::execution::publication::BucketCommitment;
    use zkie_gpt2_124m_block::model::{
        block::{Gpt2Block, Proof},
        block::{Output, Statement},
    };
    let (p, input) = published_fixture();
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let m = Gpt2Block::new(&p, input.0.len()).unwrap();
    let id: [u8; 32] = std::fs::read(std::env::var("ZKIE_PUBLISHED_ID").unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let c = m
        .read_public_commitments(
            &std::fs::read(std::env::var("ZKIE_PUBLISHED_COMMITMENT").unwrap()).unwrap(),
            BucketCommitment(id),
        )
        .unwrap();
    let registry = zkie_engine::execution::publication::ApprovedBuckets::new(
        zkie_gpt2_124m_block::config::buckets::bucket_set().unwrap(),
        &[(m.bucket(), BucketCommitment(id))],
    )
    .unwrap();
    assert_eq!(
        zkie_core::metrics::snapshot()
            .iter()
            .find(|v| v.0 == "pcs_commit")
            .unwrap()
            .1,
        0
    );
    eprintln!("saved_publication_loaded_without_recommit=true");
    let v = Gpt2Block::verifier_for_request(&p, &c, &registry, input.0.len()).unwrap();
    let static_commits = zkie_core::metrics::snapshot()
        .iter()
        .find(|v| v.0 == "pcs_commit")
        .unwrap()
        .1;
    // Diagnostic only: native Linear chunk counts depend on the selected bucket.
    // Static roots are authenticated by the actual verifier, not by a T64 count.
    eprintln!("projection_and_mlp_static_authentication_commitments={static_commits}");
    let saved_bytes = std::fs::read(std::env::var("ZKIE_PUBLISHED_PROOF").unwrap()).unwrap();
    #[cfg(feature = "research-test-hooks")]
    if std::env::var("ZKIE_AUDIT_LEGACY").as_deref() == Ok("1") {
        assert!(Proof::from_bytes(&saved_bytes).is_err());
        let legacy = Proof::research_from_legacy_bytes(&saved_bytes).unwrap();
        let sizes = legacy.research_serialization_sizes(true).unwrap();
        assert_eq!(sizes.total(), saved_bytes.len() as u64);
        eprintln!(
            "legacy_serialization_categories={sizes:?} proof_bytes={}",
            saved_bytes.len()
        );
        return;
    }
    let proof = Proof::from_bytes(&saved_bytes).unwrap();
    let output = Output(read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap())));
    v.verify(
        &Statement {
            input: input.clone(),
            output: output.clone(),
        },
        &c.public(),
        &proof,
    )
    .unwrap();
    #[cfg(feature = "research-test-hooks")]
    check_pcs_parameters(&p);
    #[cfg(feature = "research-test-hooks")]
    if std::env::var("ZKIE_REPLAY_CONTROLS").as_deref() == Ok("1") {
        let statement = Statement {
            input: input.clone(),
            output: output.clone(),
        };
        let bytes = saved_bytes.clone();
        let mut controls: Vec<fn(&mut Proof)> = vec![
            Proof::research_wrong_residual2_skip,
            Proof::research_omit_residual2_branch,
            Proof::research_wrong_residual2_merge,
            Proof::research_omit_mlp_output,
            Proof::research_omit_mlp_output_relation,
            Proof::research_omit_gelu_merge,
            Proof::research_wrong_gelu_index,
            Proof::research_wrong_gelu_rounding,
            Proof::research_omit_gelu,
            Proof::research_omit_gelu_chunk,
            Proof::research_omit_mlp,
            Proof::research_omit_mlp_relation,
            Proof::research_omit_ln2,
            Proof::research_wrong_bucket,
            Proof::research_wrong_publication,
            Proof::research_wrong_c,
            Proof::research_wrong_mask,
            Proof::research_wrong_exp,
            Proof::research_omit_score,
            Proof::research_wrong_score_opening,
            Proof::research_wrong_value_view,
            Proof::research_omit_score_range,
            Proof::research_wrong_score_claim,
            Proof::research_wrong_range_claim,
            Proof::research_wrong_lookup_index,
            Proof::research_omit_normalization,
            Proof::research_omit_projection,
            Proof::research_wrong_projection_floor,
            Proof::research_omit_projection_view,
            Proof::research_omit_projection_linear,
            Proof::research_omit_attention,
            Proof::research_omit_value_range,
            Proof::research_wrong_p_merge,
            Proof::research_omit_p_merge,
            Proof::research_omit_p_reduction,
        ];
        controls.extend([
            Proof::research_omit_ln2_floor,
            Proof::research_wrong_ln2_merge,
            Proof::research_wrong_ln2_remainder,
            Proof::research_wrong_ln2_input_root,
            Proof::research_wrong_ln2_a,
            Proof::research_wrong_ln2_b,
        ]);
        eprintln!("proof_mutation_controls={}", controls.len());
        for (control_index, mutate) in controls.into_iter().enumerate() {
            eprintln!("proof_control_index={control_index}");
            let mut bad = Proof::from_bytes(&bytes).unwrap();
            mutate(&mut bad);
            assert!(v.verify(&statement, &c.public(), &bad).is_err());
        }
    }
    eprintln!("independent_bucket_saved_proof_verified");
}

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn projection_precision_budget_changes_dag() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, input) = published_fixture();
    let model = Gpt2Block::new(&p, input.0.len()).unwrap();
    let c = model.commit().unwrap();
    let mut other = p.clone();
    other.output_precision.quality_budget_numerator += 1;
    let next = Gpt2Block::new(&other, input.0.len())
        .unwrap()
        .commit()
        .unwrap();
    assert_ne!(next.dag_id(), c.dag_id());
    assert!(Gpt2Block::verifier(&other, &c.public(), c.identity()).is_err());
}

#[test]
#[ignore = "requires captured GPT-2 fixture; 512 is inference only"]
fn independent_bucket_basic_16_and_512() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, original) = published_fixture();
    let reference = read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()));
    for (length, bucket, domains) in [
        (
            16usize,
            16usize,
            (
                4096usize,
                p.table.len().next_power_of_two(),
                p.table.len().next_power_of_two(),
            ),
        ),
        (
            65usize,
            512usize,
            (
                4194304usize,
                p.table.len().next_power_of_two(),
                p.table.len().next_power_of_two(),
            ),
        ),
    ] {
        let mut input = original.clone();
        input.0.resize(length, vec![0; 768]);
        if bucket == 512 && p.probability_bits == 10 {
            assert!(matches!(Gpt2Block::new(&p, length), Err("invalid budget")));
            eprintln!("bucket=512 q10_rejected=invalid budget");
            continue;
        }
        let model = Gpt2Block::new(&p, length).unwrap();
        assert_eq!(model.initialized_buckets(), [bucket]);
        #[cfg(feature = "research-test-hooks")]
        eprintln!(
            "mlp_output_contract_t{bucket}={:?}",
            model.research_mlp_output_contract()
        );
        #[cfg(feature = "research-test-hooks")]
        eprintln!(
            "residual_contract_t{bucket}={:?}",
            model.research_residual_contract()
        );
        assert_eq!(model.actual_domains(), domains);
        zkie_core::metrics::reset();
        let c = model.commit().unwrap();
        assert_eq!(c.bucket(), bucket);
        let ctx = model.inference(&input, &c).unwrap();
        let output = &ctx
            .for_request(&model.request_key(&input, &c).unwrap())
            .unwrap()
            .0
             .0;
        for i in 0..bucket {
            for d in 0..768 {
                let v = output[i * 768 + d];
                if i < length.min(60) {
                    assert_eq!(v, reference[i * 768 + d]);
                }
                if i >= length {
                    assert_eq!(v, 0);
                }
            }
        }
        eprintln!("bucket={bucket} length={length} domains={domains:?} initialized={:?} commit_and_inference=ok 512_proof_not_run", model.initialized_buckets());
    }
}

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn block_16_component_pipeline_roundtrip() {
    use zkie_engine::execution::publication::ApprovedBuckets;
    use zkie_gpt2_124m_block::model::block::{Gpt2Block, Statement};
    let (parameters, mut input) = published_fixture();
    input.0.truncate(16);
    let model = Gpt2Block::new(&parameters, 16).unwrap();
    let commitments = model.commit().unwrap();
    let execution = model.inference(&input, &commitments).unwrap();
    zkie_engine::execution::claims::diagnostics::start();
    let (output, proof) = model.prove(&input, &commitments, Some(&execution)).unwrap();
    eprintln!(
        "engine_claims_prove={:?}",
        zkie_engine::execution::claims::diagnostics::finish()
    );
    let registry = ApprovedBuckets::new(
        zkie_gpt2_124m_block::config::buckets::bucket_set().unwrap(),
        &[(16, commitments.identity())],
    )
    .unwrap();
    let verifier = Gpt2Block::verifier_for_request(
        &parameters,
        &commitments.public(),
        &registry,
        input.0.len(),
    )
    .unwrap();
    verifier
        .verify(&Statement { input, output }, &commitments.public(), &proof)
        .unwrap();
}

#[test]
#[ignore = "requires real table and projection weights at an unsafe natural precision"]
fn unsafe_natural_precision_is_rejected() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, input) = published_fixture();
    assert!(p.probability_bits >= 16 && p.probability_bits < 20);
    match Gpt2Block::new(&p, input.0.len()) {
        Ok(_) => panic!("unsafe natural projection accepted"),
        Err(error) => eprintln!("unsafe_natural_precision_rejected={error}"),
    }
}

#[test]
#[ignore = "requires the real Q10 table and captured weights"]
fn q10_512_bucket_tolerance_is_rejected() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, _) = published_fixture();
    assert_eq!(p.probability_bits, 10);
    match Gpt2Block::new(&p, 65) {
        Ok(_) => panic!("unsafe normalization tolerance accepted"),
        Err(error) => eprintln!("q10_512_rejected={error}"),
    }
}

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn mlp_output_compute_reference() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, input) = published_fixture();
    let m = Gpt2Block::new(&p, input.0.len()).unwrap();
    let c = m.commit().unwrap();
    let ctx = m.inference(&input, &c).unwrap();
    assert_eq!(
        ctx.for_request(&m.request_key(&input, &c).unwrap())
            .unwrap()
            .0
             .0,
        read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()))
    );
}

#[test]
#[ignore = "requires preserved Step 4.2.12 proof bytes"]
fn archived_rne_block_proof_is_rejected() {
    let bytes = std::fs::read(std::env::var("ZKIE_OLD_RNE_BLOCK_PROOF").unwrap()).unwrap();
    assert!(zkie_gpt2_124m_block::model::block::Proof::from_bytes(&bytes).is_err());
}

#[test]
#[ignore = "requires captured GPT-2 fixture; no full proof"]
fn score_range_instance_binding_and_reference() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, input) = published_fixture();
    let model = Gpt2Block::new(&p, input.0.len()).unwrap();
    let c = model.commit().unwrap();
    let ctx = model.inference(&input, &c).unwrap();
    let output = &ctx
        .for_request(&model.request_key(&input, &c).unwrap())
        .unwrap()
        .0
         .0;
    assert_eq!(
        *output,
        read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()))
    );
    let mut changed = p.clone();
    changed.score_operand_bits = if p.score_operand_bits == 29 { 28 } else { 29 };
    let other = Gpt2Block::new(&changed, input.0.len()).unwrap();
    let c2 = other.commit().unwrap();
    assert_ne!(c.dag_id(), c2.dag_id());
    assert!(Gpt2Block::verifier(&changed, &c.public(), c.identity()).is_err());
    let mut margin_changed = p.clone();
    margin_changed.softmax_c_extra -= 1;
    let margin_model = Gpt2Block::new(&margin_changed, input.0.len()).unwrap();
    let margin_commitment = margin_model.commit().unwrap();
    assert_ne!(c.dag_id(), margin_commitment.dag_id());
    assert!(Gpt2Block::verifier(&margin_changed, &c.public(), c.identity()).is_err());
    changed.score_operand_bits = 30;
    assert!(Gpt2Block::new(&changed, input.0.len()).is_err());
    eprintln!(
        "configured_score_range_reference_equal={}; configured_width={}",
        output.len(),
        p.score_operand_bits
    );
}

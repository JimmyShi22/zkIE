//! Real Score Model followed by experimental Softmax compute. No proof here.
mod common;
use common::stage_model::Gpt2AttentionScore;
use std::path::Path;
use zkie_engine::Model;
use zkie_gpt2_124m_block::model::block::Input;
use zkie_graph::node::op_node::causal_softmax::{CausalSoftmax, Config, Tables};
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
#[test]
#[ignore = "requires real 64-token score, weight and numerical-reference artifacts"]
fn real_score_to_softmax_inference() {
    let root = std::env::var("ZKIE_QKV_DIR").unwrap();
    let root = Path::new(&root);
    let input = read(&root.join("validation-X.i64le"));
    let w = read(&root.join("validation-W.i64le"));
    let bias = read(&root.join("validation-B.i64le"));
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/batch64-q12.json")).unwrap();
    let values = |key: &str| -> Vec<i64> {
        fixture[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect()
    };
    let input = Input(input.chunks_exact(768).map(|v| v.to_vec()).collect());
    let model = Gpt2AttentionScore::new(values("G"), values("beta"), w, bias, 64, 32, 10).unwrap();
    let commitments = model.commit().unwrap();
    let ctx = model.inference(&input, &commitments).unwrap();
    let (score, _) = ctx
        .for_request(&model.request_key(&input, &commitments).unwrap())
        .unwrap();
    assert_eq!(
        score.0,
        read(Path::new(&std::env::var("ZKIE_SCORE_REFERENCE").unwrap()))
    );
    let nr = std::env::var("ZKIE_SOFTMAX_NUMERIC").unwrap();
    let nr = Path::new(&nr);
    for (bits, digest) in [
        (
            10,
            "7f1b0f9f0a5a24cb2c506f327245fa8b7e48e98a8369781f280b3a556420c089",
        ),
        (
            12,
            "d20aa4fefc144ce9a98b53a282376a6220f25c0c3b35d0cda6f2299752f57f70",
        ),
        (
            14,
            "8418ce9061aec687d30340410940565b60dce197c369d262dcba4c2c238d74b2",
        ),
    ] {
        let table = read(&nr.join(format!("exp-q{bits}-q20.i64le")));
        let op = CausalSoftmax::new(Config {
            heads: 12,
            tokens: 64,
            score_fraction_bits: 51, score_bound_bits: 60, c_extra: 1i64 << 55,
            range_chunk_bits: 0,
            exp_fraction_bits: bits,
            probability_fraction_bits: 20,
            rounding: zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,            exp_clip_magnitude: 16,
            normalization_tolerance: Config::recommended_tolerance(bits).unwrap(),
            probability_error_budget: Config::required_error_budget(
                bits,
                Config::recommended_tolerance(bits).unwrap(),
            )
            .unwrap(),
            output_table_sha256: hex(digest),
        })
        .unwrap();
        let (out, w) = op.compute(&score.0, Tables { output: &table }).unwrap();
        assert_eq!(w.c, read(&nr.join(format!("C-q{bits}-q51.i64le"))));
        assert_eq!(out.0, read(&nr.join(format!("P-q{bits}-q20.i64le"))));
        eprintln!("score_model_plus_softmax_q{bits}: output=49152 c=768; compute only");
    }
}

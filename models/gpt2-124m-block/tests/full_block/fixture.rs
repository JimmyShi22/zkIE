use super::*;

pub(super) fn published_fixture() -> (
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
        serde_json::from_str(include_str!("../fixtures/batch64-q12.json")).unwrap();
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
pub(super) fn check_pcs_parameters(p: &zkie_gpt2_124m_block::config::parameters::ModelParameters) {
    let audit = zkie_core::pcs::whir::research_parameter_audit();
    assert!(!audit.is_empty());
    assert!(audit
        .iter()
        .all(|a| a.version == 1 && a.security_bits == p.security && a.pow_bits == p.pow));
    eprintln!("pcs_parameter_audit={audit:?}");
}

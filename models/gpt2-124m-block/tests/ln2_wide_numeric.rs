#![cfg(feature = "component-test-support")]
use std::{fs, path::Path};
use zkie_core::pcs::whir::Parameters;
use zkie_gpt2_124m_block::{
    config::ln2_q12_config,
    model::{block::Input, component_test_support::layer_norm::LayerNormComponent},
};
fn read(path: &Path) -> Vec<i64> {
    fs::read(path)
        .unwrap()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
#[test]
#[ignore = "requires captured GPT-2 fixtures"]
fn real_60_ln2_wide_numeric_matches_reference() {
    let dir = std::env::var("ZKIE_LN2_NUMERIC").unwrap();
    let dir = Path::new(&dir);
    let x = read(&dir.join("input-q12.i64le"));
    let gamma = read(&dir.join("gamma-q12.i64le"));
    let beta = read(&dir.join("beta-q12.i64le"));
    let expected = read(&dir.join("output-q12.i64le"));
    let params = Parameters {
        version: 1,
        num_variables: 14,
        security_bits: 32,
        pow_bits: 10,
    };
    let mut ln = LayerNormComponent::new(gamma, beta, params, ln2_q12_config(), 64).unwrap();
    ln.set_execution_resources(
        &zkie_gpt2_124m_block::config::execution::ExecutionConfig { pcs_threads: 16 }
            .resources()
            .unwrap(),
    );
    let c = ln.commit_static().unwrap();
    let input = Input(x.chunks_exact(768).map(|r| r.to_vec()).collect());
    let (output, _) = ln.compute_component(&input, &c).unwrap();
    assert_eq!(
        output.0[..60].iter().flatten().copied().collect::<Vec<_>>(),
        expected[..60 * 768]
    );
}

#[test]
#[ignore = "requires captured GPT-2 fixtures"]
fn ln2_wide_bucket_construction_and_computation() {
    let dir = std::env::var("ZKIE_LN2_NUMERIC").unwrap();
    let dir = Path::new(&dir);
    let x = read(&dir.join("input-q12.i64le"));
    let gamma = read(&dir.join("gamma-q12.i64le"));
    let beta = read(&dir.join("beta-q12.i64le"));
    let expected = read(&dir.join("output-q12.i64le"));
    for tokens in [16usize, 512] {
        let params = Parameters {
            version: 1,
            num_variables: (tokens * 256).trailing_zeros() as usize,
            security_bits: 32,
            pow_bits: 10,
        };
        let mut ln = LayerNormComponent::new(
            gamma.clone(),
            beta.clone(),
            params,
            ln2_q12_config(),
            tokens,
        )
        .unwrap();
        ln.set_execution_resources(
            &zkie_gpt2_124m_block::config::execution::ExecutionConfig { pcs_threads: 16 }
                .resources()
                .unwrap(),
        );
        let c = ln.commit_static().unwrap();
        let valid = tokens.min(60);
        let mut rows: Vec<Vec<i64>> = x
            .chunks_exact(768)
            .take(valid)
            .map(|r| r.to_vec())
            .collect();
        rows.resize(tokens, vec![0; 768]);
        let (output, _) = ln.compute_component(&Input(rows.clone()), &c).unwrap();
        assert_eq!(
            output.0[..valid]
                .iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>(),
            expected[..valid * 768]
        );
        rows[0][0] = 1 << 18;
        assert!(ln.compute_component(&Input(rows), &c).is_err());
    }
}

#[test]
fn ln2_q12_wide_extreme_inputs_are_checked() {
    let params = Parameters {
        version: 1,
        num_variables: 12,
        security_bits: 32,
        pow_bits: 10,
    };
    let mut ln =
        LayerNormComponent::new(vec![4096; 768], vec![0; 768], params, ln2_q12_config(), 16)
            .unwrap();
    ln.set_execution_resources(
        &zkie_gpt2_124m_block::config::execution::ExecutionConfig { pcs_threads: 1 }
            .resources()
            .unwrap(),
    );
    let c = ln.commit_static().unwrap();
    let row: Vec<i64> = (0..768)
        .map(|i| {
            if i % 2 == 0 {
                -(1 << 18)
            } else {
                (1 << 18) - 1
            }
        })
        .collect();
    let mut input = Input(vec![row; 16]);
    let _ = ln.compute_component(&input, &c).unwrap();
    input.0[0][0] = 1 << 18;
    assert!(ln.compute_component(&input, &c).is_err());
}

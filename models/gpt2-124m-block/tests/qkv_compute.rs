//! The real-data forward comparison is opt-in because it needs external weights.
mod common;
use common::stage_model::Gpt2LayerNorm;
use std::path::Path;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_gpt2_124m_block::{
    config::{output_limit, q12_config},
    model::block::Input,
};
use zkie_graph::node::op_node::linear::{Config, Linear, Range};

fn read_i64(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).expect("fixture file");
    assert_eq!(data.len() % 8, 0);
    data.chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[test]
#[ignore = "requires external verified GPT-2 weight fixture"]
fn real_64_ln_and_fused_qkv_match_integer_reference() {
    let dir = std::env::var("ZKIE_QKV_DIR").expect("fixture directory");
    let path = Path::new(&dir);
    let input = read_i64(&path.join("validation-X.i64le"));
    let expected_h = read_i64(&path.join("validation-H.i64le"));
    let weights = read_i64(&path.join("validation-W.i64le"));
    let bias = read_i64(&path.join("validation-B.i64le"));
    let expected_y = read_i64(&path.join("validation-Y.i64le"));
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/batch64-q12.json")).unwrap();
    let vec_i64 = |value: &serde_json::Value| -> Vec<i64> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect()
    };
    let gamma = vec_i64(&fixture["G"]);
    let beta = vec_i64(&fixture["beta"]);
    let rows: Vec<_> = input.chunks_exact(768).map(|x| x.to_vec()).collect();
    let cfg = q12_config();
    let backend = Parameters {
        version: 1,
        num_variables: 14,
        security_bits: 32,
        pow_bits: 10,
    };
    let ln = Gpt2LayerNorm::new(gamma, beta, backend, cfg, 64).unwrap();
    let c = ln.commit().unwrap();
    let input = Input(rows);
    let ctx = ln.inference(&input, &c).unwrap();
    let (h, _) = ctx
        .for_request(&ln.request_key(&input, &c).unwrap())
        .unwrap();
    let h: Vec<_> = h.0.iter().flatten().copied().collect();
    assert_eq!(h, expected_h);
    let limit = output_limit(cfg);
    let weight = Range {
        min: *weights.iter().min().unwrap(),
        max: *weights.iter().max().unwrap(),
    };
    let bias_range = Range {
        min: *bias.iter().min().unwrap(),
        max: *bias.iter().max().unwrap(),
    };
    let linear = Linear::new(Config {
        rows: 64,
        input_features: 768,
        output_features: 2304,
        input_fraction_bits: 12,
        weight_fraction_bits: 12,
        output_fraction_bits: 12,
        quality_budget_numerator: 1,
        quality_budget_denominator: 64,
        input: Range {
            min: -limit,
            max: limit,
        },
        weight,
        bias: bias_range,
    })
    .unwrap();
    let start = std::time::Instant::now();
    let output = linear.compute(&h, &weights, &bias).unwrap();
    eprintln!(
        "linear_compute={:?} accumulator_abs_bound={}",
        start.elapsed(),
        linear.bounds().accumulator_abs
    );
    assert_eq!(output, expected_y);
}

fn eval(
    values: &[zkie_core::pcs::whir::Scalar],
    point: &[zkie_core::pcs::whir::Scalar],
) -> zkie_core::pcs::whir::Scalar {
    let mut a = values.to_vec();
    for &r in point {
        a = a
            .chunks_exact(2)
            .map(|x| x[0] + (x[1] - x[0]) * r)
            .collect();
    }
    assert_eq!(a.len(), 1);
    a[0]
}
fn signed(x: i64) -> zkie_core::pcs::whir::Scalar {
    use zkie_core::pcs::whir::Scalar;
    if x < 0 {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    } else {
        Scalar::new(x as u64)
    }
}
#[test]
fn layer_norm_closes_multiple_virtual_output_claims() {
    use zkie_core::pcs::whir::Scalar;
    use zkie_graph::Claim;
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/batch64-q12.json")).unwrap();
    let vec_i64 = |v: &serde_json::Value| -> Vec<i64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect()
    };
    let gamma = vec_i64(&fixture["G"]);
    let beta = vec_i64(&fixture["beta"]);
    let rows: Vec<_> = fixture["X"]
        .as_array()
        .unwrap()
        .iter()
        .take(2)
        .map(vec_i64)
        .collect();
    let params = Parameters {
        version: 1,
        num_variables: 9,
        security_bits: 32,
        pow_bits: 10,
    };
    let m = Gpt2LayerNorm::new(gamma.clone(), beta.clone(), params, q12_config(), 2).unwrap();
    let c = m.commit().unwrap();
    let input = Input(rows);
    let ctx = m.inference(&input, &c).unwrap();
    let (h, _) = ctx
        .for_request(&m.request_key(&input, &c).unwrap())
        .unwrap();
    let mut claims = Vec::new();
    for chunk in 0..3 {
        let table: Vec<_> =
            h.0.iter()
                .flat_map(|row| {
                    row[chunk * 256..(chunk + 1) * 256]
                        .iter()
                        .copied()
                        .map(signed)
                })
                .collect();
        claims.push(
            [3u64, 7]
                .into_iter()
                .map(|x| {
                    let point = vec![Scalar::new(x); 9];
                    Claim {
                        value: eval(&table, &point),
                        point,
                    }
                })
                .collect::<Vec<_>>(),
        );
    }
    let proof = m.prove_output_claims(&input, &c, &ctx, &claims).unwrap();
    let verifier =
        Gpt2LayerNorm::verifier(gamma, beta, params, q12_config(), 2, c.dag_id()).unwrap();
    verifier
        .verify_output_claims(&input, &c.public(), &proof, &claims)
        .unwrap();
    claims[1][0].value += Scalar::new(1);
    assert!(verifier
        .verify_output_claims(&input, &c.public(), &proof, &claims)
        .is_err());
}

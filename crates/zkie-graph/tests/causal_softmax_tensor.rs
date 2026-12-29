//! Small tensor-level node test. Full Model and real 64-token acceptance are separate.
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::causal_softmax::{proof, CausalSoftmax, Config, Tables};
fn b(n: usize) -> Backend {
    use std::sync::{Arc, OnceLock};
    static POOL: OnceLock<Arc<rayon::ThreadPool>> = OnceLock::new();
    let pool = POOL
        .get_or_init(|| {
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(16)
                    .build()
                    .unwrap(),
            )
        })
        .clone();
    let mut backend = Backend::new(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    backend.set_execution_pool(pool);
    backend
}
fn hex(s: &str) -> [u8; 32] {
    let mut out = [0; 32];
    for (i, c) in s.as_bytes().chunks_exact(2).enumerate() {
        out[i] = u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap();
    }
    out
}
fn read(dir: &str, f: u8) -> Vec<i64> {
    std::fs::read(format!("{dir}/exp-q{f}-q20.i64le"))
        .unwrap()
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
fn table_root(
    b: &Backend,
    t: &[i64],
) -> (
    zkie_core::pcs::whir::Commitment,
    zkie_core::pcs::whir::ProverData,
) {
    let mut s: Vec<_> = t.iter().copied().map(signed).collect();
    s.resize(1 << b.num_variables(), Scalar::new(0));
    b.commit(&s, &mut b.context()).unwrap()
}
#[test]
#[ignore = "requires generated real EXP tables"]
fn tensor_node_all_precisions() {
    let dir = std::env::var("ZKIE_SOFTMAX_NUMERIC").unwrap();
    let rows = b(5);
    let tensor = b(8);
    let scores: Vec<i64> = (0..256)
        .map(|i| ((i * 13 % 65) as i64 - 32) * (1i64 << 45))
        .collect();
    let scalars: Vec<_> = scores.iter().copied().map(signed).collect();
    let (sr, sd) = tensor.commit(&scalars, &mut tensor.context()).unwrap();
    let mask: Vec<_> = (0..256)
        .map(|i| Scalar::new(u64::from(i % 8 <= i / 8 % 8)))
        .collect();
    let (mr, _) = tensor.commit(&mask, &mut tensor.context()).unwrap();
    for (f, digest) in [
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
        let output = read(&dir, f);
        let outwide = b(output.len().next_power_of_two().trailing_zeros() as usize);
        let (ot, odata) = table_root(&outwide, &output);
        let cfg = Config {
            heads: 4,
            tokens: 8,
            score_fraction_bits: 51, score_bound_bits: 60, c_extra: 1i64 << 55,
            range_chunk_bits: 0,
            exp_fraction_bits: f,
            probability_fraction_bits: 20,
            rounding: zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,            exp_clip_magnitude: 16,
            normalization_tolerance: Config::recommended_tolerance(f).unwrap(),
            probability_error_budget: Config::required_error_budget(
                f,
                Config::recommended_tolerance(f).unwrap(),
            )
            .unwrap(),
            output_table_sha256: hex(digest),
        };
        let node = CausalSoftmax::new(cfg).unwrap();
        let (expected, trace) = node.compute(&scores, Tables { output: &output }).unwrap();
        let start = std::time::Instant::now();
        let (got, mask_root, p, _) = proof::prove(
            &node,
            &rows,
            &tensor,
            &outwide,
            &scores,
            &expected,
            &trace,
            &sr,
            &sd,
            &ot,
            &odata,
            Tables { output: &output },
            b"tensor-test",
        )
        .unwrap();
        eprintln!("q{f} tensor_prove={:?}", start.elapsed());
        assert_eq!(got, expected.0);
        assert!(mr == mask_root);
        let start = std::time::Instant::now();
        proof::verify(
            cfg,
            &rows,
            &tensor,
            &outwide,
            &sr,
            &mr,
            &ot,
            b"tensor-test",
            &p,
        )
        .unwrap();
        if f == 10 {
            // A prefix-valid request uses the same fixed shape but a different mask.
            let length = 5;
            let (prefix, prefix_trace) = node
                .compute_with_length(&scores, Tables { output: &output }, length)
                .unwrap();
            let (actual, prefix_mask, prefix_proof, _) = proof::prove_with_length(
                &node,
                &rows,
                &tensor,
                &outwide,
                &scores,
                &prefix,
                &prefix_trace,
                &sr,
                &sd,
                &ot,
                &odata,
                Tables { output: &output },
                b"prefix-test",
                length,
            )
            .unwrap();
            assert_eq!(actual, prefix.0);
            for h in 0..4 {
                for i in 0..8 {
                    for j in 0..8 {
                        if i >= length || j > i {
                            assert_eq!(actual[(h * 8 + i) * 8 + j], 0);
                        }
                    }
                }
            }
            proof::verify_with_length(
                cfg,
                &rows,
                &tensor,
                &outwide,
                &sr,
                &prefix_mask,
                &ot,
                b"prefix-test",
                &prefix_proof,
                length,
            )
            .unwrap();
            assert!(proof::verify_with_length(
                cfg,
                &rows,
                &tensor,
                &outwide,
                &sr,
                &prefix_mask,
                &ot,
                b"prefix-test",
                &prefix_proof,
                length - 1
            )
            .is_err());
            let mut padded_c = prefix_trace.clone();
            padded_c.c[length] += 1;
            assert!(proof::prove_with_length(
                &node,
                &rows,
                &tensor,
                &outwide,
                &scores,
                &prefix,
                &padded_c,
                &sr,
                &sd,
                &ot,
                &odata,
                Tables { output: &output },
                b"prefix-test",
                length
            )
            .is_err());
            eprintln!("prefix_mask_and_c_padding=verified wrong_length_and_c=rejected");
            let mut bad_c = trace.clone();
            bad_c.c[0] = (1i64 << 60) + (1i64 << 55) + 1;
            assert!(proof::prove(
                &node,
                &rows,
                &tensor,
                &outwide,
                &scores,
                &expected,
                &bad_c,
                &sr,
                &sd,
                &ot,
                &odata,
                Tables { output: &output },
                b"tensor-test"
            )
            .is_err());
            // A different row C and its different probability remain legal
            // when the lookup and normalization constraints are satisfied.
            let mut alternative = trace.clone();
            alternative.c[0] += 1i64 << (51 - f);
            let mut alt_output = expected.clone();
            alt_output.0[0] = output[(16usize << f) - 1];
            assert_ne!(alt_output.0[0], expected.0[0]);
            let (actual, _, alt_proof, _) = proof::prove(
                &node,
                &rows,
                &tensor,
                &outwide,
                &scores,
                &alt_output,
                &alternative,
                &sr,
                &sd,
                &ot,
                &odata,
                Tables { output: &output },
                b"tensor-test",
            )
            .unwrap();
            assert_eq!(actual, alt_output.0);
            proof::verify(
                cfg,
                &rows,
                &tensor,
                &outwide,
                &sr,
                &mr,
                &ot,
                b"tensor-test",
                &alt_proof,
            )
            .unwrap();
            eprintln!("distinct_c_and_output=accepted_under_tolerance");
        }
        eprintln!("q{f} tensor_verify={:?}", start.elapsed());
        assert!(proof::verify(cfg, &rows, &tensor, &outwide, &sr, &mr, &ot, b"wrong", &p).is_err());
        let mut bad = mask.clone();
        bad[1] = Scalar::new(1);
        let (br, _) = tensor.commit(&bad, &mut tensor.context()).unwrap();
        assert!(proof::verify(
            cfg,
            &rows,
            &tensor,
            &outwide,
            &sr,
            &br,
            &ot,
            b"tensor-test",
            &p
        )
        .is_err());
    }
}

#[test]
#[ignore = "requires the directly generated Q14-to-Q12 table"]
fn tensor_nonvirtual_q12_roundtrip() {
    let path = std::env::var("ZKIE_SOFTMAX_TABLE").unwrap();
    let bytes = std::fs::read(path).unwrap();
    let output: Vec<i64> = bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let rows = b(5);
    let tensor = b(8);
    let table_backend = b(19);
    let scores: Vec<i64> = (0..256)
        .map(|i| ((i * 13 % 65) as i64 - 32) * (1i64 << 45))
        .collect();
    let scalars: Vec<_> = scores.iter().copied().map(signed).collect();
    let (sr, sd) = tensor.commit(&scalars, &mut tensor.context()).unwrap();
    let (ot, odata) = table_root(&table_backend, &output);
    let tolerance = Config::recommended_tolerance_for_precision(14, 12, 8).unwrap();
    let cfg = Config {
        heads: 4,
        tokens: 8,
        score_fraction_bits: 51,
        score_bound_bits: 60,
        c_extra: 1i64 << 55,
        range_chunk_bits: 0,
        exp_fraction_bits: 14,
        probability_fraction_bits: 12,
        rounding:
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        exp_clip_magnitude: 16,
        normalization_tolerance: tolerance,
        probability_error_budget: Config::required_error_budget_for_precision(14, 12, tolerance, 8)
            .unwrap(),
        output_table_sha256: hex(
            "6e12ce56d80711149e2fc458d426ac2f15d62795622753fbfbef552a5baeef08",
        ),
    };
    let node = CausalSoftmax::new(cfg).unwrap();
    let (expected, trace) = node.compute(&scores, Tables { output: &output }).unwrap();
    let (actual, mask, proof, _) = proof::prove(
        &node,
        &rows,
        &tensor,
        &table_backend,
        &scores,
        &expected,
        &trace,
        &sr,
        &sd,
        &ot,
        &odata,
        Tables { output: &output },
        b"q12-nonvirtual",
    )
    .unwrap();
    assert_eq!(actual, expected.0);
    proof::verify(
        cfg,
        &rows,
        &tensor,
        &table_backend,
        &sr,
        &mask,
        &ot,
        b"q12-nonvirtual",
        &proof,
    )
    .unwrap();
    let mut wrong = cfg;
    wrong.probability_fraction_bits = 13;
    assert!(proof::verify(
        wrong,
        &rows,
        &tensor,
        &table_backend,
        &sr,
        &mask,
        &ot,
        b"q12-nonvirtual",
        &proof
    )
    .is_err());
}

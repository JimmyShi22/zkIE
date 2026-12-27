mod common;
use common::stage_model::Gpt2LayerNorm;
#[path = "common/reference.rs"]
mod reference;
use serde_json::Value;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_gpt2_124m_block::{
    config::q12_config,
    model::{
        block::Input,
        component_test_support::layer_norm::{Output, Proof, Statement},
    },
};
fn arr(v: &Value) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}
fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/batch64-q12.json")).unwrap()
}
fn setup(n: usize) -> (Vec<i64>, Vec<i64>, Input, Output) {
    let f = fixture();
    let x: Vec<Vec<i64>> = f["X"].as_array().unwrap().iter().take(n).map(arr).collect();
    let gamma = arr(&f["G"]);
    let beta = arr(&f["beta"]);
    let g: Vec<i128> = gamma.iter().map(|&v| v as i128).collect();
    let b: Vec<i128> = beta.iter().map(|&v| v as i128).collect();
    let mut legacy = q12_config();
    legacy.requantization = zkie_core::protocols::division::constant_floor::Rounding::Floor;
    let y = x
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let values: Vec<i128> = row.iter().map(|&v| v as i128).collect();
            // Keep the archived Floor fixture verified separately; the current model
            // uses the explicitly configured half-offset conversion.
            let old = reference::compute_row(&values, &g, &b, legacy).unwrap();
            assert_eq!(
                old.y,
                arr(&f["Y"][i])
                    .into_iter()
                    .map(i128::from)
                    .collect::<Vec<_>>()
            );
            reference::compute_row(&values, &g, &b, q12_config())
                .unwrap()
                .y
                .into_iter()
                .map(|v| i64::try_from(v).unwrap())
                .collect()
        })
        .collect();
    (gamma, beta, Input(x), Output(y))
}
#[test]
fn batch_native_model() {
    let n: usize = std::env::var("ZKIE_BATCH_TOKENS")
        .unwrap_or("2".into())
        .parse()
        .unwrap();
    let (gamma, beta, input, expected) = setup(n);
    let params = Parameters {
        version: 1,
        num_variables: (n * 256).trailing_zeros() as usize,
        security_bits: 32,
        pow_bits: 10,
    };
    let m = Gpt2LayerNorm::new(gamma.clone(), beta.clone(), params, q12_config(), n).unwrap();
    assert!(Gpt2LayerNorm::new(gamma.clone(), beta.clone(), params, q12_config(), 512).is_err());
    let metric_path = std::env::var("ZKIE_PROTOCOL_METRICS").ok();
    let mut metrics = Vec::new();
    zkie_core::metrics::enable(metric_path.is_some());
    zkie_core::metrics::reset();
    let t = std::time::Instant::now();
    let c = m.commit().unwrap();
    eprintln!("tokens={n} commit={:?} dag={:?}", t.elapsed(), c.dag_id());
    metrics.push(("commit", zkie_core::metrics::snapshot()));
    zkie_core::metrics::reset();
    let t = std::time::Instant::now();
    let ctx = m.inference(&input, &c).unwrap();
    eprintln!("inference={:?}", t.elapsed());
    metrics.push(("inference", zkie_core::metrics::snapshot()));
    zkie_core::metrics::reset();
    assert_eq!(
        ctx.for_request(&m.request_key(&input, &c).unwrap())
            .unwrap()
            .0,
        &expected
    );
    // Independently run the scalar integer reference against every tensor row.
    let (_, witness) = ctx
        .for_request(&m.request_key(&input, &c).unwrap())
        .unwrap();
    let g: Vec<i128> = gamma.iter().map(|&x| x as i128).collect();
    let b: Vec<i128> = beta.iter().map(|&x| x as i128).collect();
    for (i, row) in input.0.iter().enumerate() {
        let x: Vec<i128> = row.iter().map(|&v| v as i128).collect();
        let r = reference::compute_row(&x, &g, &b, q12_config()).unwrap();
        assert_eq!(r.a, witness.a[i] as i128);
        assert_eq!(r.b, witness.b[i] as u128);
        assert_eq!(
            r.y,
            expected.0[i].iter().map(|&x| x as i128).collect::<Vec<_>>()
        );
    }
    let t = std::time::Instant::now();
    let (output, proof) = m.prove(&input, &c, Some(&ctx)).unwrap();
    eprintln!("prove={:?}", t.elapsed());
    metrics.push(("prove", zkie_core::metrics::snapshot()));
    zkie_core::metrics::reset();
    assert_eq!(output, expected);
    let bytes = proof.to_bytes().unwrap();
    assert_eq!(proof.internal_graph_count(), 5);
    eprintln!(
        "logical_op_nodes=1 internal_graph_proofs={} proof_bytes={}",
        proof.internal_graph_count(),
        bytes.len()
    );
    if let Ok(path) = std::env::var("ZKIE_BATCH_PROOF") {
        std::fs::write(path, &bytes).unwrap();
    }
    let verifier =
        Gpt2LayerNorm::verifier(gamma, beta, params, q12_config(), n, c.dag_id()).unwrap();
    let stmt = Statement {
        input: input.clone(),
        output: output.clone(),
    };
    let t = std::time::Instant::now();
    verifier.verify(&stmt, &c.public(), &proof).unwrap();
    eprintln!("verify={:?}", t.elapsed());
    metrics.push(("verify", zkie_core::metrics::snapshot()));
    zkie_core::metrics::enable(false);
    if let Some(path) = metric_path {
        use std::fmt::Write;
        let mut text = String::from("phase,protocol,count,inclusive_nanos\n");
        for (phase, entries) in metrics {
            for (name, count, nanos) in entries {
                writeln!(&mut text, "{phase},{name},{count},{nanos}").unwrap();
            }
        }
        std::fs::write(path, text).unwrap();
    }
    let prover_timing = m.timings();
    let verifier_timing = verifier.timings();
    let mut wrong = Statement {
        input: input.clone(),
        output: output.clone(),
    };
    wrong.output.0[0][0] += 1;
    assert!(verifier.verify(&wrong, &c.public(), &proof).is_err());
    let mut wrong = Statement {
        input: input.clone(),
        output: output.clone(),
    };
    wrong.input.0[0][0] += 1;
    assert!(verifier.verify(&wrong, &c.public(), &proof).is_err());
    // A verifier configured with changed static weights must reject the proof.
    let (mut wrong_gamma, wrong_beta, _, _) = setup(n);
    wrong_gamma[0] += 1;
    let wrong_verifier =
        Gpt2LayerNorm::verifier(wrong_gamma, wrong_beta, params, q12_config(), n, c.dag_id())
            .unwrap();
    assert!(wrong_verifier.verify(&stmt, &c.public(), &proof).is_err());

    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    {
        let mut bad = Proof::from_bytes(&bytes).unwrap();
        bad.omit_graph().unwrap();
        assert!(verifier.verify(&stmt, &c.public(), &bad).is_err());
        let mut bad = Proof::from_bytes(&bytes).unwrap();
        bad.omit_item(0, 0).unwrap();
        assert!(verifier.verify(&stmt, &c.public(), &bad).is_err());
        let mut bad = Proof::from_bytes(&bytes).unwrap();
        bad.wrong_opening(0).unwrap();
        assert!(verifier.verify(&stmt, &c.public(), &bad).is_err());
        {
            use zkie_core::pcs::whir::{Backend, Scalar};
            let be = support::backend(params).unwrap();
            let (zero, _) = be
                .commit(&vec![Scalar::new(0); n * 256], &mut be.context())
                .unwrap();
            for key in ["a", "b"] {
                let mut bad = Proof::from_bytes(&bytes).unwrap();
                bad.replace_dynamic(key, zero.clone()).unwrap();
                assert!(verifier.verify(&stmt, &c.public(), &bad).is_err());
            }
            let (_, witness) = ctx
                .for_request(&m.request_key(&input, &c).unwrap())
                .unwrap();
            for (key, rows) in [("a", &witness.a), ("b", &witness.b)] {
                let mut swapped = rows.clone();
                swapped.swap(0, 1);
                let mut packed = vec![Scalar::new(0); n * 256];
                for (i, &v) in swapped.iter().enumerate() {
                    packed[i * 256] = if v >= 0 {
                        Scalar::new(v as u64)
                    } else {
                        Scalar::new(0) - Scalar::new(v.unsigned_abs())
                    };
                }
                if swapped == *rows {
                    continue;
                }
                let (root, _) = be.commit(&packed, &mut be.context()).unwrap();
                let mut bad = Proof::from_bytes(&bytes).unwrap();
                bad.replace_dynamic(key, root).unwrap();
                assert!(verifier.verify(&stmt, &c.public(), &bad).is_err());
            }
        }
    }
    if let Ok(path) = std::env::var("ZKIE_BATCH_LAYOUT") {
        use std::fmt::Write;
        use zkie_gpt2_124m_block::graph::{build, Kind, Layout};
        let layout = Layout::new(n, 768).unwrap();
        let mut text = String::from("graph,node,slot,relation\n");
        let mut kinds = vec![Kind::Mean, Kind::Scale];
        kinds.extend((0..layout.chunks).map(Kind::Output));
        for kind in kinds {
            let nodes = build(layout, kind, q12_config(), None)
                .unwrap()
                .plan
                .numeric_nodes()
                .unwrap();
            let count = nodes.len();
            for (i, (slot, _, version)) in nodes.into_iter().enumerate() {
                writeln!(
                    &mut text,
                    "{:?},{},{},{}",
                    kind,
                    count - i - 1,
                    slot.0,
                    std::str::from_utf8(version).unwrap()
                )
                .unwrap();
            }
        }
        std::fs::write(path, text).unwrap();
    }
    if let Ok(path) = std::env::var("ZKIE_BATCH_TIMINGS") {
        use std::fmt::Write;
        let mut text = String::from("party,graph,phase,node,nanos\n");
        for (p, entries) in [("prover", prover_timing), ("verifier", verifier_timing)] {
            for e in entries {
                writeln!(
                    &mut text,
                    "{p},{},{},{},{}",
                    e.graph, e.phase, e.node, e.nanos
                )
                .unwrap();
            }
        }
        std::fs::write(path, text).unwrap();
    }
}
#[test]
#[ignore = "run with saved proof in a fresh process"]
fn batch_saved_proof() {
    let n: usize = std::env::var("ZKIE_BATCH_TOKENS").unwrap().parse().unwrap();
    let (gamma, beta, input, output) = setup(n);
    let params = Parameters {
        version: 1,
        num_variables: (n * 256).trailing_zeros() as usize,
        security_bits: 32,
        pow_bits: 10,
    };
    let m = Gpt2LayerNorm::new(gamma.clone(), beta.clone(), params, q12_config(), n).unwrap();
    let c = m.commit().unwrap();
    let verifier =
        Gpt2LayerNorm::verifier(gamma, beta, params, q12_config(), n, c.dag_id()).unwrap();
    let proof =
        Proof::from_bytes(&std::fs::read(std::env::var("ZKIE_BATCH_PROOF").unwrap()).unwrap())
            .unwrap();
    let t = std::time::Instant::now();
    verifier
        .verify(&Statement { input, output }, &c.public(), &proof)
        .unwrap();
    eprintln!("independent_verify={:?}", t.elapsed());
}

#[test]
fn q12_zero_variance_epsilon() {
    let params = Parameters {
        version: 1,
        num_variables: 9,
        security_bits: 32,
        pow_bits: 10,
    };
    let gamma = vec![4096; 768];
    let beta = vec![0; 768];
    let input = Input(vec![vec![123; 768]; 2]);
    let m = Gpt2LayerNorm::new(gamma.clone(), beta.clone(), params, q12_config(), 2).unwrap();
    let c = m.commit().unwrap();
    let ctx = m.inference(&input, &c).unwrap();
    let (out, w) = ctx
        .for_request(&m.request_key(&input, &c).unwrap())
        .unwrap();
    assert_eq!(w.a, vec![123; 2]);
    assert_eq!(w.b, vec![(q12_config().target / 359) as i64; 2]);
    assert_eq!(out.0, vec![vec![0; 768]; 2]);
    let (out, proof) = m.prove(&input, &c, Some(&ctx)).unwrap();
    let verifier =
        Gpt2LayerNorm::verifier(gamma, beta, params, q12_config(), 2, c.dag_id()).unwrap();
    verifier
        .verify(&Statement { input, output: out }, &c.public(), &proof)
        .unwrap();
}

#[test]
fn q12_extreme_input_domain_proves_without_wrap() {
    let params = Parameters {
        version: 1,
        num_variables: 9,
        security_bits: 32,
        pow_bits: 10,
    };
    let gamma = vec![4096; 768];
    let beta = vec![0; 768];
    let row: Vec<i64> = (0..768)
        .map(|i| if i % 2 == 0 { -32768 } else { 32767 })
        .collect();
    let input = Input(vec![row.clone(), row]);
    let m = Gpt2LayerNorm::new(gamma.clone(), beta.clone(), params, q12_config(), 2).unwrap();
    let c = m.commit().unwrap();
    let ctx = m.inference(&input, &c).unwrap();
    let (_, w) = ctx
        .for_request(&m.request_key(&input, &c).unwrap())
        .unwrap();
    assert_eq!(w.a, vec![-1; 2]);
    let (out, proof) = m.prove(&input, &c, Some(&ctx)).unwrap();
    let verifier =
        Gpt2LayerNorm::verifier(gamma, beta, params, q12_config(), 2, c.dag_id()).unwrap();
    verifier
        .verify(&Statement { input, output: out }, &c.public(), &proof)
        .unwrap();
}

mod support;

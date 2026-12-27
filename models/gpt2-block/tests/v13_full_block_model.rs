use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_gpt2_block::{
    model::{Block, Input},
    numeric::run,
};
fn params() -> Parameters {
    Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    }
}
fn input() -> Input {
    Input(
        run(7)
            .unwrap()
            .input
            .iter()
            .map(|r| r.iter().map(|&x| x as i64).collect())
            .collect(),
    )
}
#[test]
fn model_commit_inference_and_request_binding() {
    let m = Block::new(7, params()).unwrap();
    let c = m.commit().unwrap();
    let x = input();
    let ctx = m.inference(&x, &c).unwrap();
    let key = m.request_key(&x, &c).unwrap();
    let (out, _) = ctx.for_request(&key).unwrap();
    let trace = run(7).unwrap();
    let expected = &trace.stages.iter().find(|s| s.0 == "output").unwrap().1;
    for r in 0..3 {
        for f in 0..4 {
            assert_eq!(out.0[(r << 4) | f], expected[r][f] as i64);
        }
    }
    let mut other = input();
    other.0[0][0] = if other.0[0][0] == 32 {
        31
    } else {
        other.0[0][0] + 1
    };
    let other_key = m.request_key(&other, &c).unwrap();
    assert!(ctx.for_request(&other_key).is_none());
    let mut invalid = input();
    invalid.0[0][0] = 33;
    assert!(m.inference(&invalid, &c).is_err());
    let mut different = params();
    different.security_bits = 40;
    let other_backend = Block::new_verifier(7, different, c.dag_id()).unwrap();
    assert!(other_backend.request_key(&x, &c.public()).is_err());
    #[cfg(debug_assertions)]
    {
        let mut altered = c.public();
        altered.research_replace_static_root().unwrap();
        assert!(m.request_key(&x, &altered).is_err());
    }
    eprintln!("static numeric graph, 12 outputs, and exact request matching verified");
}

#[cfg(debug_assertions)]
#[test]
fn full_model_four_phases_and_rejection() {
    use zkie_gpt2_block::model::BlockProof as Proof;
    use zkie_gpt2_block::model::Statement;
    let start = std::time::Instant::now();
    let m = Block::new(7, params()).unwrap();
    let c = m.commit().unwrap();
    eprintln!("model_commit={:?}", start.elapsed());
    let b = zkie_gpt2_block::model::backend();
    let (plan, _, stages, _) = zkie_gpt2_block::model::build(&b, None);
    for (id, (output, inputs, version)) in
        plan.numeric_nodes().unwrap().into_iter().rev().enumerate()
    {
        eprintln!(
            "node_manifest id={} output={} inputs={:?} relation={}",
            id,
            output.0,
            inputs.iter().map(|v| v.0).collect::<Vec<_>>(),
            std::str::from_utf8(version).unwrap()
        );
    }
    let mut stage_rows: Vec<_> = stages.into_iter().collect();
    stage_rows.sort_by_key(|(name, _)| *name);
    for (name, slot) in stage_rows {
        eprintln!("stage_manifest stage={name} slot={}", slot.0);
    }
    let x = input();
    let start = std::time::Instant::now();
    let ctx = m.inference(&x, &c).unwrap();
    let key = m.request_key(&x, &c).unwrap();
    let (expected, _) = ctx.for_request(&key).unwrap();
    let expected = expected.clone();
    eprintln!("model_inference={:?}", start.elapsed());
    let start = std::time::Instant::now();
    let (out, proof) = m.prove(&x, &c, Some(&ctx)).unwrap();
    assert_eq!(out, expected);
    assert_eq!(
        m.compute_calls(),
        1,
        "matching context must reuse the computed witness"
    );
    eprintln!("model_prove={:?}", start.elapsed());
    let verifier = Block::new_verifier(7, params(), c.dag_id()).unwrap();
    let public = c.public();
    let statement = Statement {
        input: x.clone(),
        output: out.clone(),
    };
    let start = std::time::Instant::now();
    verifier.verify(&statement, &public, &proof).unwrap();
    eprintln!("model_verify={:?}", start.elapsed());
    let valid_verify_timings = verifier.timings();
    let bytes = proof.to_bytes().unwrap();
    eprintln!("model_proof_bytes={}", bytes.len());
    let dag = c.dag_id().0;
    let hex: String = dag.iter().map(|v| format!("{v:02x}")).collect();
    eprintln!("model_dag_id={hex}");
    if let Ok(path) = std::env::var("ZKIE_RESEARCH_PROOF_PATH") {
        std::fs::write(&path, &bytes).unwrap();
        std::fs::write(
            format!("{path}.statement"),
            bincode::serialize(&(dag, x.0.clone(), out.0.clone())).unwrap(),
        )
        .unwrap();
    }
    let decoded = Proof::from_bytes(&bytes).unwrap();
    verifier.verify(&statement, &public, &decoded).unwrap();
    let wrong_id = zkie_graph::numeric::contract::ProofDagId([0; 32]);
    let unapproved = Block::new_verifier(7, params(), wrong_id).unwrap();
    assert!(unapproved.verify(&statement, &public, &decoded).is_err());
    let mut badstatic = c.public();
    badstatic.research_replace_static_root().unwrap();
    assert!(verifier.verify(&statement, &badstatic, &decoded).is_err());
    let mut badout = out.clone();
    badout.0[0] += 1;
    assert!(verifier
        .verify(
            &Statement {
                input: x.clone(),
                output: badout
            },
            &public,
            &decoded
        )
        .is_err());
    let mut badinput = x.clone();
    badinput.0[0][0] = if badinput.0[0][0] == 32 {
        31
    } else {
        badinput.0[0][0] + 1
    };
    assert!(verifier
        .verify(
            &Statement {
                input: badinput,
                output: out.clone()
            },
            &public,
            &decoded
        )
        .is_err());
    let mut wrong_dag = Proof::from_bytes(&bytes).unwrap();
    wrong_dag.dag = wrong_id;
    assert!(verifier.verify(&statement, &public, &wrong_dag).is_err());
    let mut missing = Proof::from_bytes(&bytes).unwrap();
    missing.research_omit_item(0).unwrap();
    assert!(verifier.verify(&statement, &public, &missing).is_err());
    let mut swapped = Proof::from_bytes(&bytes).unwrap();
    swapped.research_replace_item(0, 1).unwrap();
    assert!(verifier.verify(&statement, &public, &swapped).is_err());
    let mut badmiddle = Proof::from_bytes(&bytes).unwrap();
    badmiddle.research_replace_intermediate_root().unwrap();
    assert!(verifier.verify(&statement, &public, &badmiddle).is_err());
    let mut badopening = Proof::from_bytes(&bytes).unwrap();
    badopening.research_replace_terminal_opening().unwrap();
    assert!(verifier.verify(&statement, &public, &badopening).is_err());
    for timing in m.timings().into_iter().chain(valid_verify_timings) {
        eprintln!(
            "node_timing phase={} node={} nanos={}",
            timing.phase, timing.node, timing.nanos
        );
    }
}

//  Full block graph research tests; Model acceptance is tested separately.
use std::collections::HashMap;
use zkie_core::pcs::whir::Scalar;
use zkie_gpt2_block::{
    model::{backend, build, values},
    numeric::run,
};
use zkie_graph::plan::runtime as c;
fn scalar(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
#[test]
fn full_graph_compute_matches_each_numeric_stage() {
    let b = backend();
    let (p, roots, stages, _) = build(&b, None);
    let entries = values(7);
    let input: Vec<_> = roots
        .iter()
        .map(|(name, slot)| (*slot, entries[name].as_slice()))
        .collect();
    let tables = p
        .compute_from_terminals(&input, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let trace = run(7).unwrap();
    for (name, expected) in &trace.stages {
        if *name == "input" {
            continue;
        }
        let got = &tables[&stages[name]];
        for (r, row) in expected.iter().enumerate() {
            for (f, &value) in row.iter().enumerate() {
                assert_eq!(
                    got[(r << 4) | f],
                    scalar(value as i64),
                    "stage {name} row {r} feature {f}"
                );
            }
        }
    }
    for row in &trace.attention_rows {
        for k in 0..=row.token {
            let index = (row.head << 4) | (row.token << 2) | k;
            assert_eq!(
                tables[&stages["scores"]][index],
                scalar(row.scores[k] as i64),
                "score"
            );
            assert_eq!(
                tables[&stages["probabilities"]][index],
                scalar(row.probabilities[k] as i64),
                "probability"
            );
        }
    }
    eprintln!("all 13 numeric stages and six attention rows match");
}
#[test]
fn full_graph_proof_roundtrip() {
    let b = backend();
    let start = std::time::Instant::now();
    let (plan, slots, _, root) = build(&b, None);
    let entries = values(7);
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (name, slot) in &slots {
        let (r, d) = b.commit(&entries[name], &mut b.context()).unwrap();
        roots.insert(*slot, r);
        openings.insert(*slot, d);
    }
    eprintln!("commit_all_terminals={:?}", start.elapsed());
    let inputs: Vec<_> = slots
        .iter()
        .map(|(name, slot)| (*slot, entries[name].as_slice()))
        .collect();
    let start = std::time::Instant::now();
    let tables = plan
        .compute_from_terminals(&inputs, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let out = tables[&root].clone();
    eprintln!("compute={:?}", start.elapsed());
    let witness = c::Witness {
        tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
        openings,
    };
    let start = std::time::Instant::now();
    let proof = plan
        .prove(&b, &roots, witness, &out, |p, s, phase| {
            for &id in p.order() {
                let t = std::time::Instant::now();
                p.run_node(id, phase, s).map_err(|_| "dispatch")?;
                let elapsed = t.elapsed();
                if elapsed.as_millis() > 100 {
                    eprintln!("node phase=prove id={} elapsed={elapsed:?}", id.0);
                }
            }
            Ok(())
        })
        .unwrap();
    eprintln!("prove={:?}", start.elapsed());
    let start = std::time::Instant::now();
    build(&b, None)
        .0
        .verify(&b, &roots, &out, &proof, |p, s, phase| {
            for &id in p.order() {
                let t = std::time::Instant::now();
                p.run_node(id, phase, s).map_err(|_| "dispatch")?;
                let elapsed = t.elapsed();
                if elapsed.as_millis() > 100 {
                    eprintln!("node phase=verify id={} elapsed={elapsed:?}", id.0);
                }
            }
            Ok(())
        })
        .unwrap();
    eprintln!("verify={:?}", start.elapsed());
    let bytes = proof.to_bytes().unwrap();
    eprintln!("proof_bytes={}", bytes.len());
    let decoded = c::Proof::from_bytes(&bytes).unwrap();
    build(&b, None)
        .0
        .verify(&b, &roots, &out, &decoded, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let mut wrong = out.clone();
    wrong[0] += Scalar::new(1);
    assert!(build(&b, None)
        .0
        .verify(&b, &roots, &wrong, &decoded, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

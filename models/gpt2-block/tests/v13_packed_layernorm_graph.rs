//  LayerNorm subgraph over an existing deterministic block forward trace.
//  This is not the complete Transformer Model.
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_gpt2_block::numeric::run;
use zkie_graph::builder::Builder;
use zkie_graph::{plan::execution::Slot, plan::runtime as c};
fn scalar(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
fn build() -> (c::Plan, [Slot; 5], Slot) {
    let mut g = Builder::new();
    let x = g.terminal();
    let gamma = g.terminal();
    let beta = g.terminal();
    let four = g.terminal();
    let q = g.terminal();
    let s0 = g.sum(x, 0).unwrap();
    let s1 = g.sum(s0, 1).unwrap();
    let mean = g.div(s1, four).unwrap();
    let d = g.sub(x, mean).unwrap();
    let square = g.mul(d, d).unwrap();
    let v0 = g.sum(square, 0).unwrap();
    let v1 = g.sum(v0, 1).unwrap();
    let var = g.div(v1, four).unwrap();
    let rad = g.add_op(var, q).unwrap();
    let sd = g.sqrt(rad).unwrap();
    let num = g.mul(d, q).unwrap();
    let norm = g.div(num, sd).unwrap();
    let affine_num = g.mul(norm, gamma).unwrap();
    let affine = g.div(affine_num, q).unwrap();
    let output = g.add_op(affine, beta).unwrap();
    (
        g.finish(output, true).unwrap(),
        [x, gamma, beta, four, q],
        output,
    )
}
fn layernorm_weights(seed: u64) -> ([i64; 4], [i64; 4]) {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 32) % 65) as i64 - 32
    };
    // 12 generated input values, four 4x4 projections, and two 16x4 MLP matrices.
    for _ in 0..204 {
        next();
    }
    let mut gamma = [0; 4];
    let mut beta = [0; 4];
    for v in &mut gamma {
        *v = 256 + next();
    }
    for v in &mut beta {
        *v = next();
    }
    (gamma, beta)
}
#[test]
fn first_layernorm_graph_matches_block_and_proves() {
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let trace = run(7).unwrap();
    let (gamma, beta) = layernorm_weights(7);
    let mut x = vec![scalar(0); 256];
    let mut g = x.clone();
    let mut b = x.clone();
    for i in 0..256 {
        let feature = i & 3;
        let row = (i >> 2) & 3;
        if row < 3 {
            x[i] = scalar(trace.input[row][feature] as i64);
        }
        g[i] = scalar(gamma[feature]);
        b[i] = scalar(beta[feature]);
    }
    let four = vec![scalar(4); 256];
    let q = vec![scalar(256); 256];
    let entries = [x, g, b, four, q];
    let (plan, slots, root) = build();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (s, t) in slots.into_iter().zip(&entries) {
        let (r, d) = backend.commit(t, &mut backend.context()).unwrap();
        roots.insert(s, r);
        openings.insert(s, d);
    }
    let inputs: Vec<_> = slots
        .into_iter()
        .zip(entries.iter().map(Vec::as_slice))
        .collect();
    let start = std::time::Instant::now();
    let tables = plan
        .compute_from_terminals(&inputs, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let compute = start.elapsed();
    let output = tables[&root].clone();
    let expected = &trace.stages.iter().find(|x| x.0 == "layernorm1").unwrap().1;
    for row in 0..3 {
        for feature in 0..4 {
            assert_eq!(
                output[(row << 2) | feature],
                scalar(expected[row][feature] as i64),
                "row {row} feature {feature}"
            );
        }
    }
    eprintln!("compute={compute:?}; first LayerNorm matches all 12 trace entries");
    let witness = c::Witness {
        tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
        openings,
    };
    let start = std::time::Instant::now();
    let proof = plan
        .prove(&backend, &roots, witness, &output, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    eprintln!("prove={:?}", start.elapsed());
    let start = std::time::Instant::now();
    build()
        .0
        .verify(&backend, &roots, &output, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    eprintln!("verify={:?}", start.elapsed());
    let bytes = proof.to_bytes().unwrap();
    eprintln!("proof_bytes={}", bytes.len());
    let decoded = c::Proof::from_bytes(&bytes).unwrap();
    build()
        .0
        .verify(&backend, &roots, &output, &decoded, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let mut wrong = output.clone();
    wrong[0] += Scalar::new(1);
    assert!(build()
        .0
        .verify(&backend, &roots, &wrong, &decoded, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

mod support;

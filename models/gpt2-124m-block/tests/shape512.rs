mod common;
use common::stage_model::Gpt2LayerNorm;
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_gpt2_124m_block::{
    config::q12_config,
    graph::{build, Kind, Layout},
};
use zkie_graph::{builder::Builder, plan::runtime::Witness};
#[test]
fn backend_512_supports_reused_integer_relations() {
    let layout = Layout::new(512, 768).unwrap();
    assert_eq!(layout.lanes, 131072);
    assert_eq!(layout.features_per_chunk, 256);
    assert_eq!(layout.chunks, 3);
    assert!(build(layout, Kind::Output(0), q12_config(), None).is_ok());
    let mut g = Builder::new();
    let x = g.terminal();
    let d = g.terminal();
    let min = g.terminal();
    let q = g.floor_div(x, d).unwrap();
    let r = g.sqrt(q).unwrap();
    let m = g.max(r, min).unwrap();
    let cfg = zkie_core::protocols::division::constant_floor::Config {
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        offset: 0,
        shift: 2,
        numerator_min: 0,
        numerator_bits: 16,
        quotient_min: 0,
        quotient_bits: 14,
    };
    let out = g.floor_div_const(m, cfg).unwrap();
    let plan = g.finish(out, true).unwrap();
    let inputs: Vec<Vec<Scalar>> = [
        (0..512)
            .map(|i| Scalar::new(((i % 200) + 4) as u64))
            .collect(),
        vec![Scalar::new(2); 512],
        vec![Scalar::new(1); 512],
    ]
    .into();
    let terminals = [
        (x, inputs[0].as_slice()),
        (d, inputs[1].as_slice()),
        (min, inputs[2].as_slice()),
    ];
    let tables = plan
        .compute_from_terminals(&terminals, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let expected = tables[&out].clone();
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 9,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let mut roots = HashMap::new();
    let mut data = HashMap::new();
    for (slot, v) in terminals {
        let (r, d) = b.commit(v, &mut b.context()).unwrap();
        roots.insert(slot, r);
        data.insert(slot, d);
    }
    let w = Witness {
        tables: tables.iter().map(|(s, v)| (*s, v.as_slice())).collect(),
        openings: data,
    };
    let proof = plan
        .prove(&b, &roots, w, &expected, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let bytes = proof.to_bytes().unwrap();
    let proof = zkie_graph::plan::runtime::Proof::from_bytes(&bytes).unwrap();
    let mut g = Builder::new();
    let x = g.terminal();
    let d = g.terminal();
    let min = g.terminal();
    let q = g.floor_div(x, d).unwrap();
    let r = g.sqrt(q).unwrap();
    let m = g.max(r, min).unwrap();
    let out = g.floor_div_const(m, cfg).unwrap();
    g.finish(out, true)
        .unwrap()
        .verify(&b, &roots, &expected, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let mut wrong = expected.clone();
    wrong[0] += Scalar::new(1);
    let mut g = Builder::new();
    let x = g.terminal();
    let d = g.terminal();
    let min = g.terminal();
    let q = g.floor_div(x, d).unwrap();
    let r = g.sqrt(q).unwrap();
    let m = g.max(r, min).unwrap();
    let out = g.floor_div_const(m, cfg).unwrap();
    assert!(g
        .finish(out, true)
        .unwrap()
        .verify(&b, &roots, &wrong, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

#[test]
#[ignore = "large 512-token commitment; run separately when resources permit"]
fn layernorm_512_layout_compiles_and_commits() {
    use zkie_engine::Model;
    let params = Parameters {
        version: 1,
        num_variables: 17,
        security_bits: 32,
        pow_bits: 10,
    };
    let model =
        Gpt2LayerNorm::new(vec![4096; 768], vec![0; 768], params, q12_config(), 512).unwrap();
    let commitment = model.commit().unwrap();
    eprintln!("512 layout dag={:?}", commitment.dag_id());
}

#[test]
fn token_sizes_keep_tensor_proof_layout_constant() {
    for tokens in [2, 16, 32, 64, 512] {
        let layout = Layout::new(tokens, 768).unwrap();
        assert_eq!(layout.chunks, 3);
        assert_eq!(layout.features_per_chunk, 256);
        assert_eq!(layout.lanes, tokens * 256);
    }
    assert!(Layout::new(3, 768).is_err());
    assert!(Layout::new(2, 769).is_err());
    let mut bad = Layout::new(2, 768).unwrap();
    bad.lanes += 1;
    assert!(zkie_gpt2_124m_block::graph::op(bad, q12_config()).is_err());
}

mod support;

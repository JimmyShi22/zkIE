use zkie_gpt2_block::numeric::run;
use zkie_graph::node::op_node::integer_sqrt as square;

#[test]
fn sampled_block_roots_fit_component() {
    for seed in 0..100 {
        let trace = run(seed).unwrap();
        let mut values = vec![0i64; 256];
        for (i, w) in trace.square_roots.iter().enumerate() {
            values[i] = i64::try_from(w.radicand).unwrap();
        }
        let computed = square::compute(&values).unwrap();
        for (i, w) in trace.square_roots.iter().enumerate() {
            assert_eq!(i128::from(computed.columns[square::ROOT_COLUMN][i]), w.root);
        }
    }
}

#[test]
fn recorded_block_roots_have_component_proof() {
    use zkie_core::pcs::whir::{Backend, Parameters};
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let trace = run(7).unwrap();
    let mut values = vec![0i64; 256];
    for (i, w) in trace.square_roots.iter().enumerate() {
        values[i] = i64::try_from(w.radicand).unwrap();
    }
    let witness = square::compute(&values).unwrap();
    for (i, w) in trace.square_roots.iter().enumerate() {
        assert_eq!(i128::from(witness.columns[square::ROOT_COLUMN][i]), w.root);
    }
    let (roots, data) = square::commit_witness(&backend, &witness).unwrap();
    let proof = square::prove(&backend, &roots, &data, &witness).unwrap();
    square::verify(&backend, &roots, &proof).unwrap();
}

mod support;

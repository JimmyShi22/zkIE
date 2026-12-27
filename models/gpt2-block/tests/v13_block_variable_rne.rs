use zkie_gpt2_block::numeric::run;
use zkie_graph::node::op_node::rounded_division as variable;

#[test]
fn sampled_block_rounding_records_fit_variable_component() {
    for seed in 0..100 {
        let trace = run(seed).unwrap();
        for chunk in trace.rounds.chunks(256) {
            let mut n = vec![0i64; 256];
            let mut d = vec![1i64; 256];
            for (i, r) in chunk.iter().enumerate() {
                n[i] = i64::try_from(r.numerator).unwrap();
                d[i] = i64::try_from(r.denominator).unwrap();
            }
            let w = variable::compute(&n, &d).unwrap();
            for (i, r) in chunk.iter().enumerate() {
                assert_eq!(
                    i128::from(w.columns[variable::QUOTIENT_COLUMN][i]),
                    r.rounded
                );
            }
        }
    }
}

#[test]
fn recorded_block_rounding_batch_has_component_proof() {
    use zkie_core::pcs::whir::{Backend, Parameters};
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let trace = run(7).unwrap();
    let chunk = &trace.rounds[..256];
    let n: Vec<_> = chunk
        .iter()
        .map(|r| i64::try_from(r.numerator).unwrap())
        .collect();
    let d: Vec<_> = chunk
        .iter()
        .map(|r| i64::try_from(r.denominator).unwrap())
        .collect();
    let witness = variable::compute(&n, &d).unwrap();
    for (i, r) in chunk.iter().enumerate() {
        assert_eq!(
            i128::from(witness.columns[variable::QUOTIENT_COLUMN][i]),
            r.rounded
        );
    }
    let (roots, data) = variable::commit_witness(&backend, &witness).unwrap();
    let proof = variable::prove(&backend, &roots, &data, &witness).unwrap();
    variable::verify(&backend, &roots, &proof).unwrap();
}

mod support;

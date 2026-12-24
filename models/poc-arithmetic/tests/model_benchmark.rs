use zkie_core::pcs::whir::Parameters;
use zkie_engine::{metrics::benchmark as integer_benchmark, Model};
use zkie_poc_arithmetic::model::{Arithmetic, Input, Op, Output, Statement};

#[test]
fn generic_integer_benchmark_uses_real_model_and_public_verifier() {
    let params = Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    };
    let weights: Vec<u64> = (0..256).map(|i| (i * 7) as u64).collect();
    let approved = Arithmetic::new(params, Op::Mul, weights.clone())
        .unwrap()
        .commit()
        .unwrap()
        .dag_id();
    let verifier = Arithmetic::new_verifier(params, Op::Mul, weights.clone(), approved).unwrap();
    let prover = Arithmetic::new(params, Op::Mul, weights.clone()).unwrap();
    let input = Input {
        a: (0..256).map(|i| (i * 3) as u64).collect(),
        b: vec![],
    };
    let expected = Output(input.a.iter().zip(&weights).map(|(a, w)| a * w).collect());
    let statement = Statement {
        input: input.clone(),
        output: expected.clone(),
    };
    let report =
        integer_benchmark::run(&prover, &verifier, &input, &statement, |c| c.public()).unwrap();
    assert_eq!(report.output, expected);
    assert_eq!(
        prover.calls(),
        1,
        "the request-bound inference context should be reused"
    );
    assert!(!report.proof.to_bytes().unwrap().is_empty());
    let mut wrong = expected.clone();
    wrong.0[0] += 1;
    let wrong_statement = Statement {
        input: input.clone(),
        output: wrong,
    };
    let rejected =
        integer_benchmark::run(&prover, &verifier, &input, &wrong_statement, |c| c.public());
    assert!(matches!(rejected, Err(integer_benchmark::Error::Model(_))));
}

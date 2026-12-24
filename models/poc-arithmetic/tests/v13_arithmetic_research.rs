use std::time::Instant;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_poc_arithmetic::model::{Arithmetic, Input, Op, Output, Statement};
#[test]
fn bounded_mul_and_addmul_use_computed_request_context() {
    let p = Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    };
    let weights: Vec<u64> = (0..256).map(|i| (i * 251) as u64).collect();
    for op in [Op::Mul, Op::AddMul] {
        let model = Arithmetic::new(p, op, weights.clone()).unwrap();
        let start = Instant::now();
        let c = model.commit().unwrap();
        let commit = start.elapsed();
        let verifier = Arithmetic::new_verifier(p, op, weights.clone(), c.dag_id()).unwrap();
        let input = Input {
            a: (0..256).map(|i| (i * 113) as u64).collect(),
            b: if op == Op::Mul { vec![] } else { vec![7; 256] },
        };
        let start = Instant::now();
        let ctx = model.inference(&input, &c).unwrap();
        let inference = start.elapsed();
        let start = Instant::now();
        let (out, proof) = model.prove(&input, &c, Some(&ctx)).unwrap();
        let proving = start.elapsed();
        assert_eq!(model.calls(), 1);
        let bytes = proof.to_bytes().unwrap();
        let mut malformed = bytes.clone();
        malformed.push(0);
        assert!(zkie_graph::plan::runtime::Proof::from_bytes(&malformed).is_err());
        let proof = zkie_graph::plan::runtime::Proof::from_bytes(&bytes).unwrap();
        let expected = Output(
            (0..256)
                .map(|i| (input.a[i] + if op == Op::Mul { 0 } else { input.b[i] }) * weights[i])
                .collect(),
        );
        assert_eq!(out, expected);
        let start = Instant::now();
        assert!(verifier
            .verify(
                &Statement {
                    input: input.clone(),
                    output: out.clone()
                },
                &c.public(),
                &proof
            )
            .is_ok());
        let verification = start.elapsed();
        let unapproved = Arithmetic::new_verifier(
            p,
            op,
            weights.clone(),
            zkie_graph::numeric::contract::ProofDagId([0; 32]),
        )
        .unwrap();
        assert!(unapproved
            .verify(
                &Statement {
                    input: input.clone(),
                    output: out.clone()
                },
                &c.public(),
                &proof
            )
            .is_err());
        println!(
            "op={} commit={:?} inference={:?} proving={:?} verification={:?} proof_bytes={}",
            if op == Op::Mul { "mul" } else { "addmul" },
            commit,
            inference,
            proving,
            verification,
            bytes.len()
        );
        let mut wrong = out.clone();
        wrong.0[4] += 1;
        assert!(verifier
            .verify(
                &Statement {
                    input: input.clone(),
                    output: wrong
                },
                &c.public(),
                &proof
            )
            .is_err());
        let mut changed = input.clone();
        changed.a[1] += 1;
        let (fresh, _) = model.prove(&changed, &c, Some(&ctx)).unwrap();
        assert_eq!(model.calls(), 2);
        assert_ne!(out, fresh);
        let mut bad = input.clone();
        bad.a[0] = 65536;
        assert!(model.inference(&bad, &c).is_err());
    }
}

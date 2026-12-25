//! Small complete virtual-claim composition. Not a real GPT-2 model proof.
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    node::op_node::linear::{Config, Linear, Range},
    plan::{
        execution::{Phase, Program},
        runtime::{ComputeState, State, Witness},
    },
};
fn compute(
    p: &Program<ComputeState, &'static str>,
    s: &mut ComputeState,
    phase: Phase,
) -> Result<(), &'static str> {
    for &id in p.order() {
        p.run_node(id, phase, s).map_err(|_| "compute")?;
    }
    Ok(())
}
fn drive<'a>(
    p: &Program<State<'a>, &'static str>,
    s: &mut State<'a>,
    phase: Phase,
) -> Result<(), &'static str> {
    for &id in p.order() {
        p.run_node(id, phase, s).map_err(|_| "proof")?;
    }
    Ok(())
}
fn signed(x: i64) -> Scalar {
    if x < 0 {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    } else {
        Scalar::new(x as u64)
    }
}
#[test]
fn natural_projection_claims_close_through_upstream_graphs() {
    let upstream = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let downstream = support::backend(Parameters {
        version: 1,
        num_variables: 9,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let linear = Linear::new(Config {
        rows: 32,
        input_features: 16,
        output_features: 4,
        input_fraction_bits: 2,
        weight_fraction_bits: 2,
        output_fraction_bits: 4,
        quality_budget_numerator: 1,
        quality_budget_denominator: 64,
        input: Range { min: -20, max: 20 },
        weight: Range { min: -5, max: 5 },
        bias: Range { min: -5, max: 5 },
    })
    .unwrap();
    let weights: Vec<i64> = (0..64).map(|i| (i % 7) as i64 - 3).collect();
    let bias = [1, -1, 2, 0];
    let mut inputs = Vec::new();
    let mut data = Vec::new();
    let mut flat = vec![0i64; 32 * 16];
    for chunk in 0..2 {
        let source: Vec<i64> = (0..256).map(|i| ((i + chunk * 3) % 9) as i64 - 4).collect();
        let field: Vec<_> = source.iter().copied().map(signed).collect();
        let mut builder = Builder::new();
        let terminal = builder.terminal();
        let output = builder.add_op(terminal, terminal).unwrap();
        let plan = builder.finish(output, true).unwrap();
        let tables = plan
            .compute_from_terminals(&[(terminal, &field)], compute)
            .unwrap();
        for t in 0..32 {
            for k in 0..8 {
                flat[t * 16 + chunk * 8 + k] = source[t * 8 + k] * 2;
            }
        }
        inputs.push(tables[&output].clone());
        let (root, opening) = upstream.commit(&field, &mut upstream.context()).unwrap();
        data.push((plan, tables, terminal, root, opening));
    }
    let (out, acc) = linear.compute_with_witness(&flat, &weights, &bias).unwrap();
    let committed = linear.commit_weights(&downstream, &weights).unwrap();
    let committed_bias = linear.commit_bias(&downstream, &bias).unwrap();
    let (proof, claims) = linear
        .prove_natural_virtual(
            &downstream,
            &committed,
            &committed_bias,
            &out,
            &acc,
            b"bound-request",
            3,
            &inputs,
        )
        .unwrap();
    let mut upstream_proofs = Vec::new();
    for ((plan, tables, terminal, root, opening), expected) in data.iter().zip(&claims) {
        let roots = HashMap::from([(*terminal, root.clone())]);
        let witness = Witness {
            tables: tables.iter().map(|(s, v)| (*s, v.as_slice())).collect(),
            openings: HashMap::from([(*terminal, opening.clone())]),
        };
        upstream_proofs.push(
            plan.clone()
                .prove_claims(&upstream, &roots, witness, expected, drive)
                .unwrap(),
        );
    }
    let returned = linear
        .verify_natural_virtual(
            &downstream,
            &committed.roots,
            &bias,
            &committed_bias.roots,
            &out,
            b"bound-request",
            3,
            &proof,
        )
        .unwrap();
    for (((plan, _, terminal, root, _), claims), proof) in
        data.iter().zip(&returned).zip(&upstream_proofs)
    {
        plan.clone()
            .verify_claims(
                &upstream,
                &HashMap::from([(*terminal, root.clone())]),
                claims,
                proof,
                drive,
            )
            .unwrap();
    }
    let mut wrong = out.clone();
    wrong[0] += 1;
    assert!(linear
        .verify_natural_virtual(
            &downstream,
            &committed.roots,
            &bias,
            &committed_bias.roots,
            &wrong,
            b"bound-request",
            3,
            &proof
        )
        .is_err());
}

mod support;

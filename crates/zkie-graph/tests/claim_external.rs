//! Root claims are supplied by a consumer and must all close through the plan.
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    plan::{
        execution::{Phase, Program},
        runtime::{ComputeState, State, Witness},
    },
    Claim,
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
fn eval(values: &[Scalar], point: &[Scalar]) -> Scalar {
    let mut a = values.to_vec();
    for &r in point {
        a = a
            .chunks_exact(2)
            .map(|x| x[0] + (x[1] - x[0]) * r)
            .collect();
    }
    assert_eq!(a.len(), 1);
    a[0]
}
#[test]
fn multiple_external_root_claims_are_closed() {
    let mut builder = Builder::new();
    let x = builder.terminal();
    let root = builder.add_op(x, x).unwrap();
    let plan = builder.finish(root, true).unwrap();
    let input: Vec<_> = (0..256).map(|x| Scalar::new(x)).collect();
    let tables = plan
        .compute_from_terminals(&[(x, &input)], compute)
        .unwrap();
    let output = &tables[&root];
    let points = [vec![Scalar::new(3); 8], vec![Scalar::new(9); 8]];
    let claims: Vec<_> = points
        .into_iter()
        .map(|point| Claim {
            value: eval(output, &point),
            point,
        })
        .collect();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let (committed, data) = backend.commit(&input, &mut backend.context()).unwrap();
    let roots = HashMap::from([(x, committed)]);
    let witness = Witness {
        tables: tables
            .iter()
            .map(|(slot, t)| (*slot, t.as_slice()))
            .collect(),
        openings: HashMap::from([(x, data)]),
    };
    let proof = plan
        .clone()
        .prove_claims(&backend, &roots, witness, &claims, drive)
        .unwrap();
    plan.clone()
        .verify_claims(&backend, &roots, &claims, &proof, drive)
        .unwrap();
    let mut altered = claims.clone();
    altered[1].value += Scalar::new(1);
    assert!(plan
        .clone()
        .verify_claims(&backend, &roots, &altered, &proof, drive)
        .is_err());
    assert!(plan
        .clone()
        .verify_claims(&backend, &roots, &claims[..1], &proof, drive)
        .is_err());
}

mod support;

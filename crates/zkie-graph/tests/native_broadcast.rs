use std::collections::HashMap;
use zkie_core::pcs::whir::{Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    plan::{
        execution::{Phase, Program},
        runtime::{ComputeState, State, Witness},
    },
};
fn drive<'a>(
    p: &Program<State<'a>, &'static str>,
    s: &mut State<'a>,
    phase: Phase,
) -> Result<(), &'static str> {
    for &id in p.order() {
        p.run_node(id, phase, s).map_err(|_| "dispatch")?;
    }
    Ok(())
}
fn compute(
    p: &Program<ComputeState, &'static str>,
    s: &mut ComputeState,
    phase: Phase,
) -> Result<(), &'static str> {
    for &id in p.order() {
        p.run_node(id, phase, s).map_err(|_| "dispatch")?;
    }
    Ok(())
}
#[test]
fn native_source_routes_multiple_axes_and_rejects_wrong_output() {
    let mut builder = Builder::new();
    let x = builder.native_terminal(6, false).unwrap();
    let y = builder
        .native_broadcast(x, 8, vec![0, 2, 3, 4, 5, 7])
        .unwrap();
    let plan = builder.finish(y, true).unwrap();
    let input: Vec<_> = (0..64).map(|x| Scalar::new((x + 5) as u64)).collect();
    let tables = plan
        .compute_from_terminals(&[(x, &input)], compute)
        .unwrap();
    let output = tables[&y].clone();
    for i in 0..256 {
        let axes = [0, 2, 3, 4, 5, 7];
        let j = axes
            .iter()
            .enumerate()
            .fold(0, |acc, (k, a)| acc | (((i >> a) & 1) << k));
        assert_eq!(output[i], input[j]);
    }
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let native = b.with_num_variables(6).unwrap();
    let (root, data) = native.commit(&input, &mut native.context()).unwrap();
    let roots = HashMap::from([(x, root)]);
    let witness = Witness {
        tables: tables.iter().map(|(s, v)| (*s, v.as_slice())).collect(),
        openings: HashMap::from([(x, data)]),
    };
    let proof = plan
        .clone()
        .prove(&b, &roots, witness, &output, drive)
        .unwrap();
    plan.clone()
        .verify(&b, &roots, &output, &proof, drive)
        .unwrap();
    let encoded = proof.to_bytes().unwrap();
    let restored = zkie_graph::plan::runtime::Proof::from_bytes(&encoded).unwrap();
    plan.clone()
        .verify(&b, &roots, &output, &restored, drive)
        .unwrap();
    let mut wrong = output;
    wrong[3] += Scalar::new(1);
    assert!(plan.verify(&b, &roots, &wrong, &restored, drive).is_err());
}
mod support;

#[test]
fn shared_native_source_closes_distinct_broadcast_claims() {
    let mut builder = Builder::new();
    let x = builder.native_terminal(6, false).unwrap();
    let a = builder
        .native_broadcast(x, 8, vec![0, 1, 2, 3, 4, 5])
        .unwrap();
    let b = builder
        .native_broadcast(x, 8, vec![2, 3, 4, 5, 6, 7])
        .unwrap();
    let y = builder.add_op(a, b).unwrap();
    assert!(builder.native_broadcast(x, 8, vec![0, 0]).is_err());
    let plan = builder.finish(y, true).unwrap();
    let input: Vec<_> = (0..64).map(|i| Scalar::new((3 * i + 1) as u64)).collect();
    let tables = plan
        .compute_from_terminals(&[(x, &input)], compute)
        .unwrap();
    let output = tables[&y].clone();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let native = backend.with_num_variables(6).unwrap();
    let (root, data) = native.commit(&input, &mut native.context()).unwrap();
    let roots = HashMap::from([(x, root)]);
    let witness = Witness {
        tables: tables.iter().map(|(s, v)| (*s, v.as_slice())).collect(),
        openings: HashMap::from([(x, data)]),
    };
    let proof = plan
        .clone()
        .prove(&backend, &roots, witness, &output, drive)
        .unwrap();
    plan.clone()
        .verify(&backend, &roots, &output, &proof, drive)
        .unwrap();
    let mut corrupted = input;
    corrupted[0] += Scalar::new(1);
    let (bad_root, _) = native.commit(&corrupted, &mut native.context()).unwrap();
    assert!(plan
        .verify(
            &backend,
            &HashMap::from([(x, bad_root)]),
            &output,
            &proof,
            drive
        )
        .is_err());
}

#[test]
fn verifier_owned_constant_needs_no_commitment_and_is_bound() {
    let mut builder = Builder::new();
    let x = builder.terminal();
    let constant = builder.public_constant(Scalar::new(7));
    let y = builder.add_op(x, constant).unwrap();
    let plan = builder.finish(y, true).unwrap();
    let input: Vec<_> = (0..256).map(|i| Scalar::new(i as u64)).collect();
    let tables = plan
        .compute_from_terminals(&[(x, &input)], compute)
        .unwrap();
    let output = tables[&y].clone();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let (root, data) = backend.commit(&input, &mut backend.context()).unwrap();
    let roots = HashMap::from([(x, root)]);
    let witness = Witness {
        tables: tables.iter().map(|(s, v)| (*s, v.as_slice())).collect(),
        openings: HashMap::from([(x, data)]),
    };
    let proof = plan
        .clone()
        .prove(&backend, &roots, witness, &output, drive)
        .unwrap();
    plan.clone()
        .verify(&backend, &roots, &output, &proof, drive)
        .unwrap();
    let mut changed = Builder::new();
    let xx = changed.terminal();
    let cc = changed.public_constant(Scalar::new(8));
    let yy = changed.add_op(xx, cc).unwrap();
    let changed = changed.finish(yy, true).unwrap();
    assert!(changed
        .verify(&backend, &roots, &output, &proof, drive)
        .is_err());
}

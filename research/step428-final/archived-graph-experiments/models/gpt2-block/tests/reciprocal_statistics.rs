mod support;
use std::collections::HashMap;
use zkie_core::pcs::whir::{Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    node::op_node::layer_norm::reciprocal_statistics::{self, Config},
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
};

fn plan() -> (Plan, [Slot; 4], Slot) {
    let mut g = Builder::new();
    let slots = [g.terminal(), g.terminal(), g.terminal(), g.terminal()];
    let stats = reciprocal_statistics::append(
        &mut g,
        Config {
            chunks: 1,
            feature_bits: 8,
            quotient_bits: 18,
            limb_bits: 20,
            limbs: 3,
        },
        &slots[..1],
        &[vec![slots[1]], vec![slots[2]], vec![slots[3]]],
    )
    .unwrap();
    let mut all = vec![stats.quotient_sum, stats.quotient_square_sum];
    all.extend(stats.remainder_sums);
    all.extend(stats.quotient_remainder_sums);
    all.extend(stats.remainder_product_sums.into_iter().flatten());
    let mut root = all[0];
    for &slot in &all[1..] {
        root = g.add_op(root, slot).unwrap();
    }
    (g.finish(root, true).unwrap(), slots, root)
}
#[test]
fn row_statistics_proof_and_wrong_output() {
    let (plan, slots, root) = plan();
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let data: Vec<Vec<i64>> = (0..4)
        .map(|k| {
            (0..256)
                .map(|i| if k == 0 { i - 128 } else { (i * (k + 1)) % 61 })
                .collect()
        })
        .collect();
    let mut expected = 0i64;
    for i in 0..256 {
        let z = data[0][i];
        let r = [data[1][i], data[2][i], data[3][i]];
        expected += z + z * z + r.iter().sum::<i64>() + r.iter().map(|v| z * v).sum::<i64>();
        for a in r {
            for b in r {
                expected += a * b;
            }
        }
    }
    let mut values = HashMap::new();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (&slot, row) in slots.iter().zip(data) {
        let table: Vec<_> = row
            .into_iter()
            .map(zkie_core::protocols::range::signed)
            .collect();
        let (c, d) = backend.commit(&table, &mut backend.context()).unwrap();
        values.insert(slot, table);
        roots.insert(slot, c);
        openings.insert(slot, d);
    }
    let args: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let tables = plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let output = tables[&root].clone();
    assert!(output.iter().all(|&v| v == Scalar::new(expected as u64)));
    let witness = Witness {
        tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings,
    };
    let proof = plan
        .prove(&backend, &roots, witness, &output, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let (verify, _, _) = self::plan();
    verify
        .verify(&backend, &roots, &output, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let mut bad = output.clone();
    bad[0] += Scalar::new(1);
    let (verify, _, _) = self::plan();
    assert!(verify
        .verify(&backend, &roots, &bad, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

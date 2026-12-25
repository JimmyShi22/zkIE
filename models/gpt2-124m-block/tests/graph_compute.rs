#[path = "common/legacy_graph.rs"]
mod legacy_graph;
use legacy_graph::{build, GraphKind};
use serde_json::Value;
use std::collections::HashMap;
use zkie_core::pcs::whir::Scalar;
fn scalar(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
fn vec(v: &Value) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}
#[test]
fn real_two_rows_match_all_graphs() {
    for (case_index, source) in [
        include_str!("fixtures/calibration.json"),
        include_str!("fixtures/validation.json"),
    ]
    .into_iter()
    .enumerate()
    {
        let data: Value = serde_json::from_str(source).unwrap();
        let rows = &data["cases"][0]["rows"];
        let x = [vec(&rows[0]["X"]), vec(&rows[1]["X"])];
        let g = vec(&rows[0]["G"]);
        let beta = vec(&rows[0]["beta"]);
        let y = [vec(&rows[0]["Y"]), vec(&rows[1]["Y"])];
        for kind in [
            GraphKind::Mean,
            GraphKind::Scale,
            GraphKind::Output(0),
            GraphKind::Output(1),
            GraphKind::Output(2),
            GraphKind::Output(3),
            GraphKind::Output(4),
            GraphKind::Output(5),
        ] {
            let b = build(kind).unwrap();
            let mut v: HashMap<&str, Vec<Scalar>> = HashMap::new();
            for i in 0..6 {
                let k = ["x0", "x1", "x2", "x3", "x4", "x5"][i];
                let vals = (0..256)
                    .map(|j| scalar(x[j / 128][i * 128 + j % 128]))
                    .collect();
                v.insert(k, vals);
            }
            for (key, row, field) in [
                ("a0", 0, "A"),
                ("a1", 1, "A"),
                ("b0", 0, "B"),
                ("b1", 1, "B"),
            ] {
                v.insert(key, vec![scalar(rows[row][field].as_i64().unwrap()); 256]);
            }
            for (key, val) in [
                ("count", 768),
                ("epsilon", 503),
                ("one", 1),
                ("lmin", 64),
                ("target", 1816186),
                ("scale", 256),
            ] {
                v.insert(key, vec![scalar(val); 256]);
            }
            v.insert(
                "mask0",
                (0..256).map(|j| scalar(i64::from(j < 128))).collect(),
            );
            v.insert(
                "mask1",
                (0..256).map(|j| scalar(i64::from(j >= 128))).collect(),
            );
            if let GraphKind::Output(i) = kind {
                v.insert(
                    "gamma",
                    (0..256).map(|j| scalar(g[i * 128 + j % 128])).collect(),
                );
                v.insert(
                    "beta",
                    (0..256).map(|j| scalar(beta[i * 128 + j % 128])).collect(),
                );
            }
            let inputs: Vec<_> = b
                .slots
                .iter()
                .map(|(name, slot)| (*slot, v[name].as_slice()))
                .collect();
            let tables = b
                .plan
                .compute_from_terminals(&inputs, |p, s, phase| {
                    zkie_engine::scheduler::serial::execute_program(p, phase, s)
                        .map_err(|_| "dispatch")
                })
                .unwrap();
            let expected: Vec<_> = match kind {
                GraphKind::Mean | GraphKind::Scale => vec![scalar(0); 256],
                GraphKind::Output(i) => (0..256)
                    .map(|j| scalar(y[j / 128][i * 128 + j % 128]))
                    .collect(),
            };
            assert_eq!(tables[&b.root], expected, "{:?}", kind);
            if case_index == 0 && kind == GraphKind::Scale {
                use zkie_core::pcs::whir::{Backend, Parameters};
                use zkie_graph::plan::runtime::Witness;
                let backend = support::backend(Parameters {
                    version: 1,
                    num_variables: 8,
                    security_bits: 32,
                    pow_bits: 10,
                })
                .unwrap();
                let mut roots = HashMap::new();
                let mut data = HashMap::new();
                for (slot, table) in &inputs {
                    let (r, d) = backend.commit(table, &mut backend.context()).unwrap();
                    roots.insert(*slot, r);
                    data.insert(*slot, d);
                }
                let w = Witness {
                    tables: tables.iter().map(|(k, v)| (*k, v.as_slice())).collect(),
                    openings: data,
                };
                let p = b
                    .plan
                    .prove(&backend, &roots, w, &expected, |p, s, phase| {
                        zkie_engine::scheduler::serial::execute_program(p, phase, s)
                            .map_err(|_| "dispatch")
                    })
                    .unwrap();
                let bytes = p.to_bytes().unwrap();
                eprintln!("scale graph proof bytes={}", bytes.len());
                let p = zkie_graph::plan::runtime::Proof::from_bytes(&bytes).unwrap();
                build(kind)
                    .unwrap()
                    .plan
                    .verify(&backend, &roots, &expected, &p, |p, s, phase| {
                        zkie_engine::scheduler::serial::execute_program(p, phase, s)
                            .map_err(|_| "dispatch")
                    })
                    .unwrap();
            }
        }
    }
}

mod support;

#![cfg(feature = "legacy-research")]
//! Linked restricted rescaling and EXP table lookup, not a Softmax Model.
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::rescale_exp as stage;
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
#[test]
fn linked_rescale_to_committed_exp_table() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let scale = 1i64 << 23;
    let z: Vec<_> = (0..256)
        .map(|i| {
            if i == 0 {
                0
            } else {
                -(i as i64) * scale + scale / 4
            }
        })
        .collect();
    let raw = include_bytes!("../../../research/v13-step3/results/table-a4-b22.u64le");
    let table: Vec<_> = raw
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let output = stage::compute(&z, &table).unwrap();
    let zin: Vec<_> = z.iter().map(|&x| signed(x)).collect();
    let tout: Vec<_> = output.iter().copied().map(Scalar::new).collect();
    let tab: Vec<_> = table.iter().copied().map(Scalar::new).collect();
    let (ir, id) = b.commit(&zin, &mut b.context()).unwrap();
    let (or, od) = b.commit(&tout, &mut b.context()).unwrap();
    let (tr, td) = b.commit(&tab, &mut b.context()).unwrap();
    let statement = stage::Statement {
        input: ir,
        output: or,
        table: tr,
    };
    let data = stage::Data {
        input: id,
        output: od,
        table: td,
    };
    let proof = stage::prove(&b, &statement, &data, &z, &table).unwrap();
    assert!(stage::verify(&b, &statement, &proof).is_ok());
    let mut altered = zin.clone();
    altered[0] += Scalar::new(1);
    let (bad, _) = b.commit(&altered, &mut b.context()).unwrap();
    let wrong = stage::Statement {
        input: bad,
        output: statement.output.clone(),
        table: statement.table.clone(),
    };
    assert!(stage::verify(&b, &wrong, &proof).is_err());
    let mut outside = z;
    outside[0] = -256 * scale;
    assert!(stage::compute(&outside, &table).is_err());
}

mod support;

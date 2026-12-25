//! Full 256-item row inside the fixed table domain. Not a complete Model.
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::softmax_proof as sm;
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
#[test]
fn committed_softmax_full_row_inside_table() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let scale = 1i64 << 23;
    let x: Vec<_> = (0..256).map(|i| -(i as i64) * scale + 123).collect();
    let raw = include_bytes!("../../../research/v13-step3/results/table-a4-b22.u64le");
    let table: Vec<_> = raw
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let y = sm::compute(&x, &table).unwrap();
    // Checked-in values are produced by an independent exact-integer script.
    let raw = include_str!("../../../research/v13-step3/results/row-reference-y.txt");
    let reference: Vec<i64> = raw.lines().map(|v| v.parse().unwrap()).collect();
    assert_eq!(y, reference);
    let xs: Vec<_> = x.iter().map(|v| signed(*v)).collect();
    let ys: Vec<_> = y.iter().map(|v| Scalar::new(*v as u64)).collect();
    let table_scalars: Vec<_> = table.iter().copied().map(Scalar::new).collect();
    let (xr, xd) = b.commit(&xs, &mut b.context()).unwrap();
    let (yr, yd) = b.commit(&ys, &mut b.context()).unwrap();
    let (tr, td) = b.commit(&table_scalars, &mut b.context()).unwrap();
    let s = sm::Statement {
        x: xr,
        y: yr,
        table: tr,
    };
    let d = sm::Data {
        x: xd,
        y: yd,
        table: td,
    };
    let p = sm::prove(&b, &s, &d, &x, &table).unwrap();
    assert!(sm::verify(&b, &s, &p).is_ok());
    let mut bad = ys;
    bad[255] += Scalar::new(1);
    let (wrong, _) = b.commit(&bad, &mut b.context()).unwrap();
    let wrong = sm::Statement {
        x: s.x.clone(),
        y: wrong,
        table: s.table.clone(),
    };
    assert!(sm::verify(&b, &wrong, &p).is_err());
    let mut outside = x;
    outside[255] = -256 * scale;
    assert_eq!(sm::compute(&outside, &table).unwrap()[255], 0);
}

mod support;

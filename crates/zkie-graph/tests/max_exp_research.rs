#![cfg(feature = "legacy-research")]
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::maximum_exp as stage;
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
#[test]
fn row_max_to_exp_closes_shared_z() {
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
    let (_, t) = stage::compute(&x, &table).unwrap();
    let xs: Vec<_> = x.iter().map(|v| signed(*v)).collect();
    let ts: Vec<_> = t.iter().copied().map(Scalar::new).collect();
    let tab: Vec<_> = table.iter().copied().map(Scalar::new).collect();
    let (xr, xd) = b.commit(&xs, &mut b.context()).unwrap();
    let (tr, td) = b.commit(&ts, &mut b.context()).unwrap();
    let (lr, ld) = b.commit(&tab, &mut b.context()).unwrap();
    let s = stage::Statement {
        x: xr,
        t: tr,
        table: lr,
    };
    let d = stage::Data {
        x: xd,
        t: td,
        table: ld,
    };
    let p = stage::prove(&b, &s, &d, &x, &table).unwrap();
    assert!(stage::verify(&b, &s, &p).is_ok());
    let mut bad = ts;
    bad[2] += Scalar::new(1);
    let (wrong, _) = b.commit(&bad, &mut b.context()).unwrap();
    let wrong = stage::Statement {
        x: s.x.clone(),
        t: wrong,
        table: s.table.clone(),
    };
    assert!(stage::verify(&b, &wrong, &p).is_err());
}

mod support;

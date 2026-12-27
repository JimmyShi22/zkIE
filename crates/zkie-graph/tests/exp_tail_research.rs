#![cfg(feature = "legacy-research")]
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::exp_tail as stage;
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
#[test]
fn table_and_zero_tail_share_constrained_branches() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let scale = 1i64 << 23;
    let mut z: Vec<_> = (0..256).map(|i| -(i as i64) * scale).collect();
    z[0] = 0;
    z[1] = -255 * scale;
    z[2] = -256 * scale;
    z[3] = -257 * scale;
    z[4] = -(1i64 << 35);
    let raw = include_bytes!("../../../research/v13-step3/results/table-a4-b22.u64le");
    let table: Vec<_> = raw
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let t = stage::compute(&z, &table).unwrap();
    assert_eq!(t[0], 1 << 22);
    assert_eq!(t[1], table[0]);
    assert_eq!(&t[2..5], &[0, 0, 0]);
    let zs: Vec<_> = z.iter().map(|v| signed(*v)).collect();
    let ts: Vec<_> = t.iter().copied().map(Scalar::new).collect();
    let tab: Vec<_> = table.iter().copied().map(Scalar::new).collect();
    let (zr, zd) = b.commit(&zs, &mut b.context()).unwrap();
    let (tr, td) = b.commit(&ts, &mut b.context()).unwrap();
    let (lr, ld) = b.commit(&tab, &mut b.context()).unwrap();
    let s = stage::Statement {
        z: zr,
        t: tr,
        table: lr,
    };
    let d = stage::Data {
        z: zd,
        t: td,
        table: ld,
    };
    let p = stage::prove(&b, &s, &d, &z, &table).unwrap();
    assert!(stage::verify(&b, &s, &p).is_ok());
    let mut bad = ts;
    bad[2] = Scalar::new(1);
    let (wrong, _) = b.commit(&bad, &mut b.context()).unwrap();
    assert!(stage::verify(
        &b,
        &stage::Statement {
            z: s.z.clone(),
            t: wrong,
            table: s.table.clone()
        },
        &p
    )
    .is_err());
    let mut positive = z;
    positive[0] = scale;
    assert!(stage::compute(&positive, &table).is_err());
}

mod support;

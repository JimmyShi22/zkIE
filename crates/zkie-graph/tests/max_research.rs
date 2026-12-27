//! A full 256-item row only, not causal-mask or complete Model coverage.
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::maximum as max;
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
#[test]
fn row_max_and_subtraction_bind_same_input() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let mut x: Vec<_> = (0..256).map(|i| (i as i64 - 130) * 8).collect();
    x[0] = x[255];
    let (c, z) = max::compute(&x).unwrap();
    assert_eq!(c, x[0]);
    assert_eq!(z[0], 0);
    assert_eq!(z[255], 0);
    let xs: Vec<_> = x.iter().map(|x| signed(*x)).collect();
    let zs: Vec<_> = z.iter().map(|x| signed(*x)).collect();
    let (xr, xd) = b.commit(&xs, &mut b.context()).unwrap();
    let (zr, zd) = b.commit(&zs, &mut b.context()).unwrap();
    let s = max::Statement { x: xr, z: zr };
    let d = max::Data { x: xd, z: zd };
    let p = max::prove(&b, &s, &d, &x).unwrap();
    assert!(max::verify(&b, &s, &p).is_ok());
    let mut bad = zs;
    bad[1] += Scalar::new(1);
    let (bad, _) = b.commit(&bad, &mut b.context()).unwrap();
    assert!(max::verify(
        &b,
        &max::Statement {
            x: s.x.clone(),
            z: bad
        },
        &p
    )
    .is_err());
}

mod support;

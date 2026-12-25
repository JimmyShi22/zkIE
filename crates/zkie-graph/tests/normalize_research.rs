use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::normalize as norm;
#[test]
fn integer_normalization_binds_input_and_output() {
    let mut ties = vec![0u64; 256];
    ties[0] = 1 << 22;
    ties[1] = (1 << 22) - 4;
    ties[2] = 1;
    ties[3] = 3;
    let (_, ty) = norm::compute(&ties).unwrap();
    assert_eq!(&ty[..4], &[2097152, 2097150, 0, 2]);
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let mut t = vec![0u64; 256];
    t[0] = 1 << 22;
    t[1] = 1 << 22;
    t[2] = 1 << 22;
    let (a, y) = norm::compute(&t).unwrap();
    assert_eq!(a, 3 * (1 << 22));
    assert_eq!(y[0], 1398101);
    assert_eq!(y[3], 0);
    let ts: Vec<_> = t.iter().copied().map(Scalar::new).collect();
    let ys: Vec<_> = y.iter().map(|v| Scalar::new(*v as u64)).collect();
    let (tr, td) = b.commit(&ts, &mut b.context()).unwrap();
    let (yr, yd) = b.commit(&ys, &mut b.context()).unwrap();
    let s = norm::Statement { t: tr, y: yr };
    let d = norm::Data { t: td, y: yd };
    let p = norm::prove(&b, &s, &d, &t).unwrap();
    assert!(norm::verify(&b, &s, &p).is_ok());
    let mut wrong = ys;
    wrong[0] += Scalar::new(1);
    let (wrong, _) = b.commit(&wrong, &mut b.context()).unwrap();
    assert!(norm::verify(
        &b,
        &norm::Statement {
            t: s.t.clone(),
            y: wrong
        },
        &p
    )
    .is_err());
}

mod support;

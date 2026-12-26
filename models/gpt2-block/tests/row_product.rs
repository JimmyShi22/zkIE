mod support;
use zkie_core::{
    pcs::whir::{Parameters, Scalar},
    protocols::{
        multipoint::Evaluation,
        tensor::{public, row_product},
    },
};

#[test]
fn row_product_reduces_to_two_pending_inputs() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let left: Vec<_> = (0..256).map(|i| Scalar::new((i % 17) as u64)).collect();
    let right: Vec<_> = (0..256).map(|i| Scalar::new((i % 23) as u64)).collect();
    let point: Vec<_> = (0..4).map(|i| Scalar::new((i * 3 + 2) as u64)).collect();
    let rows: Vec<_> = (0..16)
        .map(|i| {
            (0..16).fold(Scalar::new(0), |s, j| {
                s + left[i * 16 + j] * right[i * 16 + j]
            })
        })
        .collect();
    let value = public::evaluate(&point, |i| rows[i]).unwrap();
    let claim = Evaluation { point, value };
    let (p, l, r) = row_product::prove(&b, 4, &claim, b"bound request", &left, &right).unwrap();
    assert_eq!(
        (l.clone(), r.clone()),
        row_product::verify(&b, 4, &claim, b"bound request", &p).unwrap()
    );
    assert_eq!(l.value, public::evaluate(&l.point, |i| left[i]).unwrap());
    assert_eq!(r.value, public::evaluate(&r.point, |i| right[i]).unwrap());
    let mut wrong = claim.clone();
    wrong.value += Scalar::new(1);
    assert!(row_product::verify(&b, 4, &wrong, b"bound request", &p).is_err());
    assert!(row_product::verify(&b, 4, &claim, b"different request", &p).is_err());
    assert!(row_product::verify(&b, 3, &claim, b"bound request", &p).is_err());
}

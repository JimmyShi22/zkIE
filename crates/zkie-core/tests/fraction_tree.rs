use p3_field::Field;
use zkie_core::{
    pcs::whir::{Context, GoldilocksSumcheckField as F, Parameters, Scalar},
    protocols::lookup::fraction_tree,
    Transcript,
};
mod support;
fn eval(v: &[Scalar], p: &[Scalar]) -> Scalar {
    let mut v = v.to_vec();
    for &r in p {
        for i in 0..v.len() / 2 {
            v[i] = v[2 * i] + r * (v[2 * i + 1] - v[2 * i]);
        }
        v.truncate(v.len() / 2);
    }
    v[0]
}
#[test]
fn fraction_tree_terminal_binding_and_negative_controls() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 7,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    for n in [1, 2, 5, 7, 10] {
        let a: Vec<_> = (0..1usize << n)
            .map(|i| Scalar::new((i % 7) as u64))
            .collect();
        let d: Vec<_> = (0..1usize << n)
            .map(|i| Scalar::new(i as u64 + 3))
            .collect();
        let (proof, end) = fraction_tree::prove::<F, Context>(&a, &d, &mut b.context()).unwrap();
        let verified = fraction_tree::verify::<F, Context>(n, &proof, &mut b.context()).unwrap();
        assert_eq!(end.point, verified.point);
        assert_eq!(end.numerator, eval(&a, &end.point));
        assert_eq!(end.denominator, eval(&d, &end.point));
        let sum = a
            .iter()
            .zip(&d)
            .fold(Scalar::new(0), |s, (a, d)| s + *a * d.inverse());
        assert_eq!(proof.numerator, sum * proof.denominator);
        let mut bad = proof.clone();
        bad.denominator = Scalar::new(0);
        assert!(fraction_tree::verify::<F, Context>(n, &bad, &mut b.context()).is_err());
        let mut bad = proof.clone();
        bad.layers.pop();
        assert!(fraction_tree::verify::<F, Context>(n, &bad, &mut b.context()).is_err());
        let mut bad = proof.clone();
        bad.layers[n - 1].children[2] += Scalar::new(1);
        assert!(fraction_tree::verify::<F, Context>(n, &bad, &mut b.context()).is_err());
        let mut c = b.context();
        c.append(b"different-challenge-binding", b"wrong");
        if n > 1 {
            assert!(fraction_tree::verify::<F, Context>(n, &proof, &mut c).is_err());
        }
        let mut bad = d.clone();
        bad[0] = Scalar::new(0);
        assert!(fraction_tree::prove::<F, Context>(&a, &bad, &mut b.context()).is_err());
    }
}

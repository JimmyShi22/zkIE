use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_core::protocols::multipoint::{self, Evaluation};
fn eval(table: &[Scalar], p: &[Scalar]) -> Scalar {
    table
        .iter()
        .enumerate()
        .fold(Scalar::new(0), |sum, (i, v)| {
            sum + *v
                * p.iter().enumerate().fold(Scalar::new(1), |acc, (j, x)| {
                    acc * if (i >> j) & 1 == 1 {
                        *x
                    } else {
                        Scalar::new(1) - *x
                    }
                })
        })
}
#[test]
fn merge_checks_dimensions_and_roundtrips_multiple_shapes() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    for n in [4, 8, 9] {
        let table: Vec<_> = (0..1usize << n)
            .map(|i| Scalar::new((i * 7 + 1) as u64))
            .collect();
        let p: Vec<_> = (0..n).map(|i| Scalar::new((i + 2) as u64)).collect();
        let q: Vec<_> = (0..n).map(|i| Scalar::new((i + 3) as u64)).collect();
        let claims = vec![
            Evaluation {
                value: eval(&table, &p),
                point: p,
            },
            Evaluation {
                value: eval(&table, &q),
                point: q,
            },
        ];
        let (result, proof) = multipoint::prove(&mut b.context(), 3, &claims, &table).unwrap();
        assert_eq!(
            multipoint::verify(&mut b.context(), 3, &claims, &proof).unwrap(),
            result
        );
        let mut bad = claims.clone();
        bad[0].point.pop();
        assert!(multipoint::verify(&mut b.context(), 3, &bad, &proof).is_err());
        assert!(
            multipoint::prove(&mut b.context(), 3, &claims, &table[..table.len() - 1]).is_err()
        );
    }
}

mod support;

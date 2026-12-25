//! Equality-polynomial Boolean-basis table in least-significant-bit order.
use super::sumcheck::Field;

/// Returns weights for indices whose bit zero corresponds to `point[0]`.
pub(crate) fn basis<F: Field>(point: &[F::Element], one: F::Element) -> Vec<F::Element> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::EqualityBasis);
    let mut values = vec![one.clone()];
    for r in point {
        let n = values.len();
        values.resize(2 * n, F::zero());
        let complement = F::sub(&one, r);
        for i in 0..n {
            let old = values[i].clone();
            values[i] = F::mul(&old, &complement);
            values[i + n] = F::mul(&old, r);
        }
    }
    values
}

#[cfg(test)]
mod tests {
    use super::basis;
    use crate::pcs::whir::{GoldilocksSumcheckField as F, Scalar};
    use crate::protocols::sumcheck::sumcheck::Field;

    #[test]
    fn lsb_basis_matches_independent_product_including_empty_point() {
        for n in 0..=11 {
            let point: Vec<_> = (0..n).map(|i| Scalar::new((i * 73 + 3) as u64)).collect();
            let actual = basis::<F>(&point, Scalar::new(1));
            let expected: Vec<_> = (0..(1 << n))
                .map(|index| {
                    point
                        .iter()
                        .enumerate()
                        .fold(Scalar::new(1), |w, (bit, r)| {
                            F::mul(
                                &w,
                                &if (index >> bit) & 1 == 1 {
                                    *r
                                } else {
                                    F::sub(&Scalar::new(1), r)
                                },
                            )
                        })
                })
                .collect();
            assert_eq!(actual, expected, "variables={n}");
        }
    }
}

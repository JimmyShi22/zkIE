//! Exact elementwise addition and its linear evaluation relation.
//! A successful relation check does not authenticate either input: the caller
//! must authenticate both claims at the same point before accepting it.
use crate::Claim;
use zkie_core::protocols::sumcheck::sumcheck::Field;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidShape,
    PointMismatch,
    ValueMismatch,
}

/// Bound exact integer scaling and addition in the centered Goldilocks range.
pub fn checked_scaled_bound(
    input_min: i64,
    input_max: i64,
    other_abs: i128,
    scale: u64,
) -> Result<i64, &'static str> {
    const CENTER: i128 = 9_223_372_034_707_292_160;
    if input_min > input_max || other_abs < 0 || scale == 0 {
        return Err("scaled add configuration");
    }
    let input_abs = i128::from(input_min).abs().max(i128::from(input_max).abs());
    let scaled = input_abs
        .checked_mul(i128::from(scale))
        .ok_or("scaled add bound")?;
    let bound = other_abs.checked_add(scaled).ok_or("scaled add bound")?;
    if scaled >= CENTER || bound >= CENTER || bound > i128::from(i64::MAX) {
        return Err("residual field wrap");
    }
    i64::try_from(bound).map_err(|_| "scaled add bound")
}

pub struct AddNode;
impl AddNode {
    pub fn compute<F: Field>(a: &[F::Element], b: &[F::Element]) -> Result<Vec<F::Element>, Error> {
        if a.len() != b.len() || !a.len().is_power_of_two() {
            return Err(Error::InvalidShape);
        }
        Ok(a.iter().zip(b).map(|(x, y)| F::add(x, y)).collect())
    }
    /// Reduce y = coefficient * public_input + other at the same point.
    /// The caller authenticates the public evaluation and closes the returned
    /// claim against the producer of the other input.
    pub fn reduce_scaled_public<F: Field>(
        out: &Claim<Vec<F::Element>, F::Element>,
        public_input: &Claim<Vec<F::Element>, F::Element>,
        coefficient: &F::Element,
    ) -> Result<Claim<Vec<F::Element>, F::Element>, Error> {
        if out.point != public_input.point {
            return Err(Error::PointMismatch);
        }
        let scaled = Claim {
            point: public_input.point.clone(),
            value: F::mul(&public_input.value, coefficient),
        };
        let other = Claim {
            point: out.point.clone(),
            value: F::sub(&out.value, &scaled.value),
        };
        Self::verify::<F>(out, &scaled, &other)?;
        Ok(other)
    }
    /// The output and both input claims refer to the same multilinear point.
    /// Calling this before the input claims are authenticated only creates a
    /// pending relation; it does not close the verification obligation.
    pub fn verify<F: Field>(
        out: &Claim<Vec<F::Element>, F::Element>,
        a: &Claim<Vec<F::Element>, F::Element>,
        b: &Claim<Vec<F::Element>, F::Element>,
    ) -> Result<(), Error> {
        if out.point != a.point || out.point != b.point {
            return Err(Error::PointMismatch);
        }
        if out.value != F::add(&a.value, &b.value) {
            return Err(Error::ValueMismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct F;
    impl Field for F {
        type Element = u32;
        fn zero() -> u32 {
            0
        }
        fn add(a: &u32, b: &u32) -> u32 {
            (a + b) % 17
        }
        fn sub(a: &u32, b: &u32) -> u32 {
            (a + 17 - b) % 17
        }
        fn mul(a: &u32, b: &u32) -> u32 {
            (a * b) % 17
        }
        fn encode(a: &u32) -> Vec<u8> {
            a.to_le_bytes().to_vec()
        }
    }
    #[test]
    fn integer_bound_checks_centered_field() {
        assert_eq!(checked_scaled_bound(-2, 1, 5, 4), Ok(13));
        assert!(checked_scaled_bound(-1, 1, 9_223_372_034_707_292_159, 2).is_err());
        assert!(checked_scaled_bound(1, -1, 5, 4).is_err());
    }
    #[test]
    fn exact_relation_requires_same_point_and_values() {
        let a = Claim {
            point: vec![3, 4],
            value: 5,
        };
        let b = Claim {
            point: vec![3, 4],
            value: 14,
        };
        let out = Claim {
            point: vec![3, 4],
            value: 2,
        };
        assert_eq!(AddNode::verify::<F>(&out, &a, &b), Ok(()));
        assert_eq!(
            AddNode::verify::<F>(
                &Claim {
                    point: vec![4, 3],
                    value: 2
                },
                &a,
                &b
            ),
            Err(Error::PointMismatch)
        );
        assert_eq!(
            AddNode::verify::<F>(
                &Claim {
                    point: vec![3, 4],
                    value: 3
                },
                &a,
                &b
            ),
            Err(Error::ValueMismatch)
        );
        let reduced = AddNode::reduce_scaled_public::<F>(&out, &a, &3).unwrap();
        assert_eq!(reduced.value, 4);
        assert_eq!(
            AddNode::reduce_scaled_public::<F>(
                &out,
                &Claim {
                    point: vec![4, 3],
                    value: 5
                },
                &3
            ),
            Err(Error::PointMismatch)
        );
        assert_eq!(AddNode::compute::<F>(&[1, 2], &[3, 4]), Ok(vec![4, 6]));
        assert_eq!(
            AddNode::compute::<F>(&[1], &[2, 3]),
            Err(Error::InvalidShape)
        );
    }
}

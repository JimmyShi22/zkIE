//! Graph adapter for the experimental fixed-size range proof.
use crate::node::data_node::GraphBoundary;
pub use core::Proof;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData};
use zkie_core::protocols::range as core;
pub fn prove(
    b: &Backend,
    r: &Commitment,
    d: ProverData,
    v: &[i64],
    min: i64,
    width: u8,
) -> Result<Proof, &'static str> {
    core::prove(&GraphBoundary, b, r, d, v, min, width)
}
pub fn verify(
    b: &Backend,
    r: &Commitment,
    min: i64,
    width: u8,
    p: &Proof,
) -> Result<(), &'static str> {
    core::verify(&GraphBoundary, b, r, min, width, p)
}
#[cfg(test)]
use core::{checked_bounds, signed};
#[cfg(test)]
use zkie_core::pcs::whir::Scalar;
#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn verifies_committed_values_and_rejects_wrong_root() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let values: Vec<_> = (0..256).map(|x| x as i64 - 128).collect();
        let x: Vec<_> = values.iter().map(|x| signed(*x)).collect();
        let (root, data) = backend.commit(&x, &mut backend.context()).unwrap();
        let mut proof = prove(&backend, &root, data, &values, -128, 8).unwrap();
        assert_eq!(verify(&backend, &root, -128, 8, &proof), Ok(()));
        proof.research_shift_bit(0, Scalar::new(1));
        assert!(verify(&backend, &root, -128, 8, &proof).is_err());
        proof.research_shift_bit(0, Scalar::new(0) - Scalar::new(1));
        proof.research_shift_boolean(0, Scalar::new(1));
        assert!(verify(&backend, &root, -128, 8, &proof).is_err());
        proof.research_shift_boolean(0, Scalar::new(0) - Scalar::new(1));
        let other = vec![Scalar::new(256); 256];
        let (bad, bad_data) = backend.commit(&other, &mut backend.context()).unwrap();
        assert!(verify(&backend, &bad, -128, 8, &proof).is_err());
        assert!(verify(&backend, &root, -127, 8, &proof).is_err());
        assert!(verify(&backend, &root, -128, 7, &proof).is_err());
        assert!(checked_bounds(i64::MAX, 8).is_err());
        assert!(prove(&backend, &bad, bad_data, &values, -128, 8).is_err());
    }
}

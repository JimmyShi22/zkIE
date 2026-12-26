//! Direct multilinear evaluation of a verifier-owned deterministic tensor.
use crate::pcs::whir::{GoldilocksSumcheckField as F, Scalar};
use crate::protocols::shape::Shape;

/// The caller defines the public layout and binds its parameters to the
/// statement. Coordinates and linear indices use the LSB-first MLE convention.
pub fn evaluate(
    point: &[Scalar],
    mut value_at: impl FnMut(usize) -> Scalar,
) -> Result<Scalar, &'static str> {
    let shape = Shape::new(point.len())?;
    let weights = crate::protocols::sumcheck::equality::basis::<F>(point, Scalar::new(1));
    if weights.len() != shape.lanes() {
        return Err("public tensor shape");
    }
    Ok(weights
        .into_iter()
        .enumerate()
        .fold(Scalar::new(0), |a, (i, w)| a + w * value_at(i)))
}

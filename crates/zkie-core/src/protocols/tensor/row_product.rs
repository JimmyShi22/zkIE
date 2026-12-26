//! Reduce a caller-authenticated row-product-sum claim to pending input claims.
//! This is a field relation, not a range proof. The caller must bind its
//! request and upstream data before challenges, authenticate the supplied
//! output claim, and close both returned claims against their producers.
use crate::{
    pcs::whir::{Backend, Context, GoldilocksSumcheckField as F, Scalar},
    protocols::{
        multipoint::Evaluation,
        sumcheck::{mul_reduction, sumcheck::Field},
    },
    Transcript,
};
use p3_field::Field as P3Field;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    reduction: mul_reduction::Proof<Scalar>,
    left_value: Scalar,
    right_value: Scalar,
}

fn setup(
    b: &Backend,
    feature_bits: usize,
    claim: &Evaluation,
    binding: &[u8],
) -> Result<(Context, Vec<Scalar>, Scalar), &'static str> {
    if binding.is_empty()
        || feature_bits == 0
        || feature_bits > 20
        || claim.point.len().checked_add(feature_bits) != Some(b.num_variables())
    {
        return Err("row product shape or binding");
    }
    let mut ctx = b.context();
    ctx.append(b"zkie-row-product-reduction-v1", binding);
    ctx.append(
        b"row-product-feature-bits",
        &(feature_bits as u64).to_le_bytes(),
    );
    for p in &claim.point {
        ctx.append(b"row-product-row-point", &F::encode(p));
    }
    ctx.append(b"row-product-row-value", &F::encode(&claim.value));
    let half = Scalar::new(2).inverse();
    let mut point = vec![half; feature_bits];
    point.extend_from_slice(&claim.point);
    let value = claim.value * Scalar::new(1u64 << feature_bits).inverse();
    Ok((ctx, point, value))
}

/// Returns a proof plus two *pending* claims; it does not open or bind inputs.
pub fn prove(
    b: &Backend,
    feature_bits: usize,
    claim: &Evaluation,
    binding: &[u8],
    left: &[Scalar],
    right: &[Scalar],
) -> Result<(Proof, Evaluation, Evaluation), &'static str> {
    let (mut ctx, point, value) = setup(b, feature_bits, claim, binding)?;
    let (sum, reduction, end) = mul_reduction::prove::<F, Context>(left, right, &point, &mut ctx)
        .map_err(|_| "row product prove")?;
    if sum != value {
        return Err("row product claim");
    }
    let l = Evaluation {
        point: end.claim.point.clone(),
        value: end.left,
    };
    let r = Evaluation {
        point: end.claim.point,
        value: end.right,
    };
    Ok((
        Proof {
            reduction,
            left_value: end.left,
            right_value: end.right,
        },
        l,
        r,
    ))
}

/// Both returned claims must still be authenticated by the enclosing proof.
pub fn verify(
    b: &Backend,
    feature_bits: usize,
    claim: &Evaluation,
    binding: &[u8],
    proof: &Proof,
) -> Result<(Evaluation, Evaluation), &'static str> {
    let (mut ctx, point, value) = setup(b, feature_bits, claim, binding)?;
    let end = mul_reduction::verify::<F, Context>(&point, &value, &proof.reduction, &mut ctx)
        .map_err(|_| "row product verify")?;
    if end.claim != end.weight * proof.left_value * proof.right_value {
        return Err("row product terminal");
    }
    Ok((
        Evaluation {
            point: end.point.clone(),
            value: proof.left_value,
        },
        Evaluation {
            point: end.point,
            value: proof.right_value,
        },
    ))
}

//! Boolean vector relation using the PCS-configured table shape.
//! The caller must domain-separate and bind its statement and commitment before deriving challenges,
//! and must route/authenticate all resulting openings via the supplied boundary.
use crate::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use crate::protocols::{
    opening::{OpeningBoundary, OpeningRole},
    shape::Shape,
};
use crate::{protocols::sumcheck::mul_reduction, Transcript};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct BooleanProof {
    reduction: mul_reduction::Proof<Scalar>,
    pub(crate) bit_value: Scalar,
    bit_opening: Opening,
}
fn point(ctx: &mut Context, variables: usize) -> Vec<Scalar> {
    (0..variables)
        .map(|_| ctx.challenge(b"boolean-point"))
        .collect()
}

/// Prove the Boolean relation after the caller binds the commitment and shape.
pub fn prove(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    ctx: &mut Context,
    plane: &[Scalar],
    data: &ProverData,
    root: &Commitment,
) -> Result<BooleanProof, &'static str> {
    let shape = Shape::new(backend.num_variables())?;
    let n = shape.variables();
    if plane.len() != shape.lanes() {
        return Err("shape");
    }
    let r = point(ctx, n);
    let minus: Vec<_> = plane.iter().map(|x| *x - Scalar::new(1)).collect();
    let (sum, reduction, end) = mul_reduction::prove::<F, Context>(plane, &minus, &r, ctx)
        .map_err(|_| "boolean reduction")?;
    if sum != Scalar::new(0) {
        return Err("not boolean");
    }
    let (bit_opening, bit_value) = boundary
        .open(
            backend,
            OpeningRole::Dynamic,
            root,
            data.clone(),
            &end.claim.point,
            ctx,
        )
        .map_err(|_| "open boolean")?;
    if end.left != bit_value || end.right != bit_value - Scalar::new(1) {
        return Err("boolean binding");
    }
    Ok(BooleanProof {
        reduction,
        bit_value,
        bit_opening,
    })
}

/// Verify the Boolean relation and its caller-owned committed opening.
pub fn verify(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    ctx: &mut Context,
    root: &Commitment,
    proof: &BooleanProof,
) -> Result<(), &'static str> {
    let n = Shape::new(backend.num_variables())?.variables();
    let r = point(ctx, n);
    let end = mul_reduction::verify::<F, Context>(&r, &Scalar::new(0), &proof.reduction, ctx)
        .map_err(|_| "boolean reduction")?;
    boundary
        .verify(
            backend,
            OpeningRole::Dynamic,
            root,
            &end.point,
            &proof.bit_value,
            &proof.bit_opening,
            ctx,
        )
        .map_err(|_| "boolean opening")?;
    if end.claim != end.weight * proof.bit_value * (proof.bit_value - Scalar::new(1)) {
        return Err("boolean terminal");
    }
    Ok(())
}

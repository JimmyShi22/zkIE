//! Fixed 256-element field dot product. Integer bounds must be established separately.
use crate::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::{
    protocols::sumcheck::product_sumcheck, protocols::sumcheck::sumcheck::Field, Transcript,
};
pub struct Statement {
    pub left: Commitment,
    pub right: Commitment,
    pub total: Scalar,
}
pub struct Data {
    pub left: ProverData,
    pub right: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    reduction: product_sumcheck::Proof<Scalar>,
    left_value: Scalar,
    left_open: Opening,
    right_value: Scalar,
    right_open: Opening,
}
fn start(b: &Backend, s: &Statement) -> Result<Context, &'static str> {
    let mut c = b.context();
    c.append(b"zkie-dot-256-research-v1", b"");
    c.append(b"total", &F::encode(&s.total));
    b.bind_commitment(&s.left, &mut c)
        .map_err(|_| "left root")?;
    b.bind_commitment(&s.right, &mut c)
        .map_err(|_| "right root")?;
    Ok(c)
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement,
    d: &Data,
    left: &[Scalar],
    right: &[Scalar],
) -> Result<Proof, &'static str> {
    if left.len() != 256 || right.len() != 256 {
        return Err("shape");
    }
    let mut c = start(b, s)?;
    let (sum, reduction, end) =
        product_sumcheck::prove::<F, Context>(left, right, &mut c).map_err(|_| "reduction")?;
    if sum != s.total {
        return Err("sum");
    }
    let (left_open, left_value) = boundary
        .open(
            b,
            OpeningRole::Dynamic,
            &s.left,
            d.left.clone(),
            &end.claim.point,
            &mut c,
        )
        .map_err(|_| "left")?;
    let (right_open, right_value) = boundary
        .open(
            b,
            OpeningRole::Static,
            &s.right,
            d.right.clone(),
            &end.claim.point,
            &mut c,
        )
        .map_err(|_| "right")?;
    if left_value != end.left || right_value != end.right {
        return Err("opening");
    }
    Ok(Proof {
        reduction,
        left_value,
        left_open,
        right_value,
        right_open,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement,
    p: &Proof,
) -> Result<(), &'static str> {
    let mut c = start(b, s)?;
    let end = product_sumcheck::verify::<F, Context>(8, &s.total, &p.reduction, &mut c)
        .map_err(|_| "reduction")?;
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            &s.left,
            &end.point,
            &p.left_value,
            &p.left_open,
            &mut c,
        )
        .map_err(|_| "left")?;
    boundary
        .verify(
            b,
            OpeningRole::Static,
            &s.right,
            &end.point,
            &p.right_value,
            &p.right_open,
            &mut c,
        )
        .map_err(|_| "right")?;
    if end.product != p.left_value * p.right_value {
        return Err("terminal");
    }
    Ok(())
}

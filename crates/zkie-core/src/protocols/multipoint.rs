//! Merge several evaluations of one multilinear table into one
//! routed claim using a transcript-bound linear combination and sumcheck.
//! The returned claim remains pending and must be reduced or authenticated.
use super::shape::Shape;
use crate::pcs::whir::{Context, GoldilocksSumcheckField as F, Scalar};
use crate::{
    protocols::sumcheck::product_sumcheck, protocols::sumcheck::sumcheck::Field, Transcript,
};
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evaluation {
    pub point: Vec<Scalar>,
    pub value: Scalar,
}
type C = Evaluation;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    sumcheck: product_sumcheck::Proof<Scalar>,
    value: Scalar,
}
fn bind(ctx: &mut Context, slot: u64, claims: &[C]) -> Result<Vec<Scalar>, &'static str> {
    if claims.len() < 2 {
        return Err("merge shape");
    }
    let variables = claims[0].point.len();
    if Shape::new(variables).is_err() || claims.iter().any(|c| c.point.len() != variables) {
        return Err("merge shape");
    }
    // Preserve the legacy 256-lane transcript; other dimensions use a distinct,
    // length-bound domain so identities cannot be confused across versions.
    if variables == 8 {
        ctx.append(b"claim-merge-v1", b"256");
    } else {
        ctx.append(b"claim-merge-v2", &(variables as u64).to_le_bytes());
    }
    ctx.append(b"claim-merge-slot", &slot.to_le_bytes());
    ctx.append(b"claim-merge-count", &(claims.len() as u64).to_le_bytes());
    for claim in claims {
        for x in &claim.point {
            ctx.append(b"claim-point", &F::encode(x));
        }
        ctx.append(b"claim-value", &F::encode(&claim.value));
    }
    Ok(claims
        .iter()
        .map(|_| ctx.challenge(b"claim-merge-coefficient"))
        .collect())
}
fn weight_at(claims: &[C], coefficients: &[Scalar], p: &[Scalar]) -> Scalar {
    claims
        .iter()
        .zip(coefficients)
        .fold(Scalar::new(0), |sum, (c, a)| {
            let equality = c.point.iter().zip(p).fold(Scalar::new(1), |v, (x, y)| {
                v * (*x * *y + (Scalar::new(1) - *x) * (Scalar::new(1) - *y))
            });
            sum + *a * equality
        })
}
fn expected(claims: &[C], coefficients: &[Scalar]) -> Scalar {
    claims
        .iter()
        .zip(coefficients)
        .fold(Scalar::new(0), |sum, (c, a)| sum + *a * c.value)
}
fn basis(point: &[Scalar]) -> Vec<Scalar> {
    let mut out = vec![Scalar::new(1)];
    for &r in point {
        let n = out.len();
        out.resize(n * 2, Scalar::new(0));
        for i in 0..n {
            let x = out[i];
            out[i] = x * (Scalar::new(1) - r);
            out[i + n] = x * r;
        }
    }
    out
}
/// The caller must route the returned claim through its producer, not accept it.
pub fn prove(
    ctx: &mut Context,
    slot: u64,
    claims: &[C],
    table: &[Scalar],
) -> Result<(C, Proof), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::MergeProve);
    let variables = claims.first().ok_or("merge shape")?.point.len();
    if Shape::new(variables).map_err(|_| "merge table")?.lanes() != table.len() {
        return Err("merge table");
    }
    let coefficients = bind(ctx, slot, claims)?;
    let mut weights = vec![Scalar::new(0); table.len()];
    for (claim, coefficient) in claims.iter().zip(&coefficients) {
        for (w, b) in weights.iter_mut().zip(basis(&claim.point)) {
            *w += *coefficient * b;
        }
    }
    let (sum, sumcheck, end) =
        product_sumcheck::prove::<F, Context>(table, &weights, ctx).map_err(|_| "merge prove")?;
    if sum != expected(claims, &coefficients)
        || end.right != weight_at(claims, &coefficients, &end.claim.point)
    {
        return Err("merge relation");
    }
    ctx.append(b"claim-merge-result", &F::encode(&end.left));
    Ok((
        C {
            point: end.claim.point,
            value: end.left,
        },
        Proof {
            sumcheck,
            value: end.left,
        },
    ))
}
/// The caller must route the returned claim through its producer, not accept it.
pub fn verify(
    ctx: &mut Context,
    slot: u64,
    claims: &[C],
    proof: &Proof,
) -> Result<C, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::MergeVerify);
    let coefficients = bind(ctx, slot, claims)?;
    let end = product_sumcheck::verify::<F, Context>(
        claims[0].point.len(),
        &expected(claims, &coefficients),
        &proof.sumcheck,
        ctx,
    )
    .map_err(|_| "merge verify")?;
    if end.product != proof.value * weight_at(claims, &coefficients, &end.point) {
        return Err("merge terminal");
    }
    ctx.append(b"claim-merge-result", &F::encode(&proof.value));
    Ok(C {
        point: end.point,
        value: proof.value,
    })
}

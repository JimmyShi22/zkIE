//! Bind a public causal mask to a score tensor without a maximum reduction.
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{
    arithmetic::{affine, pointwise_product as product},
    range,
};
const B: i64 = super::SCORE_BOUND;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    shifted: Commitment,
    product: Commitment,
    masked: Commitment,
    shift: affine::Proof,
    mul: product::Proof,
    unshift: affine::Proof,
}
impl Proof {
    pub fn masked_root(&self) -> &Commitment {
        &self.masked
    }
}
pub struct Witness {
    pub masked: ProverData,
}
fn signed(v: i64) -> Scalar {
    range::signed(v)
}
fn shift_statement(score: &Commitment, shifted: &Commitment) -> affine::Statement {
    affine::Statement {
        roots: vec![shifted.clone(), score.clone()],
        coefficients: vec![signed(1), signed(-1)],
        constant: signed(-B),
    }
}
fn unshift_statement(masked: &Commitment, product: &Commitment) -> affine::Statement {
    affine::Statement {
        roots: vec![masked.clone(), product.clone()],
        coefficients: vec![signed(1), signed(-1)],
        constant: signed(B),
    }
}
pub fn prove(
    tensor: &Backend,
    scores: &[i64],
    score_root: &Commitment,
    score_data: &ProverData,
    mask: &[i64],
) -> Result<(Commitment, Proof, Witness), &'static str> {
    prove_bounded(tensor, scores, score_root, score_data, mask, B)
}
/// The caller must separately prove this bound for C before composing claims.
pub(crate) fn prove_bounded(
    tensor: &Backend,
    scores: &[i64],
    score_root: &Commitment,
    score_data: &ProverData,
    mask: &[i64],
    upper: i64,
) -> Result<(Commitment, Proof, Witness), &'static str> {
    let n = 1usize
        .checked_shl(tensor.num_variables() as u32)
        .ok_or("mask shape")?;
    if scores.len() != n
        || mask.len() != n
        || scores.iter().any(|&x| !(-B..=upper).contains(&x))
        || mask.iter().any(|&x| x != 0 && x != 1)
    {
        return Err("mask input");
    }
    let shifted: Vec<_> = scores.iter().map(|&x| x + B).collect();
    let prod: Vec<_> = shifted.iter().zip(mask).map(|(&x, &m)| x * m).collect();
    let masked: Vec<_> = prod.iter().map(|&x| x - B).collect();
    let vs: Vec<_> = shifted.iter().copied().map(signed).collect();
    let ms: Vec<_> = mask.iter().copied().map(signed).collect();
    let ps: Vec<_> = prod.iter().copied().map(signed).collect();
    let ss: Vec<_> = masked.iter().copied().map(signed).collect();
    let (sr, sd) = tensor
        .commit(&vs, &mut tensor.context())
        .map_err(|_| "mask shifted")?;
    let (mr, md) = tensor
        .commit(&ms, &mut tensor.context())
        .map_err(|_| "mask commit")?;
    let (pr, pd) = tensor
        .commit(&ps, &mut tensor.context())
        .map_err(|_| "mask product")?;
    let (out, od) = tensor
        .commit(&ss, &mut tensor.context())
        .map_err(|_| "mask output")?;
    let shift = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &shift_statement(score_root, &sr),
        &[sd.clone(), score_data.clone()],
    )?;
    let roots = product::Roots {
        left: sr.clone(),
        right: mr.clone(),
        output: pr.clone(),
    };
    let data = product::Data {
        left: sd,
        right: md,
        output: pd.clone(),
    };
    let mul = product::prove(
        &GraphBoundary,
        product::Version::Variables(tensor.num_variables()),
        tensor,
        &roots,
        &data,
        &vs,
        &ms,
    )?;
    let unshift = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &unshift_statement(&out, &pr),
        &[od.clone(), pd],
    )?;
    Ok((
        mr,
        Proof {
            shifted: sr,
            product: pr,
            masked: out,
            shift,
            mul,
            unshift,
        },
        Witness { masked: od },
    ))
}
pub fn verify(
    tensor: &Backend,
    score: &Commitment,
    mask: &Commitment,
    p: &Proof,
) -> Result<(), &'static str> {
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &shift_statement(score, &p.shifted),
        &p.shift,
    )?;
    product::verify(
        &GraphBoundary,
        product::Version::Variables(tensor.num_variables()),
        tensor,
        &product::Roots {
            left: p.shifted.clone(),
            right: mask.clone(),
            output: p.product.clone(),
        },
        &p.mul,
    )?;
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &unshift_statement(&p.masked, &p.product),
        &p.unshift,
    )
}

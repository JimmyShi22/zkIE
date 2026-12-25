//! Experimental committed pointwise field product, not a bounded integer proof.
use crate::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::{protocols::sumcheck::mul_reduction, Transcript};
pub struct Roots {
    pub left: Commitment,
    pub right: Commitment,
    pub output: Commitment,
}
pub struct Data {
    pub left: ProverData,
    pub right: ProverData,
    pub output: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    output_value: Scalar,
    output_open: Opening,
    reduction: mul_reduction::Proof<Scalar>,
    left_value: Scalar,
    left_open: Opening,
    right_value: Scalar,
    right_open: Opening,
}
impl Proof {
    #[doc(hidden)]
    pub fn research_shift_left_value(&mut self, delta: Scalar) {
        self.left_value += delta;
    }
}
fn start(version: Version, b: &Backend, r: &Roots) -> Result<(Context, Vec<Scalar>), &'static str> {
    if version.variables() != b.num_variables()
        || !(1..=crate::protocols::shape::MAX_VARIABLES).contains(&version.variables())
    {
        return Err("shape");
    }
    let mut ctx = b.context();
    ctx.append(version.domain(), version.message());
    if let Version::Variables(n) = version {
        ctx.append(b"variables", &(n as u64).to_le_bytes());
    }
    for root in [&r.left, &r.right, &r.output] {
        b.bind_commitment(root, &mut ctx).map_err(|_| "root")?;
    }
    let point = (0..version.variables())
        .map(|_| ctx.challenge(b"product-output-point"))
        .collect();
    Ok((ctx, point))
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    version: Version,
    b: &Backend,
    r: &Roots,
    d: &Data,
    left: &[Scalar],
    right: &[Scalar],
) -> Result<Proof, &'static str> {
    prove_with_right_kind(
        boundary,
        version,
        b,
        r,
        d,
        left,
        right,
        OpeningRole::Dynamic,
    )
}
pub fn prove_static_right(
    boundary: &impl OpeningBoundary,
    version: Version,
    b: &Backend,
    r: &Roots,
    d: &Data,
    left: &[Scalar],
    right: &[Scalar],
) -> Result<Proof, &'static str> {
    prove_with_right_kind(boundary, version, b, r, d, left, right, OpeningRole::Static)
}
fn prove_with_right_kind(
    boundary: &impl OpeningBoundary,
    version: Version,
    b: &Backend,
    r: &Roots,
    d: &Data,
    left: &[Scalar],
    right: &[Scalar],
    right_kind: OpeningRole,
) -> Result<Proof, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::ProductProve);
    if !(1..=crate::protocols::shape::MAX_VARIABLES).contains(&version.variables())
        || version.variables() != b.num_variables()
        || left.len() != version.rows()
        || right.len() != version.rows()
    {
        return Err("shape");
    }
    let (mut ctx, point) = start(version, b, r)?;
    let (output_open, output_value) = boundary
        .open(
            b,
            OpeningRole::Dynamic,
            &r.output,
            d.output.clone(),
            &point,
            &mut ctx,
        )
        .map_err(|_| "output")?;
    let (v, reduction, end) = mul_reduction::prove::<F, Context>(left, right, &point, &mut ctx)
        .map_err(|_| "reduction")?;
    if v != output_value {
        return Err("product");
    }
    let (left_open, left_value) = boundary
        .open(
            b,
            OpeningRole::Dynamic,
            &r.left,
            d.left.clone(),
            &end.claim.point,
            &mut ctx,
        )
        .map_err(|_| "left")?;
    let (right_open, right_value) = boundary
        .open(
            b,
            right_kind,
            &r.right,
            d.right.clone(),
            &end.claim.point,
            &mut ctx,
        )
        .map_err(|_| "right")?;
    if end.left != left_value || end.right != right_value {
        return Err("input");
    }
    Ok(Proof {
        output_value,
        output_open,
        reduction,
        left_value,
        left_open,
        right_value,
        right_open,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    version: Version,
    b: &Backend,
    r: &Roots,
    p: &Proof,
) -> Result<(), &'static str> {
    verify_with_right_kind(boundary, version, b, r, p, OpeningRole::Dynamic)
}
pub fn verify_static_right(
    boundary: &impl OpeningBoundary,
    version: Version,
    b: &Backend,
    r: &Roots,
    p: &Proof,
) -> Result<(), &'static str> {
    verify_with_right_kind(boundary, version, b, r, p, OpeningRole::Static)
}
fn verify_with_right_kind(
    boundary: &impl OpeningBoundary,
    version: Version,
    b: &Backend,
    r: &Roots,
    p: &Proof,
    right_kind: OpeningRole,
) -> Result<(), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::ProductVerify);
    let (mut ctx, point) = start(version, b, r)?;
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            &r.output,
            &point,
            &p.output_value,
            &p.output_open,
            &mut ctx,
        )
        .map_err(|_| "output")?;
    let end = mul_reduction::verify::<F, Context>(&point, &p.output_value, &p.reduction, &mut ctx)
        .map_err(|_| "reduction")?;
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            &r.left,
            &end.point,
            &p.left_value,
            &p.left_open,
            &mut ctx,
        )
        .map_err(|_| "left")?;
    boundary
        .verify(
            b,
            right_kind,
            &r.right,
            &end.point,
            &p.right_value,
            &p.right_open,
            &mut ctx,
        )
        .map_err(|_| "right")?;
    if end.claim != end.weight * p.left_value * p.right_value {
        return Err("product");
    }
    Ok(())
}

/// Legacy variants retain their exact transcript domains and dimensions.
#[derive(Clone, Copy)]
pub enum Version {
    Rows256,
    Rows512,
    Variables(usize),
}
impl Version {
    fn domain(self) -> &'static [u8] {
        match self {
            Self::Rows256 => b"zkie-pointwise-product-research-v1",
            Self::Rows512 => b"zkie-pointwise-product-batch2-v1",
            Self::Variables(_) => b"zkie-pointwise-product-variable-v2",
        }
    }
    fn message(self) -> &'static [u8] {
        match self {
            Self::Rows256 => b"256",
            Self::Rows512 => b"512",
            Self::Variables(_) => b"variable",
        }
    }
    fn variables(self) -> usize {
        match self {
            Self::Rows256 => 8,
            Self::Rows512 => 9,
            Self::Variables(n) => n,
        }
    }
    fn rows(self) -> usize {
        1 << self.variables()
    }
}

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
    right_open: Option<Opening>,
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
    if matches!(version, Version::SquareVariables(_)) && r.left != r.right {
        return Err("square source binding");
    }
    let mut ctx = b.context();
    ctx.append(version.domain(), version.message());
    if let Version::Variables(n) | Version::SquareVariables(n) = version {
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
    let (right_open, right_value) = if matches!(version, Version::SquareVariables(_)) {
        if left != right {
            return Err("square input");
        }
        (None, left_value)
    } else {
        let (opening, value) = boundary
            .open(
                b,
                right_kind,
                &r.right,
                d.right.clone(),
                &end.claim.point,
                &mut ctx,
            )
            .map_err(|_| "right")?;
        (Some(opening), value)
    };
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
    if matches!(version, Version::SquareVariables(_)) {
        if p.right_open.is_some() || p.right_value != p.left_value {
            return Err("square opening");
        }
    } else {
        boundary
            .verify(
                b,
                right_kind,
                &r.right,
                &end.point,
                &p.right_value,
                p.right_open.as_ref().ok_or("right opening")?,
                &mut ctx,
            )
            .map_err(|_| "right")?;
    }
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
    /// Same source and reduction point; one dynamic opening in this context.
    SquareVariables(usize),
}
impl Version {
    fn domain(self) -> &'static [u8] {
        match self {
            Self::Rows256 => b"zkie-pointwise-product-research-v1",
            Self::Rows512 => b"zkie-pointwise-product-batch2-v1",
            Self::Variables(_) => b"zkie-pointwise-product-variable-v2",
            Self::SquareVariables(_) => b"zkie-pointwise-square-variable-v3",
        }
    }
    fn message(self) -> &'static [u8] {
        match self {
            Self::Rows256 => b"256",
            Self::Rows512 => b"512",
            Self::Variables(_) | Self::SquareVariables(_) => b"variable",
        }
    }
    fn variables(self) -> usize {
        match self {
            Self::Rows256 => 8,
            Self::Rows512 => 9,
            Self::Variables(n) | Self::SquareVariables(n) => n,
        }
    }
    fn rows(self) -> usize {
        1 << self.variables()
    }
}

/// Product relation that reduces a caller-supplied output claim to its inputs.
/// The caller must ensure the output claim is bound to its consumers.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualProof {
    reduction: mul_reduction::Proof<Scalar>,
    left_value: Scalar,
    left_open: Opening,
    right_value: Scalar,
    right_open: Opening,
}
fn virtual_context(
    b: &Backend,
    left_root: &Commitment,
    right_root: &Commitment,
    binding: &[u8],
    claim: &crate::protocols::multipoint::Evaluation,
) -> Result<Context, &'static str> {
    if binding.is_empty()
        || claim.point.len() != b.num_variables()
        || !(1..=crate::protocols::shape::MAX_VARIABLES).contains(&b.num_variables())
    {
        return Err("virtual product shape");
    }
    let mut c = b.context();
    c.append(b"zkie-pointwise-product-virtual-v1", binding);
    c.append(b"variables", &(b.num_variables() as u64).to_le_bytes());
    b.bind_commitment(left_root, &mut c)
        .map_err(|_| "left root")?;
    b.bind_commitment(right_root, &mut c)
        .map_err(|_| "right root")?;
    Ok(c)
}
#[allow(clippy::too_many_arguments)]
pub fn prove_virtual(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    left_root: &Commitment,
    right_root: &Commitment,
    left_data: &ProverData,
    right_data: &ProverData,
    left: &[Scalar],
    right: &[Scalar],
    claim: &crate::protocols::multipoint::Evaluation,
    binding: &[u8],
) -> Result<VirtualProof, &'static str> {
    prove_virtual_right_offset(
        boundary,
        b,
        left_root,
        right_root,
        left_data,
        right_data,
        left,
        right,
        Scalar::new(0),
        claim,
        binding,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn verify_virtual(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    left_root: &Commitment,
    right_root: &Commitment,
    claim: &crate::protocols::multipoint::Evaluation,
    binding: &[u8],
    proof: &VirtualProof,
) -> Result<(), &'static str> {
    verify_virtual_right_offset(
        boundary,
        b,
        left_root,
        right_root,
        Scalar::new(0),
        claim,
        binding,
        proof,
    )
}
/// Product of a committed left column and a committed right column plus a public
/// constant on the full Boolean domain. No commitment to the shifted copy.
#[allow(clippy::too_many_arguments)]
pub fn prove_virtual_right_offset(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    left_root: &Commitment,
    right_root: &Commitment,
    left_data: &ProverData,
    right_data: &ProverData,
    left: &[Scalar],
    right: &[Scalar],
    right_offset: Scalar,
    claim: &crate::protocols::multipoint::Evaluation,
    binding: &[u8],
) -> Result<VirtualProof, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::ProductProve);
    if left.len() != (1usize << b.num_variables()) || right.len() != left.len() {
        return Err("virtual product shape");
    }
    let mut ctx = virtual_context(b, left_root, right_root, binding, claim)?;
    if right_offset != Scalar::new(0) {
        use p3_field::PrimeField64;
        ctx.append(
            b"right-affine-offset-v1",
            &right_offset.as_canonical_u64().to_le_bytes(),
        );
    }
    let shifted;
    let factor = if right_offset == Scalar::new(0) {
        right
    } else {
        shifted = right.iter().map(|x| *x + right_offset).collect::<Vec<_>>();
        &shifted
    };
    let (value, reduction, end) =
        mul_reduction::prove::<F, Context>(left, factor, &claim.point, &mut ctx)
            .map_err(|_| "product reduction")?;
    if value != claim.value {
        return Err("product claim");
    }
    let (left_open, left_value) = boundary
        .open(
            b,
            OpeningRole::Dynamic,
            left_root,
            left_data.clone(),
            &end.claim.point,
            &mut ctx,
        )
        .map_err(|_| "left")?;
    let (right_open, right_value) = boundary
        .open(
            b,
            OpeningRole::Dynamic,
            right_root,
            right_data.clone(),
            &end.claim.point,
            &mut ctx,
        )
        .map_err(|_| "right")?;
    if end.left != left_value || end.right != right_value + right_offset {
        return Err("product input");
    }
    Ok(VirtualProof {
        reduction,
        left_value,
        left_open,
        right_value,
        right_open,
    })
}
#[allow(clippy::too_many_arguments)]
pub fn verify_virtual_right_offset(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    left_root: &Commitment,
    right_root: &Commitment,
    right_offset: Scalar,
    claim: &crate::protocols::multipoint::Evaluation,
    binding: &[u8],
    proof: &VirtualProof,
) -> Result<(), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::ProductVerify);
    let mut ctx = virtual_context(b, left_root, right_root, binding, claim)?;
    if right_offset != Scalar::new(0) {
        use p3_field::PrimeField64;
        ctx.append(
            b"right-affine-offset-v1",
            &right_offset.as_canonical_u64().to_le_bytes(),
        );
    }
    let end =
        mul_reduction::verify::<F, Context>(&claim.point, &claim.value, &proof.reduction, &mut ctx)
            .map_err(|_| "product reduction")?;
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            left_root,
            &end.point,
            &proof.left_value,
            &proof.left_open,
            &mut ctx,
        )
        .map_err(|_| "left")?;
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            right_root,
            &end.point,
            &proof.right_value,
            &proof.right_open,
            &mut ctx,
        )
        .map_err(|_| "right")?;
    if end.claim != end.weight * proof.left_value * (proof.right_value + right_offset) {
        return Err("product");
    }
    Ok(())
}

/// Reduction of an output product claim when the right tensor is public.
/// The returned left claim is pending and must be routed or authenticated.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct PublicRightProof {
    reduction: mul_reduction::Proof<Scalar>,
    left: Scalar,
}
fn public_right_context(
    b: &Backend,
    claim: &crate::protocols::multipoint::Evaluation,
    binding: &[u8],
) -> Result<Context, &'static str> {
    if binding.is_empty()
        || claim.point.len() != b.num_variables()
        || crate::protocols::shape::Shape::new(b.num_variables()).is_err()
    {
        return Err("public product shape");
    }
    let mut ctx = b.context();
    ctx.append(b"zkie-public-right-virtual-product-v1", binding);
    ctx.append(b"variables", &(b.num_variables() as u64).to_le_bytes());
    Ok(ctx)
}
/// `public_at` must be the same verifier-owned, statement-bound tensor on both sides.
pub fn prove_public_right(
    b: &Backend,
    left: &[Scalar],
    public_at: impl Fn(usize) -> Scalar + Copy,
    claim: &crate::protocols::multipoint::Evaluation,
    binding: &[u8],
) -> Result<(PublicRightProof, crate::protocols::multipoint::Evaluation), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::ProductProve);
    let shape = crate::protocols::shape::Shape::new(b.num_variables())?;
    if left.len() != shape.lanes() {
        return Err("public product shape");
    }
    let mut ctx = public_right_context(b, claim, binding)?;
    let right: Vec<_> = (0..shape.lanes()).map(public_at).collect();
    let (sum, reduction, end) =
        mul_reduction::prove::<F, Context>(left, &right, &claim.point, &mut ctx)
            .map_err(|_| "public product reduction")?;
    if sum != claim.value
        || end.right != crate::protocols::tensor::public::evaluate(&end.claim.point, public_at)?
    {
        return Err("public product claim");
    }
    Ok((
        PublicRightProof {
            reduction,
            left: end.left,
        },
        crate::protocols::multipoint::Evaluation {
            point: end.claim.point,
            value: end.left,
        },
    ))
}
pub fn verify_public_right(
    b: &Backend,
    public_at: impl Fn(usize) -> Scalar,
    claim: &crate::protocols::multipoint::Evaluation,
    binding: &[u8],
    proof: &PublicRightProof,
) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::ProductVerify);
    let mut ctx = public_right_context(b, claim, binding)?;
    let end =
        mul_reduction::verify::<F, Context>(&claim.point, &claim.value, &proof.reduction, &mut ctx)
            .map_err(|_| "public product reduction")?;
    let right = crate::protocols::tensor::public::evaluate(&end.point, public_at)?;
    if end.claim != end.weight * proof.left * right {
        return Err("public product claim");
    }
    Ok(crate::protocols::multipoint::Evaluation {
        point: end.point,
        value: proof.left,
    })
}

#[cfg(feature = "research-test-hooks")]
impl PublicRightProof {
    pub fn research_wrong_left(&mut self) {
        self.left += Scalar::new(1);
    }
}

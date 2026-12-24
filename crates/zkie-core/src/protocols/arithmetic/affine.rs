//! Experimental affine constraint over committed fixed-size field vectors.
//! Not by itself a bounded integer, rounding, or no-wrap proof.
use crate::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::{protocols::sumcheck::sumcheck::Field, Transcript};
pub struct Statement {
    pub roots: Vec<Commitment>,
    pub coefficients: Vec<Scalar>,
    pub constant: Scalar,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    values: Vec<Scalar>,
    openings: Vec<Opening>,
}
impl Proof {
    #[doc(hidden)]
    pub fn research_shift_value(&mut self, index: usize, delta: Scalar) {
        self.values[index] += delta;
    }
}
fn start(
    version: Version,
    b: &Backend,
    s: &Statement,
) -> Result<(Context, Vec<Scalar>), &'static str> {
    if s.roots.is_empty()
        || s.roots.len() != s.coefficients.len()
        || version.variables() != b.num_variables()
    {
        return Err("shape");
    }
    let mut ctx = b.context();
    ctx.append(version.domain(), b"");
    if let Version::Variables(n) = version {
        ctx.append(b"variables", &(n as u64).to_le_bytes());
    }
    ctx.append(b"columns", &(s.roots.len() as u64).to_le_bytes());
    ctx.append(b"constant", &F::encode(&s.constant));
    for (root, c) in s.roots.iter().zip(&s.coefficients) {
        ctx.append(b"coefficient", &F::encode(c));
        b.bind_commitment(root, &mut ctx).map_err(|_| "root")?;
    }
    let point = (0..version.variables())
        .map(|_| ctx.challenge(b"affine-point"))
        .collect();
    Ok((ctx, point))
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    version: Version,
    b: &Backend,
    s: &Statement,
    data: &[ProverData],
) -> Result<Proof, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::AffineProve);
    if data.len() != s.roots.len() {
        return Err("shape");
    }
    let (mut ctx, point) = start(version, b, s)?;
    let mut openings = Vec::new();
    let mut values = Vec::new();
    for (root, d) in s.roots.iter().zip(data) {
        let (opening, value) = boundary
            .open(b, OpeningRole::Dynamic, root, d.clone(), &point, &mut ctx)
            .map_err(|_| "open")?;
        openings.push(opening);
        values.push(value);
    }
    let total = values
        .iter()
        .zip(&s.coefficients)
        .fold(s.constant, |x, (v, c)| x + *v * *c);
    if total != Scalar::new(0) {
        return Err("affine relation");
    }
    Ok(Proof { values, openings })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    version: Version,
    b: &Backend,
    s: &Statement,
    p: &Proof,
) -> Result<(), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::AffineVerify);
    if p.values.len() != s.roots.len() || p.openings.len() != s.roots.len() {
        return Err("shape");
    }
    let (mut ctx, point) = start(version, b, s)?;
    for ((root, value), opening) in s.roots.iter().zip(&p.values).zip(&p.openings) {
        boundary
            .verify(
                b,
                OpeningRole::Dynamic,
                root,
                &point,
                value,
                opening,
                &mut ctx,
            )
            .map_err(|_| "opening")?;
    }
    let total = p
        .values
        .iter()
        .zip(&s.coefficients)
        .fold(s.constant, |x, (v, c)| x + *v * *c);
    if total != Scalar::new(0) {
        return Err("affine relation");
    }
    Ok(())
}

/// Existing encodings use distinct, fixed transcript domains and dimensions.
#[derive(Clone, Copy)]
pub enum Version {
    Rows256,
    Rows512,
    Variables(usize),
}
impl Version {
    fn domain(self) -> &'static [u8] {
        match self {
            Self::Rows256 => b"zkie-affine-256-research-v1",
            Self::Rows512 => b"zkie-affine-512-research-v1",
            Self::Variables(_) => b"zkie-affine-variable-research-v2",
        }
    }
    fn variables(self) -> usize {
        match self {
            Self::Rows256 => 8,
            Self::Rows512 => 9,
            Self::Variables(n) => n,
        }
    }
}

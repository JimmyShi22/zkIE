//! Reduce a weighted bit-slice evaluation to a pending claim on the original
//! bit tensor. The caller must merge and authenticate the returned claim.
use crate::{
    pcs::whir::{Backend, Commitment, Context, GoldilocksSumcheckField as F, Scalar},
    protocols::{
        multipoint::Evaluation,
        sumcheck::{equality, product_sumcheck, sumcheck::Field},
    },
    Transcript,
};
#[derive(Clone, Copy, Debug)]
pub struct Slice {
    pub row_variables: usize,
    pub chunk_start: usize,
    pub chunk_width: usize,
    pub limb_start: usize,
    pub limb_width: usize,
}
impl Slice {
    fn validate(self, b: &Backend, claim: &Evaluation) -> Result<(), &'static str> {
        if self.chunk_width == 0
            || !self.chunk_width.is_power_of_two()
            || self.limb_width == 0
            || self.limb_width > 62
            || claim.point.len() != self.row_variables
            || self
                .row_variables
                .checked_add(self.chunk_width.trailing_zeros() as usize)
                != Some(b.num_variables())
            || self.chunk_start.checked_add(self.chunk_width).is_none()
            || self.limb_start.checked_add(self.limb_width).is_none()
            || self.chunk_start.saturating_add(self.chunk_width) > 62
            || self.limb_start.saturating_add(self.limb_width) > 62
            || self.chunk_start >= self.limb_start.saturating_add(self.limb_width)
            || self.limb_start >= self.chunk_start.saturating_add(self.chunk_width)
        {
            return Err("weighted bit shape");
        }
        Ok(())
    }
    fn coefficient(self, plane: usize) -> Scalar {
        let bit = self.chunk_start + plane;
        if bit >= self.limb_start && bit - self.limb_start < self.limb_width {
            Scalar::new(1u64 << (bit - self.limb_start))
        } else {
            Scalar::new(0)
        }
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    sumcheck: product_sumcheck::Proof<Scalar>,
    bit_value: Scalar,
}
fn context(
    b: &Backend,
    root: &Commitment,
    s: Slice,
    claim: &Evaluation,
    binding: &[u8],
) -> Result<Context, &'static str> {
    s.validate(b, claim)?;
    if binding.is_empty() {
        return Err("weighted bit binding");
    }
    let mut c = b.context();
    c.append(b"zkie-weighted-bit-slice-v1", binding);
    for v in [
        s.row_variables,
        s.chunk_start,
        s.chunk_width,
        s.limb_start,
        s.limb_width,
    ] {
        c.append(b"slice-parameter", &(v as u64).to_le_bytes());
    }
    for r in &claim.point {
        c.append(b"row-coordinate", &F::encode(r));
    }
    c.append(b"limb-value", &F::encode(&claim.value));
    b.bind_commitment(root, &mut c)
        .map_err(|_| "weighted bit root")?;
    Ok(c)
}
fn public_weight(s: Slice, row: &[Scalar], point: &[Scalar]) -> Result<Scalar, &'static str> {
    if point.len() != s.row_variables + s.chunk_width.trailing_zeros() as usize {
        return Err("weighted bit point");
    }
    let one = Scalar::new(1);
    let row_factor = row
        .iter()
        .zip(&point[..s.row_variables])
        .fold(one, |acc, (&r, &x)| acc * (r * x + (one - r) * (one - x)));
    let bit_basis = equality::basis::<F>(&point[s.row_variables..], one);
    let bit_factor = bit_basis
        .iter()
        .enumerate()
        .fold(Scalar::new(0), |sum, (j, &v)| sum + v * s.coefficient(j));
    Ok(row_factor * bit_factor)
}
/// Claim is this chunk's contribution to a weighted limb evaluation.
/// The caller must bind any cross-chunk sum to the downstream limb claim.
pub fn prove(
    b: &Backend,
    root: &Commitment,
    s: Slice,
    claim: &Evaluation,
    binding: &[u8],
    table: &[Scalar],
) -> Result<(Proof, Evaluation), &'static str> {
    let mut c = context(b, root, s, claim, binding)?;
    let base = equality::basis::<F>(&claim.point, Scalar::new(1));
    let length = base
        .len()
        .checked_mul(s.chunk_width)
        .ok_or("weighted bit shape")?;
    if table.len() != length {
        return Err("weighted bit table");
    }
    let weights: Vec<_> = (0..s.chunk_width)
        .flat_map(|j| base.iter().map(move |&v| v * s.coefficient(j)))
        .collect();
    let (sum, sumcheck, end) = product_sumcheck::prove::<F, _>(table, &weights, &mut c)
        .map_err(|_| "weighted bit prove")?;
    if sum != claim.value || end.right != public_weight(s, &claim.point, &end.claim.point)? {
        return Err("weighted bit relation");
    }
    Ok((
        Proof {
            sumcheck,
            bit_value: end.left,
        },
        Evaluation {
            point: end.claim.point,
            value: end.left,
        },
    ))
}
/// Returns a bit-tensor claim that must still be authenticated.
pub fn verify(
    b: &Backend,
    root: &Commitment,
    s: Slice,
    claim: &Evaluation,
    binding: &[u8],
    proof: &Proof,
) -> Result<Evaluation, &'static str> {
    let mut c = context(b, root, s, claim, binding)?;
    let end =
        product_sumcheck::verify::<F, _>(b.num_variables(), &claim.value, &proof.sumcheck, &mut c)
            .map_err(|_| "weighted bit verify")?;
    if end.product != proof.bit_value * public_weight(s, &claim.point, &end.point)? {
        return Err("weighted bit terminal");
    }
    Ok(Evaluation {
        point: end.point,
        value: proof.bit_value,
    })
}

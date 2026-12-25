//! Bind a compact vector to a repeated, zero-padded tensor encoding.
//! The first `active_repeat_bits` high axes repeat the source. All remaining
//! high-axis positions are zero. The caller binds these roots to its graph.
use crate::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::Transcript;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    source_value: Scalar,
    source_open: Opening,
    tensor_open: Opening,
}
impl Proof {
    #[doc(hidden)]
    pub fn research_wrong_source_value(&mut self) {
        self.source_value += Scalar::new(1);
    }
}
fn context(
    b: &Backend,
    compact: &Backend,
    tensor: &Backend,
    sr: &Commitment,
    tr: &Commitment,
    repeat_bits: usize,
    binding: &[u8],
) -> Result<Context, &'static str> {
    let extra = tensor
        .num_variables()
        .checked_sub(compact.num_variables())
        .ok_or("repeat shape")?;
    if repeat_bits > extra || extra > crate::protocols::shape::MAX_VARIABLES || binding.is_empty() {
        return Err("repeat statement");
    }
    let mut c = b.context();
    c.append(b"zkie-repeated-prefix-v1", binding);
    for v in [compact.num_variables(), tensor.num_variables(), repeat_bits] {
        c.append(b"dimension", &(v as u64).to_le_bytes());
    }
    b.bind_commitment(sr, &mut c).map_err(|_| "source root")?;
    b.bind_commitment(tr, &mut c).map_err(|_| "tensor root")?;
    Ok(c)
}
fn points(
    c: &mut Context,
    compact: &Backend,
    tensor: &Backend,
    repeat_bits: usize,
) -> (Vec<Scalar>, Vec<Scalar>, Scalar) {
    let source: Vec<_> = (0..compact.num_variables())
        .map(|_| c.challenge(b"source-coordinate"))
        .collect();
    let mut wide = source.clone();
    let mut mask = Scalar::new(1);
    for i in 0..(tensor.num_variables() - compact.num_variables()) {
        let x = c.challenge(b"repeat-coordinate");
        if i >= repeat_bits {
            mask *= Scalar::new(1) - x;
        }
        wide.push(x);
    }
    (source, wide, mask)
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    boundary: &impl OpeningBoundary,
    compact: &Backend,
    tensor: &Backend,
    sr: &Commitment,
    tr: &Commitment,
    sd: &ProverData,
    td: &ProverData,
    repeat_bits: usize,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    let mut cs = context(compact, compact, tensor, sr, tr, repeat_bits, binding)?;
    let (sp, tp, mask) = points(&mut cs, compact, tensor, repeat_bits);
    let (source_open, source_value) = boundary
        .open(compact, OpeningRole::Static, sr, sd.clone(), &sp, &mut cs)
        .map_err(|_| "source opening")?;
    let mut ct = context(tensor, compact, tensor, sr, tr, repeat_bits, binding)?;
    let (tensor_open, value) = boundary
        .open(tensor, OpeningRole::Static, tr, td.clone(), &tp, &mut ct)
        .map_err(|_| "tensor opening")?;
    if value != source_value * mask {
        return Err("repeat mismatch");
    }
    Ok(Proof {
        source_value,
        source_open,
        tensor_open,
    })
}
#[allow(clippy::too_many_arguments)]
pub fn verify(
    boundary: &impl OpeningBoundary,
    compact: &Backend,
    tensor: &Backend,
    sr: &Commitment,
    tr: &Commitment,
    repeat_bits: usize,
    binding: &[u8],
    p: &Proof,
) -> Result<(), &'static str> {
    let mut cs = context(compact, compact, tensor, sr, tr, repeat_bits, binding)?;
    let (sp, tp, mask) = points(&mut cs, compact, tensor, repeat_bits);
    boundary
        .verify(
            compact,
            OpeningRole::Static,
            sr,
            &sp,
            &p.source_value,
            &p.source_open,
            &mut cs,
        )
        .map_err(|_| "source opening")?;
    let mut ct = context(tensor, compact, tensor, sr, tr, repeat_bits, binding)?;
    boundary
        .verify(
            tensor,
            OpeningRole::Static,
            tr,
            &tp,
            &(p.source_value * mask),
            &p.tensor_open,
            &mut ct,
        )
        .map_err(|_| "tensor opening")
}

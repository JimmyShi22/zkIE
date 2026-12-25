//! Bind a committed tensor to a contiguous power-of-two slice of a larger one.
//! The surrounding graph must bind both commitments and the statement.
use crate::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::Transcript;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    value: Scalar,
    wide_open: Opening,
    slice_open: Opening,
}
fn context(
    b: &Backend,
    small: &Backend,
    wide: &Backend,
    wr: &Commitment,
    sr: &Commitment,
    index: usize,
    binding: &[u8],
) -> Result<Context, &'static str> {
    let n = small.num_variables();
    let w = wide.num_variables();
    let extra = w.checked_sub(n).ok_or("projection dimensions")?;
    let count = 1usize
        .checked_shl(extra as u32)
        .ok_or("projection dimensions")?;
    if index >= count || binding.is_empty() {
        return Err("projection statement");
    }
    let mut c = b.context();
    c.append(b"zkie-tensor-projection-v1", binding);
    c.append(b"slice-variables", &(n as u64).to_le_bytes());
    c.append(b"wide-variables", &(w as u64).to_le_bytes());
    c.append(b"slice-index", &(index as u64).to_le_bytes());
    b.bind_commitment(wr, &mut c).map_err(|_| "wide root")?;
    b.bind_commitment(sr, &mut c).map_err(|_| "slice root")?;
    Ok(c)
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    boundary: &impl OpeningBoundary,
    small: &Backend,
    wide: &Backend,
    wr: &Commitment,
    sr: &Commitment,
    wd: &ProverData,
    sd: &ProverData,
    index: usize,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    let mut cs = context(small, small, wide, wr, sr, index, binding)?;
    let point: Vec<_> = (0..small.num_variables())
        .map(|_| cs.challenge(b"slice-coordinate"))
        .collect();
    let (slice_open, value) = boundary
        .open(small, OpeningRole::Dynamic, sr, sd.clone(), &point, &mut cs)
        .map_err(|_| "slice opening")?;
    let mut cw = context(wide, small, wide, wr, sr, index, binding)?;
    let mut wp = point;
    for bit in 0..(wide.num_variables() - small.num_variables()) {
        wp.push(Scalar::new(((index >> bit) & 1) as u64));
    }
    let (wide_open, actual) = boundary
        .open(wide, OpeningRole::Dynamic, wr, wd.clone(), &wp, &mut cw)
        .map_err(|_| "wide opening")?;
    if value != actual {
        return Err("projection value");
    }
    Ok(Proof {
        value,
        wide_open,
        slice_open,
    })
}
#[allow(clippy::too_many_arguments)]
pub fn verify(
    boundary: &impl OpeningBoundary,
    small: &Backend,
    wide: &Backend,
    wr: &Commitment,
    sr: &Commitment,
    index: usize,
    binding: &[u8],
    proof: &Proof,
) -> Result<(), &'static str> {
    let mut cs = context(small, small, wide, wr, sr, index, binding)?;
    let point: Vec<_> = (0..small.num_variables())
        .map(|_| cs.challenge(b"slice-coordinate"))
        .collect();
    boundary
        .verify(
            small,
            OpeningRole::Dynamic,
            sr,
            &point,
            &proof.value,
            &proof.slice_open,
            &mut cs,
        )
        .map_err(|_| "slice opening")?;
    let mut cw = context(wide, small, wide, wr, sr, index, binding)?;
    let mut wp = point;
    for bit in 0..(wide.num_variables() - small.num_variables()) {
        wp.push(Scalar::new(((index >> bit) & 1) as u64));
    }
    boundary
        .verify(
            wide,
            OpeningRole::Dynamic,
            wr,
            &wp,
            &proof.value,
            &proof.wide_open,
            &mut cw,
        )
        .map_err(|_| "wide opening")
}

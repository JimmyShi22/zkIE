//! Bind a row vector to its repetition across low tensor dimensions. The
//! caller must bind both roots to its model and enforce integer bounds.
use crate::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::Transcript;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    value: Scalar,
    row_open: Opening,
    tensor_open: Opening,
}
fn ctx(
    b: &Backend,
    rows: &Backend,
    tensor: &Backend,
    rr: &Commitment,
    tr: &Commitment,
    binding: &[u8],
) -> Result<Context, &'static str> {
    let r = rows.num_variables();
    let t = tensor.num_variables();
    let k = t.checked_sub(r).ok_or("broadcast shape")?;
    if k > crate::protocols::shape::MAX_VARIABLES || binding.is_empty() {
        return Err("broadcast statement");
    }
    let mut c = b.context();
    c.append(b"zkie-tensor-broadcast-v1", binding);
    c.append(b"rows", &(r as u64).to_le_bytes());
    c.append(b"tensor", &(t as u64).to_le_bytes());
    b.bind_commitment(rr, &mut c).map_err(|_| "row root")?;
    b.bind_commitment(tr, &mut c).map_err(|_| "tensor root")?;
    Ok(c)
}
fn points(c: &mut Context, rows: &Backend, tensor: &Backend) -> (Vec<Scalar>, Vec<Scalar>) {
    let k = tensor.num_variables() - rows.num_variables();
    let mut tp: Vec<_> = (0..k).map(|_| c.challenge(b"broadcast-key")).collect();
    let rp: Vec<_> = (0..rows.num_variables())
        .map(|_| c.challenge(b"broadcast-row"))
        .collect();
    tp.extend_from_slice(&rp);
    (rp, tp)
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    rr: &Commitment,
    tr: &Commitment,
    rd: &ProverData,
    td: &ProverData,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    let mut cr = ctx(rows, rows, tensor, rr, tr, binding)?;
    let (rp, tp) = points(&mut cr, rows, tensor);
    let (row_open, value) = boundary
        .open(rows, OpeningRole::Dynamic, rr, rd.clone(), &rp, &mut cr)
        .map_err(|_| "row opening")?;
    let mut ct = ctx(tensor, rows, tensor, rr, tr, binding)?;
    let (tensor_open, other) = boundary
        .open(tensor, OpeningRole::Dynamic, tr, td.clone(), &tp, &mut ct)
        .map_err(|_| "tensor opening")?;
    if value != other {
        return Err("broadcast mismatch");
    }
    Ok(Proof {
        value,
        row_open,
        tensor_open,
    })
}
#[allow(clippy::too_many_arguments)]
pub fn verify(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    rr: &Commitment,
    tr: &Commitment,
    binding: &[u8],
    p: &Proof,
) -> Result<(), &'static str> {
    let mut cr = ctx(rows, rows, tensor, rr, tr, binding)?;
    let (rp, tp) = points(&mut cr, rows, tensor);
    boundary
        .verify(
            rows,
            OpeningRole::Dynamic,
            rr,
            &rp,
            &p.value,
            &p.row_open,
            &mut cr,
        )
        .map_err(|_| "row opening")?;
    let mut ct = ctx(tensor, rows, tensor, rr, tr, binding)?;
    boundary
        .verify(
            tensor,
            OpeningRole::Dynamic,
            tr,
            &tp,
            &p.value,
            &p.tensor_open,
            &mut ct,
        )
        .map_err(|_| "tensor opening")
}

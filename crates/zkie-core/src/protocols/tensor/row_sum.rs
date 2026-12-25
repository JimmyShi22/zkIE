//! Multilinear row-sum relation with keys in the low-order tensor dimensions.
//! This proves a field equality. Bounds, padding, masking and graph routing are
//! independent caller obligations.
use crate::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::Transcript;
use p3_field::Field;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    row_value: Scalar,
    tensor_value: Scalar,
    row_open: Opening,
    tensor_open: Opening,
}
fn context(
    b: &Backend,
    rows: &Backend,
    tensor: &Backend,
    rr: &Commitment,
    tr: &Commitment,
    binding: &[u8],
) -> Result<Context, &'static str> {
    let rb = rows.num_variables();
    let tb = tensor.num_variables();
    let key_bits = tb.checked_sub(rb).ok_or("row sum dimensions")?;
    if key_bits > crate::protocols::shape::MAX_VARIABLES || binding.is_empty() {
        return Err("row sum statement");
    }
    let mut c = b.context();
    c.append(b"zkie-tensor-row-sum-v1", binding);
    c.append(b"row-variables", &(rb as u64).to_le_bytes());
    c.append(b"tensor-variables", &(tb as u64).to_le_bytes());
    b.bind_commitment(rr, &mut c).map_err(|_| "row root")?;
    b.bind_commitment(tr, &mut c).map_err(|_| "tensor root")?;
    Ok(c)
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
    let mut cr = context(rows, rows, tensor, rr, tr, binding)?;
    let rp: Vec<_> = (0..rows.num_variables())
        .map(|_| cr.challenge(b"row-coordinate"))
        .collect();
    let (row_open, row_value) = boundary
        .open(rows, OpeningRole::Dynamic, rr, rd.clone(), &rp, &mut cr)
        .map_err(|_| "row opening")?;
    let mut ct = context(tensor, rows, tensor, rr, tr, binding)?;
    let bits = tensor.num_variables() - rows.num_variables();
    let mut tp = vec![Scalar::new(2).inverse(); bits];
    tp.extend_from_slice(&rp);
    let (tensor_open, tensor_value) = boundary
        .open(tensor, OpeningRole::Dynamic, tr, td.clone(), &tp, &mut ct)
        .map_err(|_| "tensor opening")?;
    if row_value != Scalar::new(1u64 << bits) * tensor_value {
        return Err("row sum mismatch");
    }
    Ok(Proof {
        row_value,
        tensor_value,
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
    proof: &Proof,
) -> Result<(), &'static str> {
    let mut cr = context(rows, rows, tensor, rr, tr, binding)?;
    let rp: Vec<_> = (0..rows.num_variables())
        .map(|_| cr.challenge(b"row-coordinate"))
        .collect();
    boundary
        .verify(
            rows,
            OpeningRole::Dynamic,
            rr,
            &rp,
            &proof.row_value,
            &proof.row_open,
            &mut cr,
        )
        .map_err(|_| "row opening")?;
    let mut ct = context(tensor, rows, tensor, rr, tr, binding)?;
    let bits = tensor.num_variables() - rows.num_variables();
    let mut tp = vec![Scalar::new(2).inverse(); bits];
    tp.extend_from_slice(&rp);
    boundary
        .verify(
            tensor,
            OpeningRole::Dynamic,
            tr,
            &tp,
            &proof.tensor_value,
            &proof.tensor_open,
            &mut ct,
        )
        .map_err(|_| "tensor opening")?;
    if proof.row_value != Scalar::new(1u64 << bits) * proof.tensor_value {
        return Err("row sum mismatch");
    }
    Ok(())
}

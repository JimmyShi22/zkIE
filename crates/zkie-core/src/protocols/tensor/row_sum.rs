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

/// A row-sum proof whose tensor claim must be routed to its producer.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualProof {
    row_value: Scalar,
    row_open: Opening,
}
fn virtual_context(
    rows: &Backend,
    tensor: &Backend,
    rr: &Commitment,
    binding: &[u8],
) -> Result<Context, &'static str> {
    let bits = tensor
        .num_variables()
        .checked_sub(rows.num_variables())
        .ok_or("row sum dimensions")?;
    if bits > crate::protocols::shape::MAX_VARIABLES || binding.is_empty() {
        return Err("row sum statement");
    }
    let mut c = rows.context();
    c.append(b"zkie-tensor-row-sum-virtual-v1", binding);
    c.append(
        b"row-variables",
        &(rows.num_variables() as u64).to_le_bytes(),
    );
    c.append(
        b"tensor-variables",
        &(tensor.num_variables() as u64).to_le_bytes(),
    );
    rows.bind_commitment(rr, &mut c).map_err(|_| "row root")?;
    Ok(c)
}
fn virtual_claim(
    rows: &Backend,
    tensor: &Backend,
    rp: &[Scalar],
    row_value: Scalar,
) -> crate::protocols::multipoint::Evaluation {
    let bits = tensor.num_variables() - rows.num_variables();
    let mut point = vec![Scalar::new(2).inverse(); bits];
    point.extend_from_slice(rp);
    crate::protocols::multipoint::Evaluation {
        point,
        value: row_value * Scalar::new(1u64 << bits).inverse(),
    }
}
pub fn prove_virtual(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    rr: &Commitment,
    rd: &ProverData,
    binding: &[u8],
) -> Result<(VirtualProof, crate::protocols::multipoint::Evaluation), &'static str> {
    let mut c = virtual_context(rows, tensor, rr, binding)?;
    let rp: Vec<_> = (0..rows.num_variables())
        .map(|_| c.challenge(b"row-coordinate"))
        .collect();
    let (row_open, row_value) = boundary
        .open(rows, OpeningRole::Dynamic, rr, rd.clone(), &rp, &mut c)
        .map_err(|_| "row opening")?;
    Ok((
        VirtualProof {
            row_value,
            row_open,
        },
        virtual_claim(rows, tensor, &rp, row_value),
    ))
}
pub fn verify_virtual(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    rr: &Commitment,
    binding: &[u8],
    proof: &VirtualProof,
) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
    let mut c = virtual_context(rows, tensor, rr, binding)?;
    let rp: Vec<_> = (0..rows.num_variables())
        .map(|_| c.challenge(b"row-coordinate"))
        .collect();
    boundary
        .verify(
            rows,
            OpeningRole::Dynamic,
            rr,
            &rp,
            &proof.row_value,
            &proof.row_open,
            &mut c,
        )
        .map_err(|_| "row opening")?;
    Ok(virtual_claim(rows, tensor, &rp, proof.row_value))
}

/// A row-sum evaluation becomes a pending tensor evaluation at half along
/// each reduced axis. The caller must route the returned tensor claim.
pub fn route_virtual_row_claim(
    rows: &Backend,
    tensor: &Backend,
    claim: &crate::protocols::multipoint::Evaluation,
) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
    let bits = tensor
        .num_variables()
        .checked_sub(rows.num_variables())
        .ok_or("row sum dimensions")?;
    if bits > crate::protocols::shape::MAX_VARIABLES || claim.point.len() != rows.num_variables() {
        return Err("row sum shape");
    }
    Ok(virtual_claim(rows, tensor, &claim.point, claim.value))
}

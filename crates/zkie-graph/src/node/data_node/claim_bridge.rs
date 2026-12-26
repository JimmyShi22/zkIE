//! Request-bound opening whose evaluation must be routed to its producer.
use super::{whir_open, whir_verify};
use crate::DataKind;
use zkie_core::{
    pcs::whir::{Backend, Commitment, Opening, ProverData, Scalar},
    protocols::multipoint::Evaluation,
    Transcript,
};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    value: Scalar,
    opening: Opening,
}

fn context(
    backend: &Backend,
    root: &Commitment,
    binding: &[u8],
    slot: u64,
) -> Result<(zkie_core::pcs::whir::Context, Vec<Scalar>), &'static str> {
    if binding.is_empty() {
        return Err("empty claim bridge binding");
    }
    let mut context = backend.context();
    context.append(b"zkie-claim-bridge-v1", binding);
    context.append(b"slot", &slot.to_le_bytes());
    context.append(
        b"variables",
        &(backend.num_variables() as u64).to_le_bytes(),
    );
    backend
        .bind_commitment(root, &mut context)
        .map_err(|_| "bridge commitment")?;
    let point = (0..backend.num_variables())
        .map(|_| context.challenge(b"bridge-point"))
        .collect();
    Ok((context, point))
}

/// The returned claim remains pending: the caller must route it to its producer.
pub fn prove(
    backend: &Backend,
    root: &Commitment,
    data: ProverData,
    binding: &[u8],
    slot: u64,
) -> Result<(Evaluation, Proof), &'static str> {
    let (mut ctx, point) = context(backend, root, binding, slot)?;
    let (opening, value) = whir_open(backend, DataKind::Dynamic, root, data, &point, &mut ctx)?;
    Ok((Evaluation { point, value }, Proof { value, opening }))
}

/// Verifies the opening only. The caller must close the returned claim.
pub fn verify(
    backend: &Backend,
    root: &Commitment,
    binding: &[u8],
    slot: u64,
    proof: &Proof,
) -> Result<Evaluation, &'static str> {
    let (mut ctx, point) = context(backend, root, binding, slot)?;
    whir_verify(
        backend,
        DataKind::Dynamic,
        root,
        &point,
        &proof.value,
        &proof.opening,
        &mut ctx,
    )?;
    Ok(Evaluation {
        point,
        value: proof.value,
    })
}

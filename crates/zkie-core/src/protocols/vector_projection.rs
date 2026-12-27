//! Bind two committed 256-entry rows to one committed 512-entry vector.
//! The callers must bind the full multi-row Model statement to both backends.
use super::opening::{OpeningBoundary, OpeningRole};
use crate::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
use crate::Transcript;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    value: Scalar,
    wide_open: Opening,
    row_open: Opening,
}
fn context(
    b: &Backend,
    wide: &Commitment,
    row: &Commitment,
    index: u8,
) -> Result<Context, &'static str> {
    if index > 1 {
        return Err("row index");
    }
    let mut c = b.context();
    c.append(b"zkie-link512-row-v1", &[index]);
    b.bind_commitment(wide, &mut c).map_err(|_| "wide root")?;
    b.bind_commitment(row, &mut c).map_err(|_| "row root")?;
    Ok(c)
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b8: &Backend,
    b9: &Backend,
    wide: &Commitment,
    row: &Commitment,
    wide_data: &ProverData,
    row_data: &ProverData,
    index: u8,
) -> Result<Proof, &'static str> {
    let mut c8 = context(b8, wide, row, index)?;
    let point: Vec<_> = (0..8).map(|_| c8.challenge(b"row-coordinate")).collect();
    let (row_open, row_value) = boundary
        .open(
            b8,
            OpeningRole::Dynamic,
            row,
            row_data.clone(),
            &point,
            &mut c8,
        )
        .map_err(|_| "row opening")?;
    let mut c9 = context(b9, wide, row, index)?;
    // The same chosen coordinates are used in both independent PCS contexts.
    let mut wide_point = point.clone();
    wide_point.push(Scalar::new(index as u64));
    let (wide_open, value) = boundary
        .open(
            b9,
            OpeningRole::Dynamic,
            wide,
            wide_data.clone(),
            &wide_point,
            &mut c9,
        )
        .map_err(|_| "wide opening")?;
    if value != row_value {
        return Err("projection");
    }
    Ok(Proof {
        value,
        wide_open,
        row_open,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b8: &Backend,
    b9: &Backend,
    wide: &Commitment,
    row: &Commitment,
    index: u8,
    p: &Proof,
) -> Result<(), &'static str> {
    let mut c8 = context(b8, wide, row, index)?;
    let point: Vec<_> = (0..8).map(|_| c8.challenge(b"row-coordinate")).collect();
    boundary
        .verify(
            b8,
            OpeningRole::Dynamic,
            row,
            &point,
            &p.value,
            &p.row_open,
            &mut c8,
        )
        .map_err(|_| "row opening")?;
    let mut c9 = context(b9, wide, row, index)?;
    let mut wide_point = point;
    wide_point.push(Scalar::new(index as u64));
    boundary
        .verify(
            b9,
            OpeningRole::Dynamic,
            wide,
            &wide_point,
            &p.value,
            &p.wide_open,
            &mut c9,
        )
        .map_err(|_| "wide opening")
}

//! Nonpositive Score contract around the common integer rescale relation.
pub use core::{Data, Roots, Witness};
use zkie_core::{
    pcs::whir::Backend,
    protocols::{division::constant_floor as core, opening::OpeningBoundary, range},
};
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    relation: core::Proof,
    nonpositive: range::Proof,
}
fn config(shift: u8, rounding: core::Rounding) -> Result<core::Config, &'static str> {
    if !(37..=41).contains(&shift) {
        return Err("score rescale shift");
    }
    let width = 62 - shift;
    let c = core::Config {
        shift,
        offset: rounding.offset(shift)?,
        numerator_min: -((1i64 << 61) + (1i64 << 55)),
        numerator_bits: 62,
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        quotient_min: -((1i64 << width) - 1),
        quotient_bits: width,
    };
    c.validate()?;
    Ok(c)
}
pub fn compute(v: &[i64], shift: u8, rounding: core::Rounding) -> Result<Witness, &'static str> {
    if v.iter().any(|&x| x > 0) {
        return Err("positive score delta");
    }
    core::compute(v, config(shift, rounding)?)
}
pub fn commit_witness(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    core::commit(b, w)
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    r: &Roots,
    d: &Data,
    w: &Witness,
    shift: u8,
    rounding: core::Rounding,
) -> Result<Proof, &'static str> {
    let relation = core::prove(boundary, b, config(shift, rounding)?, r, d, w)?;
    let nonpositive = range::prove(
        boundary,
        b,
        &r.numerator,
        d.numerator.clone(),
        &w.numerator,
        -((1i64 << 62) - 1),
        62,
    )?;
    Ok(Proof {
        relation,
        nonpositive,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    r: &Roots,
    shift: u8,
    rounding: core::Rounding,
    p: &Proof,
) -> Result<(), &'static str> {
    core::verify(boundary, b, config(shift, rounding)?, r, &p.relation)?;
    range::verify(
        boundary,
        b,
        &r.numerator,
        -((1i64 << 62) - 1),
        62,
        &p.nonpositive,
    )
}

/// The same quotient interval is authenticated by the Core relation on both sides.
pub fn quotient_bounds(shift: u8, rounding: core::Rounding) -> Result<(i64, i64), &'static str> {
    let c = config(shift, rounding)?;
    Ok((
        c.quotient_min,
        c.quotient_min + (1i64 << c.quotient_bits) - 1,
    ))
}

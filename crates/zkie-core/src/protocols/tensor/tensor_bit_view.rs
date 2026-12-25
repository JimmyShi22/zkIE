//! Bind a tensor to a copy of one Boolean slice repeated over one dimension.
//! Both commitments and the chosen bit/value must be bound by the caller.
use crate::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::Transcript;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    value: Scalar,
    source_open: Opening,
    view_open: Opening,
}
fn ctx(
    b: &Backend,
    source: &Commitment,
    view: &Commitment,
    bit: usize,
    value: bool,
    binding: &[u8],
) -> Result<Context, &'static str> {
    if bit >= b.num_variables() || binding.is_empty() {
        return Err("bit view statement");
    }
    let mut c = b.context();
    c.append(b"zkie-tensor-bit-view-v1", binding);
    c.append(b"variables", &(b.num_variables() as u64).to_le_bytes());
    c.append(b"bit", &(bit as u64).to_le_bytes());
    c.append(b"value", &[u8::from(value)]);
    b.bind_commitment(source, &mut c)
        .map_err(|_| "source root")?;
    b.bind_commitment(view, &mut c).map_err(|_| "view root")?;
    Ok(c)
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    source: &Commitment,
    view: &Commitment,
    sd: &ProverData,
    vd: &ProverData,
    bit: usize,
    value: bool,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    let mut c = ctx(b, source, view, bit, value, binding)?;
    let point: Vec<_> = (0..b.num_variables())
        .map(|_| c.challenge(b"view-coordinate"))
        .collect();
    let mut sp = point.clone();
    sp[bit] = Scalar::new(u64::from(value));
    let (source_open, a) = boundary
        .open(b, OpeningRole::Dynamic, source, sd.clone(), &sp, &mut c)
        .map_err(|_| "source opening")?;
    let (view_open, v) = boundary
        .open(b, OpeningRole::Dynamic, view, vd.clone(), &point, &mut c)
        .map_err(|_| "view opening")?;
    if a != v {
        return Err("bit view mismatch");
    }
    Ok(Proof {
        value: a,
        source_open,
        view_open,
    })
}
#[allow(clippy::too_many_arguments)]
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    source: &Commitment,
    view: &Commitment,
    bit: usize,
    value: bool,
    binding: &[u8],
    p: &Proof,
) -> Result<(), &'static str> {
    let mut c = ctx(b, source, view, bit, value, binding)?;
    let point: Vec<_> = (0..b.num_variables())
        .map(|_| c.challenge(b"view-coordinate"))
        .collect();
    let mut sp = point.clone();
    sp[bit] = Scalar::new(u64::from(value));
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            source,
            &sp,
            &p.value,
            &p.source_open,
            &mut c,
        )
        .map_err(|_| "source opening")?;
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            view,
            &point,
            &p.value,
            &p.view_open,
            &mut c,
        )
        .map_err(|_| "view opening")
}

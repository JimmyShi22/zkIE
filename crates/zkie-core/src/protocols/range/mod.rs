//! Experimental signed offset range argument for a committed vector.
//! This component alone does not establish a complete numeric Model and has not been audited.
use super::opening::{OpeningBoundary, OpeningRole};
use super::{
    arithmetic::boolean::{self, BooleanProof},
    shape::Shape,
};
use crate::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
use crate::Transcript;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    bit_roots: Vec<Commitment>,
    value: Scalar,
    value_opening: Opening,
    bit_values: Vec<Scalar>,
    bit_openings: Vec<Opening>,
    boolean: Vec<BooleanProof>,
}
impl Proof {
    #[doc(hidden)]
    pub fn research_shift_bit(&mut self, index: usize, delta: Scalar) {
        self.bit_values[index] += delta;
    }
    #[doc(hidden)]
    pub fn research_shift_boolean(&mut self, index: usize, delta: Scalar) {
        self.boolean[index].bit_value += delta;
    }
}
const CENTERED_MAX: i128 = ((1u128 << 64) - (1u128 << 32)) as i128 / 2;

pub fn checked_bounds(min: i64, width: u8) -> Result<(), &'static str> {
    if width == 0 || width > 62 {
        return Err("width");
    }
    let lo = i128::from(min);
    let hi = lo + ((1i128 << width) - 1);
    if lo < -CENTERED_MAX || hi > CENTERED_MAX {
        return Err("centered range");
    }
    Ok(())
}
pub fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
fn bind(
    backend: &Backend,
    root: &Commitment,
    bits: &[Commitment],
    min: i64,
    width: u8,
    external_binding: Option<&[u8]>,
) -> Result<Context, &'static str> {
    checked_bounds(min, width)?;
    if bits.len() != width as usize {
        return Err("bit count");
    }
    let variables = Shape::new(backend.num_variables())?.variables();
    let mut ctx = backend.context();
    if variables == 8 {
        ctx.append(b"range-offset-research-v1", b"256");
    } else {
        ctx.append(
            b"range-offset-research-v2",
            &(variables as u64).to_le_bytes(),
        );
    }
    if let Some(binding) = external_binding {
        if binding.is_empty() {
            return Err("empty range binding");
        }
        ctx.append(b"range-external-binding-v1", binding);
    }
    ctx.append(b"minimum", &min.to_le_bytes());
    ctx.append(b"width", &[width]);
    backend
        .bind_commitment(root, &mut ctx)
        .map_err(|_| "root")?;
    for b in bits {
        backend
            .bind_commitment(b, &mut ctx)
            .map_err(|_| "bit root")?;
    }
    Ok(ctx)
}
fn point(ctx: &mut Context, label: &'static [u8], variables: usize) -> Vec<Scalar> {
    (0..variables).map(|_| ctx.challenge(label)).collect()
}

/// Construct offset bit planes. This computation is not itself a proof;
/// callers must verify Booleanity and recomposition against the commitment.
pub fn decompose(values: &[i64], min: i64, width: u8) -> Result<Vec<Vec<Scalar>>, &'static str> {
    checked_bounds(min, width)?;
    let offsets: Vec<u64> = values
        .iter()
        .map(|&x| i128::from(x) - i128::from(min))
        .map(|x| {
            if x >= 0 && x < (1i128 << width) {
                Ok(x as u64)
            } else {
                Err("out of range")
            }
        })
        .collect::<Result<_, _>>()?;
    let planes: Vec<Vec<Scalar>> = (0..width)
        .map(|i| offsets.iter().map(|x| Scalar::new((x >> i) & 1)).collect())
        .collect();
    Ok(planes)
}

pub fn prove(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    expected: &Commitment,
    opening_data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
) -> Result<Proof, &'static str> {
    prove_impl(
        boundary,
        backend,
        expected,
        opening_data,
        values,
        min,
        width,
        None,
    )
}
pub fn prove_bound(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    expected: &Commitment,
    opening_data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    prove_impl(
        boundary,
        backend,
        expected,
        opening_data,
        values,
        min,
        width,
        Some(binding),
    )
}
fn prove_impl(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    expected: &Commitment,
    opening_data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
    external_binding: Option<&[u8]>,
) -> Result<Proof, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeProve);
    checked_bounds(min, width)?;
    let shape = Shape::new(backend.num_variables())?;
    if values.len() != shape.lanes() {
        return Err("shape");
    }
    let planes = decompose(values, min, width)?;
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for p in &planes {
        let (r, d) = backend
            .commit(p, &mut backend.context())
            .map_err(|_| "commit bit")?;
        roots.push(r);
        data.push(d);
    }
    let mut ctx = bind(backend, expected, &roots, min, width, external_binding)?;
    let r = point(&mut ctx, b"recomposition-point", backend.num_variables());
    let (value_opening, value) = boundary
        .open(
            backend,
            OpeningRole::Dynamic,
            expected,
            opening_data,
            &r,
            &mut ctx,
        )
        .map_err(|_| "open value")?;
    let mut bit_values = Vec::new();
    let mut bit_openings = Vec::new();
    for (root, d) in roots.iter().zip(&data) {
        let (opening, value) = boundary
            .open(backend, OpeningRole::Dynamic, root, d.clone(), &r, &mut ctx)
            .map_err(|_| "open bit")?;
        bit_values.push(value);
        bit_openings.push(opening);
    }
    let total = bit_values
        .iter()
        .enumerate()
        .fold(Scalar::new(0), |a, (i, v)| a + *v * Scalar::new(1u64 << i));
    if value != signed(min) + total {
        return Err("recomposition");
    }
    let mut boolean = Vec::new();
    for ((plane, d), root) in planes.iter().zip(&data).zip(&roots) {
        boolean.push(boolean::prove(boundary, backend, &mut ctx, plane, d, root)?);
    }
    Ok(Proof {
        bit_roots: roots,
        value,
        value_opening,
        bit_values,
        bit_openings,
        boolean,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    proof: &Proof,
) -> Result<(), &'static str> {
    verify_impl(boundary, backend, expected, min, width, proof, None)
}
pub fn verify_bound(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    proof: &Proof,
    binding: &[u8],
) -> Result<(), &'static str> {
    verify_impl(
        boundary,
        backend,
        expected,
        min,
        width,
        proof,
        Some(binding),
    )
}
/// Return the same evaluation checked by `verify_bound`. This is a claim;
/// callers must authenticate it against the source data before acceptance.
pub fn bound_claim(
    backend: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    proof: &Proof,
    binding: &[u8],
) -> Result<(Vec<Scalar>, Scalar), &'static str> {
    let mut ctx = bind(
        backend,
        expected,
        &proof.bit_roots,
        min,
        width,
        Some(binding),
    )?;
    Ok((
        point(&mut ctx, b"recomposition-point", backend.num_variables()),
        proof.value,
    ))
}
fn verify_impl(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    proof: &Proof,
    external_binding: Option<&[u8]>,
) -> Result<(), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeVerify);
    checked_bounds(min, width)?;
    let count = width as usize;
    if proof.bit_roots.len() != count
        || proof.bit_values.len() != count
        || proof.bit_openings.len() != count
        || proof.boolean.len() != count
    {
        return Err("shape");
    }
    let mut ctx = bind(
        backend,
        expected,
        &proof.bit_roots,
        min,
        width,
        external_binding,
    )?;
    let r = point(&mut ctx, b"recomposition-point", backend.num_variables());
    boundary
        .verify(
            backend,
            OpeningRole::Dynamic,
            expected,
            &r,
            &proof.value,
            &proof.value_opening,
            &mut ctx,
        )
        .map_err(|_| "value opening")?;
    for ((root, value), opening) in proof
        .bit_roots
        .iter()
        .zip(&proof.bit_values)
        .zip(&proof.bit_openings)
    {
        boundary
            .verify(
                backend,
                OpeningRole::Dynamic,
                root,
                &r,
                value,
                opening,
                &mut ctx,
            )
            .map_err(|_| "bit opening")?;
    }
    let total = proof
        .bit_values
        .iter()
        .enumerate()
        .fold(Scalar::new(0), |a, (i, v)| a + *v * Scalar::new(1u64 << i));
    if proof.value != signed(min) + total {
        return Err("recomposition");
    }
    for (root, b) in proof.bit_roots.iter().zip(&proof.boolean) {
        boolean::verify(boundary, backend, &mut ctx, root, b)?;
    }
    Ok(())
}

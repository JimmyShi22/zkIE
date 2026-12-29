//! Offset range argument using bit tensors and per-chunk claim aggregation.
//! Returned data claims must still be authenticated by the caller.
pub mod bit_slice;
pub mod chunked;
pub mod strategy;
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

/// Check an integer interval without allocating bit witnesses.
/// This is a Compute check, never a substitute for a Range Proof.
pub fn check_values(values: &[i64], min: i64, width: u8) -> Result<(), &'static str> {
    checked_bounds(min, width)?;
    let lo = i128::from(min);
    let hi = lo + (1i128 << width);
    if values
        .iter()
        .any(|&x| i128::from(x) < lo || i128::from(x) >= hi)
    {
        return Err("out of range");
    }
    Ok(())
}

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

use super::{
    multipoint,
    opening::{OpeningBoundary, OpeningRole},
    shape::Shape,
    sumcheck::{mul_reduction, product_sumcheck, sumcheck::Field},
};
use crate::{
    pcs::whir::{
        Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
    },
    Transcript,
};
#[derive(serde::Serialize, serde::Deserialize)]
struct Chunk {
    sum: Scalar,
    reconstruction: product_sumcheck::Proof<Scalar>,
    reconstruction_value: Scalar,
    boolean: mul_reduction::Proof<Scalar>,
    boolean_value: Scalar,
    merge: multipoint::Proof,
    opening: Opening,
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "zkie_range")]
pub struct Proof {
    roots: Vec<Commitment>,
    value: Scalar,
    value_opening: Opening,
    chunks: Vec<Chunk>,
}
impl Proof {
    #[doc(hidden)]
    pub fn research_shift_bit(&mut self, index: usize, delta: Scalar) {
        if let Some(c) = self.chunks.get_mut(index) {
            c.reconstruction_value += delta;
        }
    }
    #[doc(hidden)]
    pub fn research_shift_boolean(&mut self, index: usize, delta: Scalar) {
        if let Some(c) = self.chunks.get_mut(index) {
            c.boolean_value += delta;
        }
    }
}
fn chunks(width: u8, n: usize) -> Result<Vec<(usize, usize)>, &'static str> {
    checked_bounds(0, width)?;
    Shape::new(n)?;
    let max = 1usize
        .checked_shl(20usize.saturating_sub(n) as u32)
        .ok_or("chunk capacity")?;
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < width as usize {
        let rem = width as usize - start;
        let mut size = max;
        while size > rem {
            size /= 2;
        }
        if size == 0 {
            return Err("chunk shape");
        }
        out.push((start, size));
        start += size;
    }
    Ok(out)
}
fn bind(
    b: &Backend,
    root: Option<&Commitment>,
    bits: &[Commitment],
    min: i64,
    width: u8,
    external: Option<&[u8]>,
) -> Result<Context, &'static str> {
    checked_bounds(min, width)?;
    let n = b.num_variables();
    let layout = chunks(width, n)?;
    if bits.len() != layout.len() {
        return Err("chunk count");
    }
    b.validate_ready(
        bits,
        &layout
            .iter()
            .map(|(_, size)| n + size.trailing_zeros() as usize)
            .collect::<Vec<_>>(),
    )
    .map_err(|_| "bit ready layout")?;
    let mut c = b.context();
    match root {
        Some(_) => c.append(b"zkie-range-tensor-v1", &(n as u64).to_le_bytes()),
        None => {
            if external.is_none() {
                return Err("virtual range binding");
            }
            c.append(b"zkie-range-tensor-virtual-v1", &(n as u64).to_le_bytes());
        }
    }
    c.append(b"minimum", &min.to_le_bytes());
    c.append(b"width", &[width]);
    if let Some(x) = external {
        if x.is_empty() {
            return Err("empty range binding");
        }
        c.append(b"range-external-binding-v1", x);
    }
    if let Some(root) = root {
        b.bind_commitment(root, &mut c).map_err(|_| "range root")?;
    }
    for (root, (start, size)) in bits.iter().zip(layout) {
        c.append(b"chunk-start", &(start as u64).to_le_bytes());
        c.append(b"chunk-width", &(size as u64).to_le_bytes());
        b.bind_commitment(root, &mut c).map_err(|_| "bit root")?;
    }
    Ok(c)
}
fn point(c: &mut Context, label: &'static [u8], n: usize) -> Vec<Scalar> {
    (0..n).map(|_| c.challenge(label)).collect()
}
fn basis(point: &[Scalar]) -> Vec<Scalar> {
    crate::protocols::sumcheck::equality::basis::<F>(point, Scalar::new(1))
}
fn weight(
    point: &[Scalar],
    r: &[Scalar],
    start: usize,
    size: usize,
) -> Result<Scalar, &'static str> {
    if point.len() != r.len() + size.trailing_zeros() as usize {
        return Err("weight point");
    }
    let eq = mul_reduction::equality::<F>(&point[..r.len()], r).map_err(|_| "weight eq")?;
    let b = basis(&point[r.len()..]);
    let weights = b.iter().enumerate().fold(Scalar::new(0), |a, (j, x)| {
        a + *x * Scalar::new(1u64 << (start + j))
    });
    Ok(eq * weights)
}
fn child(
    b: &Backend,
    root: &Commitment,
    seed: Scalar,
    start: usize,
    size: usize,
) -> Result<Context, &'static str> {
    let mut c = b.context();
    c.append(b"zkie-range-tensor-chunk-v1", &F::encode(&seed));
    c.append(b"start", &(start as u64).to_le_bytes());
    c.append(b"width", &(size as u64).to_le_bytes());
    b.bind_commitment(root, &mut c).map_err(|_| "chunk root")?;
    Ok(c)
}
fn tensor(values: &[i64], min: i64, start: usize, size: usize) -> Vec<Scalar> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeTensor);
    let mut out = vec![Scalar::new(0); values.len() * size];
    let fill = |(j, row): (usize, &mut [Scalar])| {
        for (dst, &x) in row.iter_mut().zip(values) {
            *dst = Scalar::new((((i128::from(x) - i128::from(min)) as u64) >> (start + j)) & 1);
        }
    };
    out.chunks_mut(values.len()).enumerate().for_each(fill);
    out
}
fn weighted_table(base: &[Scalar], start: usize, size: usize) -> Vec<Scalar> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeWeights);
    let mut result = vec![Scalar::new(0); base.len() * size];
    let fill = |(j, row): (usize, &mut [Scalar])| {
        let p = Scalar::new(1u64 << (start + j));
        for (dst, x) in row.iter_mut().zip(base) {
            *dst = *x * p;
        }
    };
    result.chunks_mut(base.len()).enumerate().for_each(fill);
    result
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
) -> Result<Proof, &'static str> {
    prove_impl(boundary, b, expected, data, values, min, width, None)
}
pub fn prove_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    prove_impl(
        boundary,
        b,
        expected,
        data,
        values,
        min,
        width,
        Some(binding),
    )
}
fn prove_impl(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
    external: Option<&[u8]>,
) -> Result<Proof, &'static str> {
    prove_with_tensors(
        boundary, b, expected, data, values, min, width, external, None,
    )
}
struct RangeParts {
    roots: Vec<Commitment>,
    bit_tables: Vec<Vec<Scalar>>,
    bit_data: Vec<ProverData>,
    value: Scalar,
    value_opening: Option<Opening>,
    chunks: Vec<Chunk>,
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "zkie_range")]
pub struct VirtualProof {
    roots: Vec<Commitment>,
    value: Scalar,
    chunks: Vec<Chunk>,
}
#[cfg(feature = "research-test-hooks")]
impl VirtualProof {
    pub fn research_wrong_value(&mut self) {
        self.value += Scalar::new(1);
    }
}

fn prove_with_tensors(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
    external: Option<&[u8]>,
    override_bits: Option<Vec<Vec<Scalar>>>,
) -> Result<Proof, &'static str> {
    let p = prove_parts(
        boundary,
        b,
        Some(expected),
        Some(data),
        values,
        min,
        width,
        external,
        override_bits,
        None,
        None,
    )?;
    Ok(Proof {
        roots: p.roots,
        value: p.value,
        value_opening: p.value_opening.ok_or("range opening")?,
        chunks: p.chunks,
    })
}
/// Prover-only access to a previously committed bit tensor. Its root is
/// authenticated only after the corresponding range proof is verified.
pub struct SharedBitChunk {
    pub start: usize,
    pub width: usize,
    pub root: Commitment,
    pub table: Vec<Scalar>,
    pub data: ProverData,
}
pub struct SharedBitWitness {
    pub chunks: Vec<SharedBitChunk>,
}
fn shared_witness(
    p: &RangeParts,
    width: u8,
    variables: usize,
) -> Result<SharedBitWitness, &'static str> {
    let layout = chunks(width, variables)?;
    if layout.len() != p.roots.len()
        || layout.len() != p.bit_tables.len()
        || layout.len() != p.bit_data.len()
    {
        return Err("shared bit shape");
    }
    Ok(SharedBitWitness {
        chunks: layout
            .into_iter()
            .enumerate()
            .map(|(i, (start, width))| SharedBitChunk {
                start,
                width,
                root: p.roots[i].clone(),
                table: p.bit_tables[i].clone(),
                data: p.bit_data[i].clone(),
            })
            .collect(),
    })
}
impl Proof {
    /// These roots are trusted only after this proof has been verified.
    pub fn bit_roots(&self) -> &[Commitment] {
        &self.roots
    }
}
impl VirtualProof {
    /// These roots are trusted only after this proof has been verified and
    /// the returned virtual input claim is closed against its producer.
    pub fn bit_roots(&self) -> &[Commitment] {
        &self.roots
    }
}
pub fn bit_chunk_layout(width: u8, variables: usize) -> Result<Vec<(usize, usize)>, &'static str> {
    chunks(width, variables)
}
/// Commit a range's bit tensors once, before downstream claims are generated.
pub fn prepare_shared_bits(
    b: &Backend,
    values: &[i64],
    min: i64,
    width: u8,
) -> Result<SharedBitWitness, &'static str> {
    checked_bounds(min, width)?;
    let shape = Shape::new(b.num_variables())?;
    if values.len() != shape.lanes() {
        return Err("shape");
    }
    for &x in values {
        let d = i128::from(x) - i128::from(min);
        if d < 0 || d >= (1i128 << width) {
            return Err("out of range");
        }
    }
    let layout = chunks(width, b.num_variables())?;
    let tables: Vec<_> = layout
        .iter()
        .map(|&(start, size)| tensor(values, min, start, size))
        .collect();
    let committed = b.commit_ready(&tables).map_err(|_| "bit tensor commit")?;
    let out = layout
        .into_iter()
        .zip(tables)
        .zip(committed)
        .map(|(((start, size), table), (root, data))| SharedBitChunk {
            start,
            width: size,
            root,
            table,
            data,
        })
        .collect();
    Ok(SharedBitWitness { chunks: out })
}
/// Include caller-supplied pending bit claims in the same per-chunk merge and
/// opening as the Range relation. Every claim must refer to the prepared root.
pub fn prove_virtual_prepared_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    values: &[i64],
    min: i64,
    width: u8,
    binding: &[u8],
    prepared: SharedBitWitness,
    bit_claims: &[Vec<multipoint::Evaluation>],
) -> Result<(VirtualProof, multipoint::Evaluation), &'static str> {
    let p = prove_parts(
        boundary,
        b,
        None,
        None,
        values,
        min,
        width,
        Some(binding),
        None,
        Some(prepared),
        Some(bit_claims),
    )?;
    let proof = VirtualProof {
        roots: p.roots,
        value: p.value,
        chunks: p.chunks,
    };
    let claim = virtual_claim_with_extras(b, min, width, &proof, binding, Some(bit_claims))?;
    Ok((proof, claim))
}
/// The verifier must supply the exact claims reduced from downstream; the
/// returned input claim still needs closure at its producer.
pub fn verify_virtual_prepared_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    min: i64,
    width: u8,
    proof: &VirtualProof,
    binding: &[u8],
    bit_claims: &[Vec<multipoint::Evaluation>],
) -> Result<multipoint::Evaluation, &'static str> {
    verify_parts(
        boundary,
        b,
        None,
        min,
        width,
        &proof.roots,
        proof.value,
        None,
        &proof.chunks,
        Some(binding),
        Some(bit_claims),
    )?;
    virtual_claim_with_extras(b, min, width, proof, binding, Some(bit_claims))
}

/// Range proof and reusable handles to the exact same committed bit tensors.
/// External consumers must bind their claims to these roots; those claims
/// remain separate obligations and are not closed by this function.
pub fn prove_shared_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
    binding: &[u8],
) -> Result<(Proof, SharedBitWitness), &'static str> {
    let p = prove_parts(
        boundary,
        b,
        Some(expected),
        Some(data),
        values,
        min,
        width,
        Some(binding),
        None,
        None,
        None,
    )?;
    let shared = shared_witness(&p, width, b.num_variables())?;
    Ok((
        Proof {
            roots: p.roots,
            value: p.value,
            value_opening: p.value_opening.ok_or("range opening")?,
            chunks: p.chunks,
        },
        shared,
    ))
}
/// The input evaluation and every external bit-tensor claim remain pending.
pub fn prove_virtual_shared_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    values: &[i64],
    min: i64,
    width: u8,
    binding: &[u8],
) -> Result<(VirtualProof, multipoint::Evaluation, SharedBitWitness), &'static str> {
    let p = prove_parts(
        boundary,
        b,
        None,
        None,
        values,
        min,
        width,
        Some(binding),
        None,
        None,
        None,
    )?;
    let shared = shared_witness(&p, width, b.num_variables())?;
    let proof = VirtualProof {
        roots: p.roots,
        value: p.value,
        chunks: p.chunks,
    };
    let claim = virtual_claim(b, min, width, &proof, binding)?;
    Ok((proof, claim, shared))
}

/// Proves the range and returns a pending input claim. The caller must route it
/// through the input tensor producer or otherwise authenticate it.
pub fn prove_virtual_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    values: &[i64],
    min: i64,
    width: u8,
    binding: &[u8],
) -> Result<(VirtualProof, multipoint::Evaluation), &'static str> {
    let p = prove_parts(
        boundary,
        b,
        None,
        None,
        values,
        min,
        width,
        Some(binding),
        None,
        None,
        None,
    )?;
    let proof = VirtualProof {
        roots: p.roots,
        value: p.value,
        chunks: p.chunks,
    };
    let claim = virtual_claim(b, min, width, &proof, binding)?;
    Ok((proof, claim))
}
fn bind_extra_claims(
    ctx: &mut Context,
    claims: Option<&[Vec<multipoint::Evaluation>]>,
    layout: &[(usize, usize)],
    variables: usize,
) -> Result<(), &'static str> {
    let Some(claims) = claims else {
        return Ok(());
    };
    if claims.len() != layout.len() {
        return Err("external bit claim shape");
    }
    ctx.append(
        b"range-external-bit-claims-v1",
        &(claims.len() as u64).to_le_bytes(),
    );
    for (i, (entries, &(_, size))) in claims.iter().zip(layout).enumerate() {
        ctx.append(b"bit-chunk", &(i as u64).to_le_bytes());
        ctx.append(b"bit-claim-count", &(entries.len() as u64).to_le_bytes());
        for claim in entries {
            if claim.point.len() != variables + size.trailing_zeros() as usize {
                return Err("external bit claim dimension");
            }
            for r in &claim.point {
                ctx.append(b"bit-claim-point", &F::encode(r));
            }
            ctx.append(b"bit-claim-value", &F::encode(&claim.value));
        }
    }
    Ok(())
}
fn virtual_claim_with_extras(
    b: &Backend,
    min: i64,
    width: u8,
    p: &VirtualProof,
    binding: &[u8],
    extras: Option<&[Vec<multipoint::Evaluation>]>,
) -> Result<multipoint::Evaluation, &'static str> {
    let mut ctx = bind(b, None, &p.roots, min, width, Some(binding))?;
    bind_extra_claims(
        &mut ctx,
        extras,
        &chunks(width, b.num_variables())?,
        b.num_variables(),
    )?;
    Ok(multipoint::Evaluation {
        point: point(&mut ctx, b"recomposition-point", b.num_variables()),
        value: p.value,
    })
}
fn virtual_claim(
    b: &Backend,
    min: i64,
    width: u8,
    p: &VirtualProof,
    binding: &[u8],
) -> Result<multipoint::Evaluation, &'static str> {
    let mut ctx = bind(b, None, &p.roots, min, width, Some(binding))?;
    Ok(multipoint::Evaluation {
        point: point(&mut ctx, b"recomposition-point", b.num_variables()),
        value: p.value,
    })
}
fn prove_parts(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: Option<&Commitment>,
    data: Option<ProverData>,
    values: &[i64],
    min: i64,
    width: u8,
    external: Option<&[u8]>,
    override_bits: Option<Vec<Vec<Scalar>>>,
    prepared: Option<SharedBitWitness>,
    external_claims: Option<&[Vec<multipoint::Evaluation>]>,
) -> Result<RangeParts, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeProve);
    let trace_start = std::env::var_os("ZKIE_RANGE_TRACE").map(|_| std::time::Instant::now());
    checked_bounds(min, width)?;
    let n = b.num_variables();
    let shape = Shape::new(n)?;
    if values.len() != shape.lanes() {
        return Err("shape");
    }
    for &x in values {
        let d = i128::from(x) - i128::from(min);
        if d < 0 || d >= (1i128 << width) {
            return Err("out of range");
        }
    }
    let layout = chunks(width, n)?;
    if std::env::var_os("ZKIE_RANGE_TRACE").is_some() {
        eprintln!(
            "tensor_range variables={n} width={width} bit_elements={} chunks={layout:?}",
            shape.lanes() * width as usize
        );
    }
    if external_claims.is_some_and(|c| c.len() != layout.len()) {
        return Err("external bit claim shape");
    }
    if prepared.is_some() && override_bits.is_some() {
        return Err("bit witness conflict");
    }
    let mut tables = Vec::new();
    let mut roots = Vec::new();
    let mut datas = Vec::new();
    if let Some(prepared) = prepared {
        if prepared.chunks.len() != layout.len() {
            return Err("prepared bit shape");
        }
        for (chunk, &(start, size)) in prepared.chunks.into_iter().zip(&layout) {
            if chunk.start != start
                || chunk.width != size
                || chunk.table.len() != values.len() * size
            {
                return Err("prepared bit shape");
            }
            tables.push(chunk.table);
            roots.push(chunk.root);
            datas.push(chunk.data);
        }
    } else {
        for (index, &(start, size)) in layout.iter().enumerate() {
            let bit = match &override_bits {
                Some(v) => v.get(index).cloned().ok_or("override shape")?,
                None => tensor(values, min, start, size),
            };
            if bit.len() != values.len() * size {
                return Err("override shape");
            }
            tables.push(bit);
        }
        // Only virtual-input bindings identify the source polynomial here.
        // A committed-input binding can be shared by different roots; retain
        // separate ready groups rather than infer an identity from equal bytes.
        if let (Some(root), Some(data)) = (expected, data.as_ref()) {
            if &data.commitment() != root {
                return Err("range source data mismatch");
            }
        }
        let identity = data.as_ref().and_then(ProverData::source_identity);
        let committed = if let Some((owner, part)) = identity {
            let source = prepared_source(&owner, part, min, width, n)?;
            b.commit_ready_named(&source, &tables)
        } else if let (None, Some(external)) = (expected, external) {
            let source = bincode::serialize(&(b"range-bit-source-v1", external, min, width, n))
                .map_err(|_| "bit source")?;
            b.commit_ready_named(&source, &tables)
        } else {
            b.commit_ready(&tables)
        }
        .map_err(|_| "bit tensor commit")?;
        for (root, data) in committed {
            roots.push(root);
            datas.push(data);
        }
    }
    let mut parent = bind(b, expected, &roots, min, width, external)?;
    bind_extra_claims(&mut parent, external_claims, &layout, n)?;
    let r = point(&mut parent, b"recomposition-point", n);
    // The virtual input evaluation is a pending claim: its caller must route it.
    let base = basis(&r);
    let (value_opening, value) = match (expected, data) {
        (Some(root), Some(data)) => {
            let (opening, value) = boundary
                .open(b, OpeningRole::Dynamic, root, data, &r, &mut parent)
                .map_err(|_| "open value")?;
            (Some(opening), value)
        }
        (None, None) => (
            None,
            values
                .iter()
                .zip(&base)
                .fold(Scalar::new(0), |acc, (&v, &w)| acc + signed(v) * w),
        ),
        _ => return Err("range input binding"),
    };
    // The same row basis serves every chunk without a temporary weighted tensor.
    let mut sums = Vec::new();
    for (table, &(start, _size)) in tables.iter().zip(&layout) {
        let mut sum = Scalar::new(0);
        for (j, row) in table.chunks(base.len()).enumerate() {
            let p = Scalar::new(1u64 << (start + j));
            for (x, w) in row.iter().zip(&base) {
                sum += *x * (*w * p);
            }
        }
        sums.push(sum);
    }
    if sums.iter().fold(signed(min), |a, x| a + *x) != value {
        return Err("recomposition");
    }
    for sum in &sums {
        parent.append(b"chunk-sum", &F::encode(sum));
    }
    let mut proofs = Vec::new();
    for (i, &(start, size)) in layout.iter().enumerate() {
        let cb = b
            .with_num_variables(n + size.trailing_zeros() as usize)
            .map_err(|_| "tensor backend")?;
        let seed = parent.challenge(b"chunk-seed");
        let mut ctx = child(&cb, &roots[i], seed, start, size)?;
        let table = &tables[i];
        let weights = weighted_table(&base, start, size);
        let (sum, reconstruction, end) = {
            let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeReconstruction);
            product_sumcheck::prove::<F, _>(table, &weights, &mut ctx)
                .map_err(|_| "reconstruction sumcheck")?
        };
        if sum != sums[i] || end.right != weight(&end.claim.point, &r, start, size)? {
            return Err("reconstruction terminal");
        }
        ctx.append(b"reconstruction-value", &F::encode(&end.left));
        let br = point(&mut ctx, b"boolean-point", cb.num_variables());
        let minus: Vec<_> = table.iter().map(|x| *x - Scalar::new(1)).collect();
        let (zero, boolean, bend) = {
            let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeBoolean);
            mul_reduction::prove::<F, _>(table, &minus, &br, &mut ctx)
                .map_err(|_| "boolean sumcheck")?
        };
        if zero != Scalar::new(0) || bend.right != bend.left - Scalar::new(1) {
            return Err("not boolean");
        }
        let mut claims = vec![
            multipoint::Evaluation {
                point: end.claim.point,
                value: end.left,
            },
            multipoint::Evaluation {
                point: bend.claim.point,
                value: bend.left,
            },
        ];
        if let Some(external) = external_claims {
            claims.extend_from_slice(&external[i]);
        }
        let (merged, merge) = {
            let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeBitMergeProve);
            multipoint::prove(&mut ctx, 0, &claims, table)?
        };
        let (opening, opened) = boundary
            .open(
                &cb,
                OpeningRole::Dynamic,
                &roots[i],
                datas[i].clone(),
                &merged.point,
                &mut ctx,
            )
            .map_err(|_| "tensor opening")?;
        if opened != merged.value {
            return Err("tensor opening value");
        }
        proofs.push(Chunk {
            sum,
            reconstruction,
            reconstruction_value: end.left,
            boolean,
            boolean_value: bend.left,
            merge,
            opening,
        });
    }
    if let Some(started) = trace_start {
        eprintln!(
            "tensor_range_done variables={n} width={width} elapsed_ns={}",
            started.elapsed().as_nanos()
        );
    }
    Ok(RangeParts {
        roots,
        bit_tables: tables,
        bit_data: datas,
        value,
        value_opening,
        chunks: proofs,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    p: &Proof,
) -> Result<(), &'static str> {
    verify_impl(boundary, b, expected, min, width, p, None)
}
pub fn verify_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    p: &Proof,
    binding: &[u8],
) -> Result<(), &'static str> {
    verify_impl(boundary, b, expected, min, width, p, Some(binding))
}
pub fn bound_claim(
    b: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    p: &Proof,
    binding: &[u8],
) -> Result<(Vec<Scalar>, Scalar), &'static str> {
    let mut ctx = bind(b, Some(expected), &p.roots, min, width, Some(binding))?;
    Ok((
        point(&mut ctx, b"recomposition-point", b.num_variables()),
        p.value,
    ))
}
fn verify_impl(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    p: &Proof,
    external: Option<&[u8]>,
) -> Result<(), &'static str> {
    verify_parts(
        boundary,
        b,
        Some(expected),
        min,
        width,
        &p.roots,
        p.value,
        Some(&p.value_opening),
        &p.chunks,
        external,
        None,
    )
}
/// Verify range internals and return a pending input claim for the producer.
pub fn verify_virtual_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    min: i64,
    width: u8,
    p: &VirtualProof,
    binding: &[u8],
) -> Result<multipoint::Evaluation, &'static str> {
    verify_parts(
        boundary,
        b,
        None,
        min,
        width,
        &p.roots,
        p.value,
        None,
        &p.chunks,
        Some(binding),
        None,
    )?;
    virtual_claim(b, min, width, p, binding)
}
fn verify_parts(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: Option<&Commitment>,
    min: i64,
    width: u8,
    roots: &[Commitment],
    value: Scalar,
    value_opening: Option<&Opening>,
    proof_chunks: &[Chunk],
    external: Option<&[u8]>,
    external_claims: Option<&[Vec<multipoint::Evaluation>]>,
) -> Result<(), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeVerify);
    let n = b.num_variables();
    let layout = chunks(width, n)?;
    if proof_chunks.len() != layout.len()
        || external_claims.is_some_and(|c| c.len() != layout.len())
    {
        return Err("chunk count");
    }
    let mut parent = bind(b, expected, roots, min, width, external)?;
    bind_extra_claims(&mut parent, external_claims, &layout, n)?;
    let r = point(&mut parent, b"recomposition-point", n);
    match (expected, value_opening) {
        (Some(root), Some(opening)) => boundary
            .verify(
                b,
                OpeningRole::Dynamic,
                root,
                &r,
                &value,
                opening,
                &mut parent,
            )
            .map_err(|_| "value opening")?,
        (None, None) => (),
        _ => return Err("range input binding"),
    }
    if proof_chunks.iter().fold(signed(min), |a, c| a + c.sum) != value {
        return Err("recomposition");
    }
    for c in proof_chunks {
        parent.append(b"chunk-sum", &F::encode(&c.sum));
    }
    for (i, &(start, size)) in layout.iter().enumerate() {
        let cb = b
            .with_num_variables(n + size.trailing_zeros() as usize)
            .map_err(|_| "tensor backend")?;
        let seed = parent.challenge(b"chunk-seed");
        let mut ctx = child(&cb, &roots[i], seed, start, size)?;
        let c = &proof_chunks[i];
        let end = product_sumcheck::verify::<F, _>(
            cb.num_variables(),
            &c.sum,
            &c.reconstruction,
            &mut ctx,
        )
        .map_err(|_| "reconstruction sumcheck")?;
        if end.product != c.reconstruction_value * weight(&end.point, &r, start, size)? {
            return Err("reconstruction terminal");
        }
        ctx.append(b"reconstruction-value", &F::encode(&c.reconstruction_value));
        let br = point(&mut ctx, b"boolean-point", cb.num_variables());
        let bend = mul_reduction::verify::<F, _>(&br, &Scalar::new(0), &c.boolean, &mut ctx)
            .map_err(|_| "boolean sumcheck")?;
        if bend.claim != bend.weight * c.boolean_value * (c.boolean_value - Scalar::new(1)) {
            return Err("boolean terminal");
        }
        let mut claims = vec![
            multipoint::Evaluation {
                point: end.point,
                value: c.reconstruction_value,
            },
            multipoint::Evaluation {
                point: bend.point,
                value: c.boolean_value,
            },
        ];
        if let Some(external) = external_claims {
            claims.extend_from_slice(&external[i]);
        }
        let merged = {
            let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeBitMergeVerify);
            multipoint::verify(&mut ctx, 0, &claims, &c.merge)?
        };
        boundary
            .verify(
                &cb,
                OpeningRole::Dynamic,
                &roots[i],
                &merged.point,
                &merged.value,
                &c.opening,
                &mut ctx,
            )
            .map_err(|_| "tensor opening")?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::whir::Parameters;
    use crate::OpeningVerifier;
    struct Direct;
    impl OpeningBoundary for Direct {
        fn open(
            &self,
            b: &Backend,
            _: OpeningRole,
            _: &Commitment,
            d: ProverData,
            p: &Vec<Scalar>,
            c: &mut Context,
        ) -> Result<(Opening, Scalar), &'static str> {
            b.open(d, p, c).map_err(|_| "open")
        }
        fn verify(
            &self,
            b: &Backend,
            _: OpeningRole,
            r: &Commitment,
            p: &Vec<Scalar>,
            v: &Scalar,
            o: &Opening,
            c: &mut Context,
        ) -> Result<(), &'static str> {
            b.verify_opening(r, p, v, o, c).map_err(|_| "verify")
        }
    }
    #[test]
    fn tensor_ranges_and_negatives() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let values: Vec<i64> = (0..256).map(|i| i % 128 - 49).collect();
        let table: Vec<_> = values.iter().map(|&x| signed(x)).collect();
        let (root, data) = b.commit(&table, &mut b.context()).unwrap();
        let mut p = prove(&Direct, &b, &root, data.clone(), &values, -49, 7).unwrap();
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_ok());
        assert_eq!(chunks(7, 8).unwrap(), vec![(0, 4), (4, 2), (6, 1)]);
        assert_eq!(chunks(28, 16).unwrap(), vec![(0, 16), (16, 8), (24, 4)]);
        assert!(verify(&Direct, &b, &root, -48, 7, &p).is_err());
        assert!(verify(&Direct, &b, &root, -49, 6, &p).is_err());
        p.chunks[0].sum += Scalar::new(1);
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_err());
        p.chunks[0].sum -= Scalar::new(1);
        p.chunks[0].boolean_value += Scalar::new(1);
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_err());
        p.chunks[0].boolean_value -= Scalar::new(1);
        p.chunks[0].reconstruction_value += Scalar::new(1);
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_err());
        p.chunks[0].reconstruction_value -= Scalar::new(1);
        p.roots.push(p.roots[0].clone());
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_err());
        p.roots.pop();
        p.chunks.pop();
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_err());
        let mut outside = values.clone();
        outside[0] = 79;
        assert!(prove(&Direct, &b, &root, data.clone(), &outside, -49, 7).is_err());
        let layout = chunks(7, 8).unwrap();
        let mut bad: Vec<_> = layout
            .iter()
            .map(|&(j, n)| tensor(&values, -49, j, n))
            .collect();
        bad[0][0] += Scalar::new(2);
        bad[0][values.len()] -= Scalar::new(1);
        assert!(
            prove_with_tensors(&Direct, &b, &root, data, &values, -49, 7, None, Some(bad)).is_err()
        );
    }
    #[test]
    fn chunk_layout_keeps_native_large_domains() {
        for n in [16, 19, 20, 21, 22, 24] {
            let layout = chunks(62, n).unwrap();
            assert_eq!(layout.iter().map(|(_, w)| w).sum::<usize>(), 62);
            assert!(layout
                .iter()
                .all(|(_, w)| w.is_power_of_two() && n + w.trailing_zeros() as usize <= n.max(20)));
        }
        assert!(chunks(62, 25).is_err());
    }
    #[test]
    fn virtual_input_returns_bound_claim_and_rejects_tampering() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let values: Vec<i64> = (0..256).map(|i| i % 128 - 49).collect();
        let (mut proof, claim) =
            prove_virtual_bound(&Direct, &b, &values, -49, 7, b"request-a").unwrap();
        let verified = verify_virtual_bound(&Direct, &b, -49, 7, &proof, b"request-a").unwrap();
        assert_eq!(claim, verified);
        let expected = values
            .iter()
            .zip(basis(&claim.point))
            .fold(Scalar::new(0), |a, (&v, w)| a + signed(v) * w);
        assert_eq!(claim.value, expected);
        assert!(verify_virtual_bound(&Direct, &b, -49, 7, &proof, b"request-b").is_err());
        proof.value += Scalar::new(1);
        assert!(verify_virtual_bound(&Direct, &b, -49, 7, &proof, b"request-a").is_err());
        proof.value -= Scalar::new(1);
        proof.chunks.pop();
        assert!(verify_virtual_bound(&Direct, &b, -49, 7, &proof, b"request-a").is_err());
        let mut bad = values;
        bad[0] = 79;
        assert!(prove_virtual_bound(&Direct, &b, &bad, -49, 7, b"request-a").is_err());
        assert!(prove_virtual_bound(&Direct, &b, &bad, -49, 7, b"").is_err());
    }
    #[test]
    fn supported_widths_and_endpoints() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        for (min, width) in [(0, 1), (-128, 8), (-(1 << 27), 28), (-100, 62)] {
            let high = (i128::from(min) + (1i128 << width) - 1) as i64;
            let values: Vec<_> = (0..256)
                .map(|i| if i % 2 == 0 { min } else { high })
                .collect();
            let table: Vec<_> = values.iter().copied().map(signed).collect();
            let (root, data) = b.commit(&table, &mut b.context()).unwrap();
            let proof = prove(&Direct, &b, &root, data, &values, min, width).unwrap();
            verify(&Direct, &b, &root, min, width, &proof).unwrap();
        }
    }
}

fn prepared_source(
    owner: &[u8],
    part: u32,
    min: i64,
    width: u8,
    n: usize,
) -> Result<Vec<u8>, &'static str> {
    bincode::serialize(&(b"range-prepared-source-v1", owner, part, min, width, n))
        .map_err(|_| "range source")
}
/// Prepare bit tensors for an explicitly identified source before any challenge.
/// The proof path resolves this identity from the authenticated native view.
pub fn register_prepared_bits(
    b: &Backend,
    source: &[u8],
    part: u32,
    values: &[i64],
    min: i64,
    width: u8,
) -> Result<(), &'static str> {
    checked_bounds(min, width)?;
    if values.len() != 1usize << b.num_variables() {
        return Err("range preparation shape");
    }
    for &x in values {
        let d = i128::from(x) - i128::from(min);
        if d < 0 || d >= (1i128 << width) {
            return Err("out of range");
        }
    }
    let owner = b.identity_for_source(source).map_err(|_| "range source")?;
    let source = prepared_source(&owner, part, min, width, b.num_variables())?;
    let tables: Vec<_> = chunks(width, b.num_variables())?
        .iter()
        .map(|&(start, size)| tensor(values, min, start, size))
        .collect();
    b.register_ready(&source, &tables)
        .map_err(|_| "range preparation")
}

/// Materialize a previously registered bit set (or a local ready set outside
/// global execution); the proof still binds its own input relation and range.
pub fn prepare_shared_bits_named(
    b: &Backend,
    values: &[i64],
    min: i64,
    width: u8,
    source: &[u8],
) -> Result<SharedBitWitness, &'static str> {
    checked_bounds(min, width)?;
    if values.len() != 1usize << b.num_variables() {
        return Err("range shape");
    }
    for &x in values {
        let d = i128::from(x) - i128::from(min);
        if d < 0 || d >= 1i128 << width {
            return Err("out of range");
        }
    }
    let layout = chunks(width, b.num_variables())?;
    let tables: Vec<_> = layout
        .iter()
        .map(|&(start, size)| tensor(values, min, start, size))
        .collect();
    let views = b
        .commit_ready_named(source, &tables)
        .map_err(|_| "range named preparation")?;
    Ok(SharedBitWitness {
        chunks: layout
            .into_iter()
            .zip(tables)
            .zip(views)
            .map(|(((start, width), table), (root, data))| SharedBitChunk {
                start,
                width,
                table,
                root,
                data,
            })
            .collect(),
    })
}
pub fn register_virtual_bits(
    b: &Backend,
    source: &[u8],
    values: &[i64],
    min: i64,
    width: u8,
) -> Result<(), &'static str> {
    checked_bounds(min, width)?;
    if values.len() != 1usize << b.num_variables() {
        return Err("range shape");
    }
    for &x in values {
        let d = i128::from(x) - i128::from(min);
        if d < 0 || d >= 1i128 << width {
            return Err("out of range");
        }
    }
    let tables: Vec<_> = chunks(width, b.num_variables())?
        .iter()
        .map(|&(start, size)| tensor(values, min, start, size))
        .collect();
    b.register_ready(source, &tables)
        .map_err(|_| "range preparation")
}

pub fn prove_virtual_collected_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    values: &[i64],
    min: i64,
    width: u8,
    binding: &[u8],
    prepared: SharedBitWitness,
) -> Result<(VirtualProof, multipoint::Evaluation), &'static str> {
    let p = prove_parts(
        boundary,
        b,
        None,
        None,
        values,
        min,
        width,
        Some(binding),
        None,
        Some(prepared),
        None,
    )?;
    let proof = VirtualProof {
        roots: p.roots,
        value: p.value,
        chunks: p.chunks,
    };
    let claim = virtual_claim_with_extras(b, min, width, &proof, binding, None)?;
    Ok((proof, claim))
}

pub fn register_virtual_bound(
    b: &Backend,
    values: &[i64],
    min: i64,
    width: u8,
    binding: &[u8],
) -> Result<(), &'static str> {
    let source = bincode::serialize(&(
        b"range-bit-source-v1",
        binding,
        min,
        width,
        b.num_variables(),
    ))
    .map_err(|_| "range identity")?;
    register_virtual_bits(b, &source, values, min, width)
}

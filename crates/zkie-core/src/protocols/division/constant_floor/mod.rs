//! Unified power-of-two rescale: X + offset = 2^shift Y + R.
//! Zero offset is Floor; half-scale offset is nearest, ties toward +infinity.
//! The surrounding graph must bind the input and output commitments.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{arithmetic::affine, opening::OpeningBoundary, range, shape::Shape};

/// Dynamic requantization policy; static table rounding is independent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Rounding {
    Floor,
    NearestTiesPositiveInfinity,
}
impl Rounding {
    pub fn offset(self, shift: u8) -> Result<i64, &'static str> {
        if shift > 62 {
            return Err("rescale shift");
        }
        Ok(if shift == 0 || self == Self::Floor {
            0
        } else {
            1i64 << (shift - 1)
        })
    }
}
/// Signed Euclidean division, including exact identity. Upscaling is affine.
pub fn requantize(value: i128, shift: u8, rounding: Rounding) -> Result<i128, &'static str> {
    let bias = i128::from(rounding.offset(shift)?);
    Ok(value
        .checked_add(bias)
        .ok_or("rescale integer overflow")?
        .div_euclid(1i128 << shift))
}
const CENTER: i128 = ((1u128 << 64) - (1u128 << 32)) as i128 / 2;
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub offset: i64,
    pub shift: u8,
    pub numerator_min: i64,
    pub numerator_bits: u8,
    pub range_strategy: range::strategy::Strategy,
    pub quotient_min: i64,
    pub quotient_bits: u8,
}
impl Config {
    /// Whether the quotient and remainder bounds, together with the affine
    /// equality and the checked centered-field bound, imply the numerator bound.
    pub fn numerator_range_implied(self) -> Result<bool, &'static str> {
        self.validate()?;
        let d = 1i128 << self.shift;
        let qlo = i128::from(self.quotient_min);
        let qhi = qlo + (1i128 << self.quotient_bits) - 1;
        let nlo = i128::from(self.numerator_min);
        let nhi = nlo + (1i128 << self.numerator_bits) - 1;
        Ok(qlo * d - i128::from(self.offset) >= nlo
            && qhi * d + d - 1 - i128::from(self.offset) <= nhi)
    }
    pub fn validate(self) -> Result<(), &'static str> {
        if self.shift == 0 || self.shift > 62 {
            return Err("shift");
        }
        if self.offset != 0 && self.offset != (1i64 << (self.shift - 1)) {
            return Err("rescale offset");
        }
        range::checked_bounds(self.numerator_min, self.numerator_bits)?;
        range::checked_bounds(self.quotient_min, self.quotient_bits)?;
        let qlo = i128::from(self.quotient_min);
        let qhi = qlo + (1i128 << self.quotient_bits) - 1;
        let d = 1i128 << self.shift;
        let nlo = i128::from(self.numerator_min);
        let nhi = nlo + (1i128 << self.numerator_bits) - 1;
        let plo = qlo * d - i128::from(self.offset);
        let phi = qhi * d + d - 1 - i128::from(self.offset);
        if plo < -CENTER || phi > CENTER || nlo - phi < -CENTER || nhi - plo > CENTER {
            return Err("field wrap");
        }
        Ok(())
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub numerator: Commitment,
    pub quotient: Commitment,
    pub remainder: Commitment,
}
pub struct Data {
    pub numerator: ProverData,
    pub quotient: ProverData,
    pub remainder: ProverData,
}
pub struct Witness {
    pub numerator: Vec<i64>,
    pub quotient: Vec<i64>,
    pub remainder: Vec<i64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: Vec<range::strategy::Proof>,
    equation: affine::Proof,
}
fn version(b: &Backend) -> affine::Version {
    match b.num_variables() {
        8 => affine::Version::Rows256,
        9 => affine::Version::Rows512,
        n => affine::Version::Variables(n),
    }
}
fn statement(r: &Roots, c: Config) -> affine::Statement {
    affine::Statement {
        roots: vec![r.numerator.clone(), r.quotient.clone(), r.remainder.clone()],
        coefficients: vec![
            Scalar::new(1),
            Scalar::new(0) - Scalar::new(1u64 << c.shift),
            Scalar::new(0) - Scalar::new(1),
        ],
        constant: range::signed(c.offset),
    }
}
pub fn compute(values: &[i64], cfg: Config) -> Result<Witness, &'static str> {
    cfg.validate()?;
    let d = 1i64 << cfg.shift;
    let mut q = Vec::with_capacity(values.len());
    let mut r = Vec::with_capacity(values.len());
    for &v in values {
        let biased = i128::from(v) + i128::from(cfg.offset);
        q.push(
            i64::try_from(biased.div_euclid(i128::from(d)))
                .map_err(|_| "rescale quotient overflow")?,
        );
        r.push(
            i64::try_from(biased.rem_euclid(i128::from(d)))
                .map_err(|_| "rescale remainder overflow")?,
        );
    }
    range::check_values(values, cfg.numerator_min, cfg.numerator_bits)?;
    range::check_values(&q, cfg.quotient_min, cfg.quotient_bits)?;
    Ok(Witness {
        numerator: values.to_vec(),
        quotient: q,
        remainder: r,
    })
}
pub fn commit(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let len = Shape::new(b.num_variables())?.lanes();
    if [w.numerator.len(), w.quotient.len(), w.remainder.len()] != [len; 3] {
        return Err("shape");
    }
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for col in [&w.numerator, &w.quotient, &w.remainder] {
        let values: Vec<_> = col.iter().copied().map(range::signed).collect();
        let (r, d) = b.commit(&values, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        data.push(d);
    }
    Ok((
        Roots {
            numerator: roots.remove(0),
            quotient: roots.remove(0),
            remainder: roots.remove(0),
        },
        Data {
            numerator: data.remove(0),
            quotient: data.remove(0),
            remainder: data.remove(0),
        },
    ))
}
pub fn prove_named(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    cfg: Config,
    r: &Roots,
    d: &Data,
    w: &Witness,
    source: &[u8],
) -> Result<Proof, &'static str> {
    let _scope = crate::metrics::Scope::new("rescale");
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::FloorProve);
    cfg.validate()?;
    let len = Shape::new(b.num_variables())?.lanes();
    if [w.numerator.len(), w.quotient.len(), w.remainder.len()] != [len; 3] {
        return Err("shape");
    }
    let mut cols = Vec::new();
    if !cfg.numerator_range_implied()? {
        cols.push((
            0,
            &r.numerator,
            &d.numerator,
            &w.numerator,
            cfg.numerator_min,
            cfg.numerator_bits,
        ));
    }
    cols.push((
        1,
        &r.quotient,
        &d.quotient,
        &w.quotient,
        cfg.quotient_min,
        cfg.quotient_bits,
    ));
    cols.push((2, &r.remainder, &d.remainder, &w.remainder, 0, cfg.shift));
    let ranges = cols
        .into_iter()
        .map(|(part, root, data, values, min, bits)| {
            cfg.range_strategy.prove(
                boundary,
                b,
                root,
                data,
                values,
                min,
                bits,
                &range::strategy::column_binding(source, part, min, bits)?,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let equation = affine::prove(
        boundary,
        version(b),
        b,
        &statement(r, cfg),
        &[d.numerator.clone(), d.quotient.clone(), d.remainder.clone()],
    )?;
    Ok(Proof { ranges, equation })
}
pub fn verify_named(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    cfg: Config,
    r: &Roots,
    p: &Proof,
    source: &[u8],
) -> Result<(), &'static str> {
    let _scope = crate::metrics::Scope::new("rescale");
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::FloorVerify);
    cfg.validate()?;
    let mut cols = Vec::new();
    // Three-range proofs are the original format and remain accepted. A
    // two-range proof is valid only when the checked bounds imply the third.
    match p.ranges.len() {
        3 => cols.push((0, &r.numerator, cfg.numerator_min, cfg.numerator_bits)),
        2 if cfg.numerator_range_implied()? => {}
        _ => return Err("shape"),
    }
    cols.push((1, &r.quotient, cfg.quotient_min, cfg.quotient_bits));
    cols.push((2, &r.remainder, 0, cfg.shift));
    for ((part, root, min, bits), proof) in cols.into_iter().zip(&p.ranges) {
        cfg.range_strategy.verify(
            boundary,
            b,
            root,
            min,
            bits,
            proof,
            &range::strategy::column_binding(source, part, min, bits)?,
        )?;
    }
    affine::verify(boundary, version(b), b, &statement(r, cfg), &p.equation)
}

pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    r: &Roots,
    d: &Data,
    w: &Witness,
) -> Result<Proof, &'static str> {
    prove_named(boundary, b, c, r, d, w, b"standalone-rescale")
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    r: &Roots,
    p: &Proof,
) -> Result<(), &'static str> {
    verify_named(boundary, b, c, r, p, b"standalone-rescale")
}
/// Floor relation with an uncommitted numerator. The returned numerator claim
/// must be closed by its producer; quotient and remainder remain committed.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualRoots {
    pub quotient: Commitment,
    pub remainder: Commitment,
}
pub struct VirtualData {
    pub quotient: ProverData,
    pub remainder: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualProof {
    quotient_range: range::Proof,
    remainder_range: range::Proof,
    equation: crate::protocols::arithmetic::affine_broadcast::Proof,
}
fn virtual_scope(cfg: Config, binding: &[u8]) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() || !cfg.numerator_range_implied()? {
        return Err("virtual floor requires binding and implied numerator range");
    }
    let mut out = binding.to_vec();
    out.extend_from_slice(b"zkie-rescale-offset-v2");
    out.push(cfg.shift);
    out.extend_from_slice(&cfg.offset.to_le_bytes());
    out.extend_from_slice(&cfg.numerator_min.to_le_bytes());
    out.push(cfg.numerator_bits);
    out.extend_from_slice(&cfg.quotient_min.to_le_bytes());
    out.push(cfg.quotient_bits);
    Ok(out)
}
pub fn commit_virtual(
    b: &Backend,
    w: &Witness,
) -> Result<(VirtualRoots, VirtualData), &'static str> {
    let len = Shape::new(b.num_variables())?.lanes();
    if [w.numerator.len(), w.quotient.len(), w.remainder.len()] != [len; 3] {
        return Err("shape");
    }
    let q: Vec<_> = w.quotient.iter().copied().map(range::signed).collect();
    let r: Vec<_> = w.remainder.iter().copied().map(range::signed).collect();
    let (qr, qd) = b
        .commit(&q, &mut b.context())
        .map_err(|_| "quotient commit")?;
    let (rr, rd) = b
        .commit(&r, &mut b.context())
        .map_err(|_| "remainder commit")?;
    Ok((
        VirtualRoots {
            quotient: qr,
            remainder: rr,
        },
        VirtualData {
            quotient: qd,
            remainder: rd,
        },
    ))
}
fn virtual_statement<'a>(
    b: &'a Backend,
    r: &'a VirtualRoots,
    cfg: Config,
) -> Result<crate::protocols::arithmetic::affine_broadcast::Statement<'a>, &'static str> {
    use crate::protocols::{
        arithmetic::affine_broadcast::{Column, Statement},
        opening::OpeningRole,
        tensor::axis_map::AxisMap,
    };
    let map = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
    Ok(Statement {
        constant: range::signed(cfg.offset),
        columns: vec![
            Column {
                backend: b,
                root: &r.quotient,
                coefficient: Scalar::new(0) - Scalar::new(1u64 << cfg.shift),
                role: OpeningRole::Dynamic,
                map: map.clone(),
                zero_axes: vec![],
            },
            Column {
                backend: b,
                root: &r.remainder,
                coefficient: Scalar::new(0) - Scalar::new(1),
                role: OpeningRole::Dynamic,
                map,
                zero_axes: vec![],
            },
        ],
    })
}
pub fn prove_virtual(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    cfg: Config,
    r: &VirtualRoots,
    d: &VirtualData,
    w: &Witness,
    binding: &[u8],
) -> Result<(VirtualProof, crate::protocols::multipoint::Evaluation), &'static str> {
    let _scope = crate::metrics::Scope::new("rescale");
    let scope = virtual_scope(cfg, binding)?;
    let len = Shape::new(b.num_variables())?.lanes();
    if [w.numerator.len(), w.quotient.len(), w.remainder.len()] != [len; 3] {
        return Err("shape");
    }
    let qp = range::prove(
        boundary,
        b,
        &r.quotient,
        d.quotient.clone(),
        &w.quotient,
        cfg.quotient_min,
        cfg.quotient_bits,
    )?;
    let rp = range::prove(
        boundary,
        b,
        &r.remainder,
        d.remainder.clone(),
        &w.remainder,
        0,
        cfg.shift,
    )?;
    let statement = virtual_statement(b, r, cfg)?;
    let (equation, claim) = crate::protocols::arithmetic::affine_broadcast::prove_virtual_column(
        boundary,
        b,
        &statement,
        &[d.quotient.clone(), d.remainder.clone()],
        &scope,
        Scalar::new(1),
    )?;
    Ok((
        VirtualProof {
            quotient_range: qp,
            remainder_range: rp,
            equation,
        },
        claim,
    ))
}
pub fn verify_virtual(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    cfg: Config,
    r: &VirtualRoots,
    p: &VirtualProof,
    binding: &[u8],
) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
    let _scope = crate::metrics::Scope::new("rescale");
    let scope = virtual_scope(cfg, binding)?;
    range::verify(
        boundary,
        b,
        &r.quotient,
        cfg.quotient_min,
        cfg.quotient_bits,
        &p.quotient_range,
    )?;
    range::verify(boundary, b, &r.remainder, 0, cfg.shift, &p.remainder_range)?;
    let statement = virtual_statement(b, r, cfg)?;
    crate::protocols::arithmetic::affine_broadcast::verify_virtual_column(
        boundary,
        b,
        &statement,
        &p.equation,
        &scope,
        Scalar::new(1),
    )
}

/// Linked floor proof that reuses a separately supplied quotient range proof.
/// Verification always checks that proof against this exact quotient root and
/// the configured range; the caller must also close the returned source claim.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualSharedRangeProof {
    remainder_range: range::Proof,
    equation: crate::protocols::arithmetic::affine_broadcast::Proof,
}

pub fn prove_virtual_shared_range(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    cfg: Config,
    r: &VirtualRoots,
    d: &VirtualData,
    w: &Witness,
    binding: &[u8],
) -> Result<
    (
        VirtualSharedRangeProof,
        crate::protocols::multipoint::Evaluation,
    ),
    &'static str,
> {
    let _scope = crate::metrics::Scope::new("rescale");
    let scope = virtual_scope(cfg, binding)?;
    let len = Shape::new(b.num_variables())?.lanes();
    if [w.numerator.len(), w.quotient.len(), w.remainder.len()] != [len; 3] {
        return Err("shape");
    }
    let remainder_range = range::prove(
        boundary,
        b,
        &r.remainder,
        d.remainder.clone(),
        &w.remainder,
        0,
        cfg.shift,
    )?;
    let statement = virtual_statement(b, r, cfg)?;
    let (equation, claim) = crate::protocols::arithmetic::affine_broadcast::prove_virtual_column(
        boundary,
        b,
        &statement,
        &[d.quotient.clone(), d.remainder.clone()],
        &scope,
        Scalar::new(1),
    )?;
    Ok((
        VirtualSharedRangeProof {
            remainder_range,
            equation,
        },
        claim,
    ))
}

pub fn verify_virtual_shared_range(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    cfg: Config,
    r: &VirtualRoots,
    quotient_range: &range::Proof,
    p: &VirtualSharedRangeProof,
    binding: &[u8],
) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
    let _scope = crate::metrics::Scope::new("rescale");
    let scope = virtual_scope(cfg, binding)?;
    range::verify(
        boundary,
        b,
        &r.quotient,
        cfg.quotient_min,
        cfg.quotient_bits,
        quotient_range,
    )?;
    range::verify(boundary, b, &r.remainder, 0, cfg.shift, &p.remainder_range)?;
    let statement = virtual_statement(b, r, cfg)?;
    crate::protocols::arithmetic::affine_broadcast::verify_virtual_column(
        boundary,
        b,
        &statement,
        &p.equation,
        &scope,
        Scalar::new(1),
    )
}

pub mod virtual_output;

#[derive(serde::Serialize, serde::Deserialize)]
enum SharedQuotientProof {
    Bits(range::Proof),
    Chunks(range::chunked::Proof),
}
fn shared_chunk_config(c: Config) -> range::chunked::Config {
    range::chunked::Config {
        minimum: c.quotient_min,
        width: c.quotient_bits,
        chunk_bits: 16,
        retain_top_bits: true,
    }
}
pub fn shared_bit_width(
    c: Config,
    strategy: range::strategy::Strategy,
) -> Result<u8, &'static str> {
    match strategy {
        range::strategy::Strategy::Bits => Ok(c.quotient_bits),
        range::strategy::Strategy::Chunks16 => shared_chunk_config(c).top_width(),
    }
}
pub fn register_shared_ranges(
    b: &Backend,
    c: Config,
    strategy: range::strategy::Strategy,
    w: &Witness,
    source: &[u8],
    base: &[u8],
) -> Result<(), &'static str> {
    let scope = virtual_scope(c, base)?;
    match strategy {
        range::strategy::Strategy::Bits => range::register_prepared_bits(
            b,
            source,
            0,
            &w.quotient,
            c.quotient_min,
            c.quotient_bits,
        )?,
        range::strategy::Strategy::Chunks16 => {
            range::chunked::register(b, shared_chunk_config(c), &w.quotient, &scope)?
        }
    };
    strategy.register(b, source, 1, &w.remainder, 0, c.shift, &scope)
}
/// A committed quotient range whose authenticated bit tensors can be reused.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct SharedProof {
    quotient_range: SharedQuotientProof,
    remainder_range: range::strategy::Proof,
    equation: crate::protocols::arithmetic::affine_broadcast::Proof,
}
impl SharedProof {
    pub fn quotient_bits(&self) -> &[Commitment] {
        match &self.quotient_range {
            SharedQuotientProof::Bits(p) => p.bit_roots(),
            SharedQuotientProof::Chunks(p) => {
                p.top_bits().expect("validated retained bits").bit_roots()
            }
        }
    }
}
pub fn prove_shared_with_strategy(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    strategy: range::strategy::Strategy,
    r: &VirtualRoots,
    d: &VirtualData,
    w: &Witness,
    base: &[u8],
) -> Result<
    (
        SharedProof,
        crate::protocols::multipoint::Evaluation,
        range::SharedBitWitness,
    ),
    &'static str,
> {
    let _scope = crate::metrics::Scope::new("rescale");
    let scope = virtual_scope(c, base)?;
    let (quotient_range, bits) = match strategy {
        range::strategy::Strategy::Bits => {
            let (p, w) = range::prove_shared_bound(
                boundary,
                b,
                &r.quotient,
                d.quotient.clone(),
                &w.quotient,
                c.quotient_min,
                c.quotient_bits,
                &scope,
            )?;
            (SharedQuotientProof::Bits(p), w)
        }
        range::strategy::Strategy::Chunks16 => {
            let (p, w) = range::chunked::prove(
                boundary,
                b,
                shared_chunk_config(c),
                &r.quotient,
                &d.quotient,
                &w.quotient,
                &scope,
            )?;
            (
                SharedQuotientProof::Chunks(p),
                w.ok_or("missing quotient sign bits")?,
            )
        }
    };
    let remainder_range = strategy.prove(
        boundary,
        b,
        &r.remainder,
        &d.remainder,
        &w.remainder,
        0,
        c.shift,
        &scope,
    )?;
    let (equation, claim) = crate::protocols::arithmetic::affine_broadcast::prove_virtual_column(
        boundary,
        b,
        &virtual_statement(b, r, c)?,
        &[d.quotient.clone(), d.remainder.clone()],
        &scope,
        Scalar::new(1),
    )?;
    Ok((
        SharedProof {
            quotient_range,
            remainder_range,
            equation,
        },
        claim,
        bits,
    ))
}
pub fn verify_shared_with_strategy(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    strategy: range::strategy::Strategy,
    r: &VirtualRoots,
    p: &SharedProof,
    base: &[u8],
) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
    let _scope = crate::metrics::Scope::new("rescale");
    let scope = virtual_scope(c, base)?;
    match (strategy, &p.quotient_range) {
        (range::strategy::Strategy::Bits, SharedQuotientProof::Bits(p)) => range::verify_bound(
            boundary,
            b,
            &r.quotient,
            c.quotient_min,
            c.quotient_bits,
            p,
            &scope,
        )?,
        (range::strategy::Strategy::Chunks16, SharedQuotientProof::Chunks(p)) => {
            range::chunked::verify(boundary, b, shared_chunk_config(c), &r.quotient, p, &scope)?
        }
        _ => return Err("quotient range representation"),
    }
    strategy.verify(
        boundary,
        b,
        &r.remainder,
        0,
        c.shift,
        &p.remainder_range,
        &scope,
    )?;
    crate::protocols::arithmetic::affine_broadcast::verify_virtual_column(
        boundary,
        b,
        &virtual_statement(b, r, c)?,
        &p.equation,
        &scope,
        Scalar::new(1),
    )
}

pub fn prove_shared_bits(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    r: &VirtualRoots,
    d: &VirtualData,
    w: &Witness,
    base: &[u8],
) -> Result<
    (
        SharedProof,
        crate::protocols::multipoint::Evaluation,
        range::SharedBitWitness,
    ),
    &'static str,
> {
    prove_shared_with_strategy(
        boundary,
        b,
        c,
        range::strategy::Strategy::Bits,
        r,
        d,
        w,
        base,
    )
}
pub fn verify_shared_bits(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    r: &VirtualRoots,
    p: &SharedProof,
    base: &[u8],
) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
    verify_shared_with_strategy(boundary, b, c, range::strategy::Strategy::Bits, r, p, base)
}
/// Identified variant for forward-collected quotient/remainder columns.
pub fn commit_virtual_named(
    b: &Backend,
    w: &Witness,
    source: &[u8],
) -> Result<(VirtualRoots, VirtualData), &'static str> {
    let values: Vec<_> = [&w.quotient, &w.remainder]
        .into_iter()
        .map(|v| v.iter().copied().map(range::signed).collect())
        .collect();
    let mut views = b
        .commit_ready_named(source, &values)
        .map_err(|_| "rescale named commitment")?
        .into_iter();
    let (quotient, qd) = views.next().ok_or("rescale quotient")?;
    let (remainder, rd) = views.next().ok_or("rescale remainder")?;
    Ok((
        VirtualRoots {
            quotient,
            remainder,
        },
        VirtualData {
            quotient: qd,
            remainder: rd,
        },
    ))
}

pub fn commit_named(
    b: &Backend,
    w: &Witness,
    source: &[u8],
) -> Result<(Roots, Data), &'static str> {
    let columns: Vec<_> = [&w.numerator, &w.quotient, &w.remainder]
        .into_iter()
        .map(|v| v.iter().copied().map(range::signed).collect())
        .collect();
    let mut views = b
        .commit_ready_named(source, &columns)
        .map_err(|_| "named division commit")?
        .into_iter();
    let (numerator, numerator_data) = views.next().ok_or("division columns")?;
    let (quotient, quotient_data) = views.next().ok_or("division columns")?;
    let (remainder, remainder_data) = views.next().ok_or("division columns")?;
    Ok((
        Roots {
            numerator,
            quotient,
            remainder,
        },
        Data {
            numerator: numerator_data,
            quotient: quotient_data,
            remainder: remainder_data,
        },
    ))
}
impl Witness {
    pub fn into_prepared(
        self,
        c: Config,
    ) -> Result<crate::pcs::witness::IntegerColumns, &'static str> {
        c.validate()?;
        let mut ranges = vec![];
        if !c.numerator_range_implied()? {
            ranges.push((0, c.numerator_min, c.numerator_bits));
        }
        ranges.push((1, c.quotient_min, c.quotient_bits));
        ranges.push((2, 0, c.shift));
        Ok(crate::pcs::witness::IntegerColumns {
            range_strategy: c.range_strategy,
            columns: vec![self.numerator, self.quotient, self.remainder],
            ranges,
        })
    }
}

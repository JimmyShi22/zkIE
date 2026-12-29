//! Bounded wide signed clipped rescale with native row witnesses.
//! Source Score and returned masked-score claim must be authenticated by the caller.
//! The caller MUST verify a tagged Lookup binding the index and endpoint flag
//! roots to the authenticated table before using the returned source claim.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{
    arithmetic::{affine, affine_broadcast, pointwise_product as product},
    division::clipped_rescale::endpoint,
    multipoint::Evaluation,
    opening::{OpeningBoundary, OpeningRole},
    range,
    tensor::{axis_map::AxisMap, bounded_broadcast as bound, bounded_signed_limb as limb},
};
use crate::Transcript;
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub bound_bits: u8,
    pub extra: i64,
    pub shift: u8,
    pub cutoff: i64,
    /// Zero retains bit tensors; otherwise fixed-width range chunks.
    pub range_chunk_bits: u8,
}
impl Config {
    fn validate(self) -> Result<(i128, i128, i64, u8), &'static str> {
        if !(2..=62).contains(&self.bound_bits)
            || self.shift == 0
            || self.shift >= self.bound_bits
            || self.cutoff <= 0
            || self.extra < 0
            || ![0, 8, 12, 16].contains(&self.range_chunk_bits)
        {
            return Err("wide clipped configuration");
        }
        let b = 1i128 << self.bound_bits;
        let a = 1i128 << self.shift;
        let l = b / a;
        let center = ((1i128 << 64) - (1i128 << 32)) / 2;
        let p = (1i128 << 64) - (1i128 << 32) + 1;
        if i128::from(self.extra) >= b
            || b + i128::from(self.extra) > center
            || self.cutoff > (1 << 29)
            || b * 3 + a * i128::from(self.cutoff) + a >= p
            || i128::from(self.cutoff) * (3 * l - 1) >= p
        {
            return Err("wide clipped capacity");
        }
        Ok((b, a, l as i64, self.bound_bits - self.shift))
    }
}
#[derive(Clone)]
pub struct Witness {
    pub index: Vec<i64>,
    pub flag: Vec<i64>,
    pub k: Vec<i64>,
    pub gap: Vec<i64>,
    pub low: Vec<i64>,
    pub remainder: Vec<i64>,
    pub tail: Vec<i64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub index: Commitment,
    pub flag: Commitment,
    pub k: Commitment,
    pub gap: Commitment,
    pub low: Commitment,
    pub remainder: Commitment,
    pub tail: Commitment,
}
pub struct Data {
    pub index: ProverData,
    pub flag: ProverData,
    pub k: ProverData,
    pub gap: ProverData,
    pub low: ProverData,
    pub remainder: ProverData,
    pub tail: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
enum RangeProof {
    Bits(range::Proof),
    Chunks(range::chunked::Proof),
}
fn chunk_config(c: Config, width: u8, retain_top_bits: bool) -> range::chunked::Config {
    range::chunked::Config {
        minimum: 0,
        width,
        chunk_bits: c.range_chunk_bits,
        retain_top_bits,
    }
}
fn range_binding(bind: &[u8], role: &[u8]) -> Result<Vec<u8>, &'static str> {
    bincode::serialize(&(b"wide-range-chunks-v1", bind, role)).map_err(|_| "range chunk binding")
}
fn verify_range(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    root: &Commitment,
    width: u8,
    retain: bool,
    p: &RangeProof,
    bind: &[u8],
    role: &[u8],
) -> Result<(), &'static str> {
    match p {
        RangeProof::Bits(p) if c.range_chunk_bits == 0 => {
            range::verify_bound(boundary, b, root, 0, width, p, bind)
        }
        RangeProof::Chunks(p) if c.range_chunk_bits != 0 => range::chunked::verify(
            boundary,
            b,
            chunk_config(c, width, retain),
            root,
            p,
            &range_binding(bind, role)?,
        ),
        _ => Err("range implementation mismatch"),
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    row: limb::Proof,
    k_bound: bound::Proof,
    low: RangeProof,
    remainder: RangeProof,
    endpoint_roots: endpoint::BitRoots,
    endpoint: endpoint::BitGuard,
    tail: affine::Proof,
    zero: product::VirtualProof,
    source: affine_broadcast::Proof,
}
pub fn compute(
    c: Config,
    scores: &[i64],
    rows: &[i64],
    row_index: impl Fn(usize) -> usize,
) -> Result<Witness, &'static str> {
    let (b, a, l, _) = c.validate()?;
    let mut w = Witness {
        index: vec![],
        flag: vec![],
        k: vec![],
        gap: vec![],
        low: vec![],
        remainder: vec![],
        tail: vec![],
    };
    for (n, &score) in scores.iter().enumerate() {
        let row = i128::from(*rows.get(row_index(n)).ok_or("wide clipped row")?);
        let x = i128::from(score);
        if x < -b || x > b || row < -b || row > b + i128::from(c.extra) || x > row {
            return Err("wide clipped input");
        }
        let j = (row + b) / b;
        let d = x - row;
        let q = (d + a / 2).div_euclid(a) + i128::from(c.cutoff);
        let i = q.max(0);
        let tail = (-q).max(0);
        let k = tail / i128::from(l);
        let t = tail % i128::from(l);
        let rem = (d + a / 2).rem_euclid(a);
        if i > i128::from(c.cutoff) || k > j {
            return Err("wide clipped derived bound");
        }
        w.index.push(i as i64);
        w.flag.push(i64::from(i == i128::from(c.cutoff)));
        w.k.push(k as i64);
        w.gap.push((j - k) as i64);
        w.low.push(t as i64);
        w.remainder.push(rem as i64);
        w.tail.push(tail as i64);
    }
    Ok(w)
}
pub fn commit(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let n = 1usize
        .checked_shl(b.num_variables() as u32)
        .ok_or("wide clipped shape")?;
    let commit = |v: &[i64]| {
        if v.len() != n {
            return Err("wide clipped shape");
        }
        b.commit(
            &v.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .map_err(|_| "wide clipped commit")
    };
    let (index, id) = commit(&w.index)?;
    let (flag, fd) = commit(&w.flag)?;
    let (k, kd) = commit(&w.k)?;
    let (gap, gd) = commit(&w.gap)?;
    let (low, ld) = commit(&w.low)?;
    let (remainder, rd) = commit(&w.remainder)?;
    let (tail, td) = commit(&w.tail)?;
    Ok((
        Roots {
            index,
            flag,
            k,
            gap,
            low,
            remainder,
            tail,
        },
        Data {
            index: id,
            flag: fd,
            k: kd,
            gap: gd,
            low: ld,
            remainder: rd,
            tail: td,
        },
    ))
}
fn scope(c: Config, binding: &[u8]) -> Result<Vec<u8>, &'static str> {
    c.validate()?;
    if binding.is_empty() {
        return Err("wide clipped binding");
    }
    let mut out = binding.to_vec();
    out.extend_from_slice(b"zkie-wide-clipped-rescale-v1");
    out.extend_from_slice(&bincode::serialize(&c).map_err(|_| "wide clipped config")?);
    Ok(out)
}
fn tail_statement(c: Config, r: &Roots) -> Result<affine::Statement, &'static str> {
    let (_, _, l, _) = c.validate()?;
    Ok(affine::Statement {
        roots: vec![r.tail.clone(), r.k.clone(), r.low.clone()],
        coefficients: vec![Scalar::new(1), -range::signed(l), -Scalar::new(1)],
        constant: Scalar::new(0),
    })
}
fn source_statement<'a>(
    c: Config,
    rows: &'a Backend,
    tensor: &'a Backend,
    map: &AxisMap,
    row: &'a Commitment,
    r: &'a Roots,
) -> Result<affine_broadcast::Statement<'a>, &'static str> {
    let (b, a, _, _) = c.validate()?;
    let full = AxisMap::new(
        tensor.num_variables(),
        (0..tensor.num_variables()).collect(),
    )?;
    let col = |backend, root, coefficient, map| affine_broadcast::Column {
        backend,
        root,
        coefficient,
        role: OpeningRole::Dynamic,
        map,
        zero_axes: Vec::new(),
    };
    Ok(affine_broadcast::Statement {
        columns: vec![
            col(rows, row, -Scalar::new(1), map.clone()),
            col(tensor, &r.k, Scalar::new(b as u64), full.clone()),
            col(tensor, &r.index, -Scalar::new(a as u64), full.clone()),
            col(tensor, &r.low, Scalar::new(a as u64), full.clone()),
            col(tensor, &r.remainder, -Scalar::new(1), full),
        ],
        constant: Scalar::new((a / 2) as u64) + Scalar::new(a as u64) * range::signed(c.cutoff),
    })
}
fn zero(
    b: &Backend,
    c: Config,
    row: &Commitment,
    r: &Roots,
    binding: &[u8],
) -> Result<Evaluation, &'static str> {
    let mut ctx = b.context();
    ctx.append(b"wide-clipped-zero", binding);
    ctx.append(
        b"wide-clipped-config",
        &bincode::serialize(&c).map_err(|_| "wide clipped config")?,
    );
    for root in [
        row,
        &r.index,
        &r.flag,
        &r.k,
        &r.gap,
        &r.low,
        &r.remainder,
        &r.tail,
    ] {
        b.bind_commitment(root, &mut ctx)
            .map_err(|_| "wide clipped root")?;
    }
    Ok(Evaluation {
        point: (0..b.num_variables())
            .map(|_| ctx.challenge(b"wide-clipped-point"))
            .collect(),
        value: Scalar::new(0),
    })
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    map: &AxisMap,
    c: Config,
    row: &Commitment,
    row_data: &ProverData,
    row_w: &limb::Witness,
    row_roots: &limb::Roots,
    row_internal: &limb::Data,
    r: &Roots,
    d: &Data,
    w: &Witness,
    binding: &[u8],
) -> Result<(Proof, Evaluation), &'static str> {
    let _scope = crate::metrics::Scope::new("wide-clipped-rescale");
    let (_, _, _, lowbits) = c.validate()?;
    let bind = scope(c, binding)?;
    let row_cfg = limb::Config {
        limb_bits: c.bound_bits,
        extra: c.extra,
    };
    let rp = limb::prove(
        boundary,
        rows,
        row_cfg,
        row,
        row_data,
        row_roots,
        row_internal,
        row_w,
        &bind,
    )?;
    let kr = bound::Roots {
        value: r.k.clone(),
        gap: r.gap.clone(),
    };
    let kd = bound::Data {
        value: d.k.clone(),
        gap: d.gap.clone(),
    };
    let kp = bound::prove(
        boundary,
        rows,
        tensor,
        map,
        &row_roots.high0,
        &row_roots.high1,
        &row_internal.high0,
        &row_internal.high1,
        &kr,
        &kd,
        &w.k,
        &w.gap,
        &bind,
    )?;
    let low = {
        let _scope = crate::metrics::Scope::new("tail-low");
        if c.range_chunk_bits == 0 {
            RangeProof::Bits(range::prove_bound(
                boundary,
                tensor,
                &r.low,
                d.low.clone(),
                &w.low,
                0,
                lowbits,
                &bind,
            )?)
        } else {
            RangeProof::Chunks(
                range::chunked::prove(
                    boundary,
                    tensor,
                    chunk_config(c, lowbits, false),
                    &r.low,
                    &d.low,
                    &w.low,
                    &range_binding(&bind, b"low")?,
                )?
                .0,
            )
        }
    };
    let (remainder, remainder_bits, bit_width) = {
        let _scope = crate::metrics::Scope::new("remainder");
        if c.range_chunk_bits == 0 {
            let (p, bits) = range::prove_shared_bound(
                boundary,
                tensor,
                &r.remainder,
                d.remainder.clone(),
                &w.remainder,
                0,
                c.shift,
                &bind,
            )?;
            (RangeProof::Bits(p), bits, c.shift)
        } else {
            let cc = chunk_config(c, c.shift, true);
            let (p, bits) = range::chunked::prove(
                boundary,
                tensor,
                cc,
                &r.remainder,
                &d.remainder,
                &w.remainder,
                &range_binding(&bind, b"remainder")?,
            )?;
            (
                RangeProof::Chunks(p),
                bits.ok_or("top bits")?,
                cc.top_width()?,
            )
        }
    };
    let ec = endpoint::Config {
        endpoint: c.cutoff,
        shift: c.shift,
    };
    let ew = endpoint::compute_bits(ec, &w.flag, &w.remainder)?;
    let (er, ed) = endpoint::commit_bits_named(tensor, &ew, &endpoint_source(&bind)?)?;
    let ep = endpoint::prove_bits_with_width(
        boundary,
        tensor,
        ec,
        &r.flag,
        &d.flag,
        &w.flag,
        &r.remainder,
        &d.remainder,
        &remainder_bits,
        bit_width,
        &er,
        &ed,
        &ew,
        &bind,
    )?;
    let tail = affine::prove(
        boundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &tail_statement(c, r)?,
        &[d.tail.clone(), d.k.clone(), d.low.clone()],
    )?;
    let scalars = |v: &[i64]| v.iter().copied().map(range::signed).collect::<Vec<_>>();
    let z = product::prove_virtual(
        boundary,
        tensor,
        &r.index,
        &r.tail,
        &d.index,
        &d.tail,
        &scalars(&w.index),
        &scalars(&w.tail),
        &zero(tensor, c, row, r, &bind)?,
        &bind,
    )?;
    let (source, claim) = affine_broadcast::prove_virtual_column(
        boundary,
        tensor,
        &source_statement(c, rows, tensor, map, row, r)?,
        &[
            row_data.clone(),
            d.k.clone(),
            d.index.clone(),
            d.low.clone(),
            d.remainder.clone(),
        ],
        &bind,
        Scalar::new(1),
    )?;
    Ok((
        Proof {
            row: rp,
            k_bound: kp,
            low,
            remainder,
            endpoint_roots: er,
            endpoint: ep,
            tail,
            zero: z,
            source,
        },
        claim,
    ))
}
#[allow(clippy::too_many_arguments)]
pub fn verify(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    map: &AxisMap,
    c: Config,
    row: &Commitment,
    row_roots: &limb::Roots,
    r: &Roots,
    p: &Proof,
    binding: &[u8],
    receipt: &crate::protocols::lookup::logup_indexed::TaggedReceipt<'_>,
) -> Result<Evaluation, &'static str> {
    let endpoint = usize::try_from(c.cutoff).map_err(|_| "wide clipped cutoff")?;
    if !receipt.matches(tensor, &r.index, &r.flag, endpoint, binding) {
        return Err("wide clipped lookup receipt");
    }
    verify_inner(
        boundary, rows, tensor, map, c, row, row_roots, r, p, binding,
    )
}
#[cfg(feature = "research-test-hooks")]
#[allow(clippy::too_many_arguments)]
pub fn verify_unchecked_for_research(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    map: &AxisMap,
    c: Config,
    row: &Commitment,
    row_roots: &limb::Roots,
    r: &Roots,
    p: &Proof,
    binding: &[u8],
) -> Result<Evaluation, &'static str> {
    verify_inner(
        boundary, rows, tensor, map, c, row, row_roots, r, p, binding,
    )
}
#[allow(clippy::too_many_arguments)]
fn verify_inner(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    map: &AxisMap,
    c: Config,
    row: &Commitment,
    row_roots: &limb::Roots,
    r: &Roots,
    p: &Proof,
    binding: &[u8],
) -> Result<Evaluation, &'static str> {
    let _scope = crate::metrics::Scope::new("wide-clipped-rescale");
    let (_, _, _, lowbits) = c.validate()?;
    let bind = scope(c, binding)?;
    limb::verify(
        boundary,
        rows,
        limb::Config {
            limb_bits: c.bound_bits,
            extra: c.extra,
        },
        row,
        row_roots,
        &p.row,
        &bind,
    )?;
    bound::verify(
        boundary,
        rows,
        tensor,
        map,
        &row_roots.high0,
        &row_roots.high1,
        &bound::Roots {
            value: r.k.clone(),
            gap: r.gap.clone(),
        },
        &p.k_bound,
        &bind,
    )?;
    verify_range(
        boundary, tensor, c, &r.low, lowbits, false, &p.low, &bind, b"low",
    )?;
    verify_range(
        boundary,
        tensor,
        c,
        &r.remainder,
        c.shift,
        true,
        &p.remainder,
        &bind,
        b"remainder",
    )?;
    let (remainder_proof, bit_width) = match &p.remainder {
        RangeProof::Bits(p) => (p, c.shift),
        RangeProof::Chunks(p) => (p.top_bits()?, chunk_config(c, c.shift, true).top_width()?),
    };
    endpoint::verify_bits_with_width(
        boundary,
        tensor,
        endpoint::Config {
            endpoint: c.cutoff,
            shift: c.shift,
        },
        &r.flag,
        &r.remainder,
        remainder_proof,
        bit_width,
        &p.endpoint_roots,
        &p.endpoint,
        &bind,
    )?;
    affine::verify(
        boundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &tail_statement(c, r)?,
        &p.tail,
    )?;
    product::verify_virtual(
        boundary,
        tensor,
        &r.index,
        &r.tail,
        &zero(tensor, c, row, r, &bind)?,
        &bind,
        &p.zero,
    )?;
    affine_broadcast::verify_virtual_column(
        boundary,
        tensor,
        &source_statement(c, rows, tensor, map, row, r)?,
        &p.source,
        &bind,
        Scalar::new(1),
    )
}

pub fn commit_named(
    b: &Backend,
    w: &Witness,
    source: &[u8],
) -> Result<(Roots, Data), &'static str> {
    let columns: Vec<_> = [
        &w.index,
        &w.flag,
        &w.k,
        &w.gap,
        &w.low,
        &w.remainder,
        &w.tail,
    ]
    .into_iter()
    .map(|v| v.iter().copied().map(range::signed).collect())
    .collect();
    let mut views = b
        .commit_ready_named(source, &columns)
        .map_err(|_| "named witness commitment")?
        .into_iter();
    let (index, index_data) = views.next().ok_or("named witness shape")?;
    let (flag, flag_data) = views.next().ok_or("named witness shape")?;
    let (k, k_data) = views.next().ok_or("named witness shape")?;
    let (gap, gap_data) = views.next().ok_or("named witness shape")?;
    let (low, low_data) = views.next().ok_or("named witness shape")?;
    let (remainder, remainder_data) = views.next().ok_or("named witness shape")?;
    let (tail, tail_data) = views.next().ok_or("named witness shape")?;
    Ok((
        Roots {
            index,
            flag,
            k,
            gap,
            low,
            remainder,
            tail,
        },
        Data {
            index: index_data,
            flag: flag_data,
            k: k_data,
            gap: gap_data,
            low: low_data,
            remainder: remainder_data,
            tail: tail_data,
        },
    ))
}

fn endpoint_source(binding: &[u8]) -> Result<Vec<u8>, &'static str> {
    bincode::serialize(&(b"wide-endpoint-witness-v1", binding)).map_err(|_| "endpoint source")
}
pub fn collect_witnesses(
    b: &Backend,
    c: Config,
    w: &Witness,
    source: &[u8],
    binding: &[u8],
) -> Result<(), &'static str> {
    let (_, _, _, lowbits) = c.validate()?;
    let columns: Vec<_> = [
        &w.index,
        &w.flag,
        &w.k,
        &w.gap,
        &w.low,
        &w.remainder,
        &w.tail,
    ]
    .into_iter()
    .map(|v| v.iter().copied().map(range::signed).collect())
    .collect();
    b.register_ready(source, &columns)
        .map_err(|_| "wide preparation")?;
    for (part, v, width) in [
        (2, &w.k, 2),
        (3, &w.gap, 2),
        (4, &w.low, lowbits),
        (5, &w.remainder, c.shift),
    ] {
        if c.range_chunk_bits != 0 && part >= 4 {
            range::chunked::register(
                b,
                chunk_config(c, width, part == 5),
                v,
                &range_binding(
                    &scope(c, binding)?,
                    if part == 4 { b"low" } else { b"remainder" },
                )?,
            )?;
        } else {
            range::register_prepared_bits(b, source, part, v, 0, width)?;
        }
    }
    let ec = endpoint::Config {
        endpoint: c.cutoff,
        shift: c.shift,
    };
    let ew = endpoint::compute_bits(ec, &w.flag, &w.remainder)?;
    let columns: Vec<_> = [&ew.high, &ew.low, &ew.both]
        .into_iter()
        .map(|v| v.iter().copied().map(range::signed).collect())
        .collect();
    b.register_ready(&endpoint_source(&scope(c, binding)?)?, &columns)
        .map_err(|_| "endpoint preparation")
}

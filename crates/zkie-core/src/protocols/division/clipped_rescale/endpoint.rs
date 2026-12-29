//! Endpoint guard reusing an authenticated remainder bit plane.
//! Caller authenticates the endpoint flag, remainder root and remainder range.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{
    arithmetic::{affine, pointwise_product as product},
    opening::OpeningBoundary,
    range,
};
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub endpoint: i64,
    pub shift: u8,
}
impl Config {
    fn validate(self) -> Result<u8, &'static str> {
        if self.endpoint <= 0 || self.shift == 0 || self.shift > 61 {
            return Err("endpoint configuration");
        }
        let bits = (64 - self.endpoint.unsigned_abs().leading_zeros()) as u8;
        if bits > 30 {
            return Err("endpoint width");
        }
        range::checked_bounds(0, bits)?;
        range::checked_bounds(0, self.shift)?;
        Ok(bits)
    }
}
fn scope(c: Config, binding: &[u8]) -> Result<Vec<u8>, &'static str> {
    c.validate()?;
    if binding.is_empty() {
        return Err("endpoint binding");
    }
    let mut out = binding.to_vec();
    out.extend_from_slice(b"zkie-endpoint-guard-v1");
    out.extend_from_slice(&bincode::serialize(&c).map_err(|_| "endpoint config")?);
    Ok(out)
}
/// Endpoint guard reusing the already authenticated most-significant
/// remainder bit. The caller must verify both the remainder range proof and
/// the tagged Lookup binding `flag` to the endpoint before accepting this.
pub struct BitWitness {
    pub high: Vec<i64>,
    pub low: Vec<i64>,
    pub both: Vec<i64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct BitRoots {
    pub high: Commitment,
    pub low: Commitment,
    pub both: Commitment,
}
pub struct BitData {
    pub high: ProverData,
    pub low: ProverData,
    pub both: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct BitGuard {
    slice: crate::protocols::tensor::projection::Proof,
    split: affine::Proof,
    both: product::Proof,
    zero: product::VirtualProof,
}
pub fn compute_bits(
    c: Config,
    flags: &[i64],
    remainder: &[i64],
) -> Result<BitWitness, &'static str> {
    c.validate()?;
    if flags.len() != remainder.len() {
        return Err("endpoint bit shape");
    }
    let h = 1i64 << (c.shift - 1);
    let a = 1i64 << c.shift;
    let mut w = BitWitness {
        high: vec![],
        low: vec![],
        both: vec![],
    };
    for (&flag, &r) in flags.iter().zip(remainder) {
        if !(0..=1).contains(&flag) || !(0..a).contains(&r) {
            return Err("endpoint bit input");
        }
        let hi = r / h;
        let lo = r % h;
        if flag * hi * lo != 0 {
            return Err("endpoint bit remainder");
        }
        w.high.push(hi);
        w.low.push(lo);
        w.both.push(flag * hi);
    }
    Ok(w)
}
pub fn commit_bits(b: &Backend, w: &BitWitness) -> Result<(BitRoots, BitData), &'static str> {
    let n = 1usize
        .checked_shl(b.num_variables() as u32)
        .ok_or("endpoint bit shape")?;
    let commit = |v: &[i64]| {
        if v.len() != n {
            return Err("endpoint bit shape");
        }
        b.commit(
            &v.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .map_err(|_| "endpoint bit commit")
    };
    let (high, hd) = commit(&w.high)?;
    let (low, ld) = commit(&w.low)?;
    let (both, bd) = commit(&w.both)?;
    Ok((
        BitRoots { high, low, both },
        BitData {
            high: hd,
            low: ld,
            both: bd,
        },
    ))
}
fn bit_split(c: Config, remainder: &Commitment, r: &BitRoots) -> affine::Statement {
    affine::Statement {
        roots: vec![remainder.clone(), r.high.clone(), r.low.clone()],
        coefficients: vec![
            Scalar::new(1),
            -Scalar::new(1u64 << (c.shift - 1)),
            -Scalar::new(1),
        ],
        constant: Scalar::new(0),
    }
}
fn bit_zero(
    b: &Backend,
    c: Config,
    flag: &Commitment,
    remainder: &Commitment,
    r: &BitRoots,
    binding: &[u8],
) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
    use crate::Transcript;
    let mut ctx = b.context();
    ctx.append(b"endpoint-bit-guard-v1", binding);
    ctx.append(
        b"endpoint-bit-config",
        &bincode::serialize(&c).map_err(|_| "endpoint bit config")?,
    );
    for root in [flag, remainder, &r.high, &r.low, &r.both] {
        b.bind_commitment(root, &mut ctx)
            .map_err(|_| "endpoint bit root")?;
    }
    Ok(crate::protocols::multipoint::Evaluation {
        point: (0..b.num_variables())
            .map(|_| ctx.challenge(b"endpoint-bit-point"))
            .collect(),
        value: Scalar::new(0),
    })
}
#[allow(clippy::too_many_arguments)]
pub fn prove_bits_with_width(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    flag: &Commitment,
    flag_data: &ProverData,
    flags: &[i64],
    remainder: &Commitment,
    remainder_data: &ProverData,
    remainder_bits: &range::SharedBitWitness,
    bit_width: u8,
    r: &BitRoots,
    d: &BitData,
    w: &BitWitness,
    binding: &[u8],
) -> Result<BitGuard, &'static str> {
    c.validate()?;
    if bit_width == 0 || bit_width > c.shift {
        return Err("endpoint bit width");
    }
    let bind = scope(c, binding)?;
    let slice = range::bit_slice::prove(
        boundary,
        b,
        remainder_bits,
        bit_width,
        (bit_width - 1) as usize,
        &r.high,
        &d.high,
        &bind,
    )?;
    let split = affine::prove(
        boundary,
        affine::Version::Variables(b.num_variables()),
        b,
        &bit_split(c, remainder, r),
        &[remainder_data.clone(), d.high.clone(), d.low.clone()],
    )?;
    let scalars = |v: &[i64]| v.iter().copied().map(range::signed).collect::<Vec<_>>();
    let both = product::prove(
        boundary,
        product::Version::Variables(b.num_variables()),
        b,
        &product::Roots {
            left: flag.clone(),
            right: r.high.clone(),
            output: r.both.clone(),
        },
        &product::Data {
            left: flag_data.clone(),
            right: d.high.clone(),
            output: d.both.clone(),
        },
        &scalars(flags),
        &scalars(&w.high),
    )?;
    let zero = product::prove_virtual(
        boundary,
        b,
        &r.both,
        &r.low,
        &d.both,
        &d.low,
        &scalars(&w.both),
        &scalars(&w.low),
        &bit_zero(b, c, flag, remainder, r, &bind)?,
        &bind,
    )?;
    Ok(BitGuard {
        slice,
        split,
        both,
        zero,
    })
}
#[allow(clippy::too_many_arguments)]
pub fn verify_bits_with_width(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    flag: &Commitment,
    remainder: &Commitment,
    remainder_proof: &range::Proof,
    bit_width: u8,
    r: &BitRoots,
    p: &BitGuard,
    binding: &[u8],
) -> Result<(), &'static str> {
    c.validate()?;
    if bit_width == 0 || bit_width > c.shift {
        return Err("endpoint bit width");
    }
    let bind = scope(c, binding)?;
    range::bit_slice::verify(
        boundary,
        b,
        remainder_proof.bit_roots(),
        bit_width,
        (bit_width - 1) as usize,
        &r.high,
        &bind,
        &p.slice,
    )?;
    affine::verify(
        boundary,
        affine::Version::Variables(b.num_variables()),
        b,
        &bit_split(c, remainder, r),
        &p.split,
    )?;
    product::verify(
        boundary,
        product::Version::Variables(b.num_variables()),
        b,
        &product::Roots {
            left: flag.clone(),
            right: r.high.clone(),
            output: r.both.clone(),
        },
        &p.both,
    )?;
    product::verify_virtual(
        boundary,
        b,
        &r.both,
        &r.low,
        &bit_zero(b, c, flag, remainder, r, &bind)?,
        &bind,
        &p.zero,
    )
}

pub fn commit_bits_named(
    b: &Backend,
    w: &BitWitness,
    source: &[u8],
) -> Result<(BitRoots, BitData), &'static str> {
    let columns: Vec<_> = [&w.high, &w.low, &w.both]
        .into_iter()
        .map(|v| v.iter().copied().map(range::signed).collect())
        .collect();
    let mut views = b
        .commit_ready_named(source, &columns)
        .map_err(|_| "named witness commitment")?
        .into_iter();
    let (high, high_data) = views.next().ok_or("named witness shape")?;
    let (low, low_data) = views.next().ok_or("named witness shape")?;
    let (both, both_data) = views.next().ok_or("named witness shape")?;
    Ok((
        BitRoots { high, low, both },
        BitData {
            high: high_data,
            low: low_data,
            both: both_data,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn prove_bits(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    flag: &Commitment,
    flag_data: &ProverData,
    flags: &[i64],
    remainder: &Commitment,
    remainder_data: &ProverData,
    remainder_bits: &range::SharedBitWitness,
    r: &BitRoots,
    d: &BitData,
    w: &BitWitness,
    binding: &[u8],
) -> Result<BitGuard, &'static str> {
    prove_bits_with_width(
        boundary,
        b,
        c,
        flag,
        flag_data,
        flags,
        remainder,
        remainder_data,
        remainder_bits,
        c.shift,
        r,
        d,
        w,
        binding,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn verify_bits(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    flag: &Commitment,
    remainder: &Commitment,
    remainder_proof: &range::Proof,
    r: &BitRoots,
    p: &BitGuard,
    binding: &[u8],
) -> Result<(), &'static str> {
    verify_bits_with_width(
        boundary,
        b,
        c,
        flag,
        remainder,
        remainder_proof,
        c.shift,
        r,
        p,
        binding,
    )
}

//! Signed bounded value with a native-domain high/low limb decomposition.
//! The caller authenticates `source`, closes its graph claim and binds config.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{
    arithmetic::{affine, pointwise_product as product},
    multipoint::Evaluation,
    opening::OpeningBoundary,
    range,
};
use crate::Transcript;

/// The represented integer belongs to [-2^limb_bits, 2^limb_bits+extra].
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub limb_bits: u8,
    pub extra: i64,
}
impl Config {
    fn validate(self) -> Result<(i64, u8), &'static str> {
        if !(1..=62).contains(&self.limb_bits) || self.extra < 0 {
            return Err("bounded limb configuration");
        }
        let b = 1_i64 << self.limb_bits;
        let center = ((1_i128 << 64) - (1_i128 << 32)) / 2;
        if self.extra >= b || i128::from(b) + i128::from(self.extra) > center {
            return Err("bounded limb capacity");
        }
        let bits = (64 - self.extra.unsigned_abs().leading_zeros()) as u8;
        range::checked_bounds(0, self.limb_bits)?;
        range::checked_bounds(0, bits.max(1))?;
        Ok((b, bits.max(1)))
    }
}
#[derive(Clone)]
pub struct Witness {
    pub low: Vec<i64>,
    pub high0: Vec<i64>,
    pub high1: Vec<i64>,
    pub slack: Vec<i64>,
    pub sum: Vec<i64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub low: Commitment,
    pub high0: Commitment,
    pub high1: Commitment,
    pub slack: Commitment,
    pub sum: Commitment,
}
pub struct Data {
    pub low: ProverData,
    pub high0: ProverData,
    pub high1: ProverData,
    pub slack: ProverData,
    pub sum: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: Vec<range::Proof>,
    representation: affine::Proof,
    sum: affine::Proof,
    exclusive: product::VirtualProof,
    conditional: product::VirtualProof,
}

pub fn compute(config: Config, source: &[i64]) -> Result<Witness, &'static str> {
    let (b, _) = config.validate()?;
    let mut w = Witness {
        low: vec![],
        high0: vec![],
        high1: vec![],
        slack: vec![],
        sum: vec![],
    };
    for &x in source {
        if x < -b || i128::from(x) > i128::from(b) + i128::from(config.extra) {
            return Err("bounded limb input");
        }
        let u = i128::from(x) + i128::from(b);
        let j = u / i128::from(b);
        let low = (u % i128::from(b)) as i64;
        let hi = i64::from(j == 2);
        let lo = i64::from(j == 1);
        let slack = if hi == 1 { config.extra - low } else { 0 };
        let sum = low.checked_add(slack).ok_or("bounded limb overflow")?;
        w.low.push(low);
        w.high0.push(lo);
        w.high1.push(hi);
        w.slack.push(slack);
        w.sum.push(sum);
    }
    Ok(w)
}
pub fn commit(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let n = 1usize
        .checked_shl(b.num_variables() as u32)
        .ok_or("bounded limb shape")?;
    let commit = |v: &[i64]| {
        if v.len() != n {
            return Err("bounded limb shape");
        }
        b.commit(
            &v.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .map_err(|_| "bounded limb commit")
    };
    let (low, ld) = commit(&w.low)?;
    let (high0, h0d) = commit(&w.high0)?;
    let (high1, h1d) = commit(&w.high1)?;
    let (slack, sd) = commit(&w.slack)?;
    let (sum, td) = commit(&w.sum)?;
    Ok((
        Roots {
            low,
            high0,
            high1,
            slack,
            sum,
        },
        Data {
            low: ld,
            high0: h0d,
            high1: h1d,
            slack: sd,
            sum: td,
        },
    ))
}
fn binding(config: Config, input: &[u8]) -> Result<Vec<u8>, &'static str> {
    config.validate()?;
    if input.is_empty() {
        return Err("bounded limb binding");
    }
    let mut out = input.to_vec();
    out.extend_from_slice(b"zkie-bounded-signed-limb-v1");
    out.extend_from_slice(&bincode::serialize(&config).map_err(|_| "bounded limb config")?);
    Ok(out)
}
fn zero(
    b: &Backend,
    source: &Commitment,
    r: &Roots,
    binding: &[u8],
    label: &'static [u8],
) -> Result<Evaluation, &'static str> {
    let mut ctx = b.context();
    ctx.append(b"bounded-signed-limb", binding);
    ctx.append(b"product-label", label);
    for root in [source, &r.low, &r.high0, &r.high1, &r.slack, &r.sum] {
        b.bind_commitment(root, &mut ctx)
            .map_err(|_| "bounded limb root")?;
    }
    Ok(Evaluation {
        point: (0..b.num_variables())
            .map(|_| ctx.challenge(b"bounded-limb-point"))
            .collect(),
        value: Scalar::new(0),
    })
}
fn repr(config: Config, source: &Commitment, r: &Roots) -> affine::Statement {
    let b = Scalar::new(1u64 << config.limb_bits);
    affine::Statement {
        roots: vec![
            source.clone(),
            r.low.clone(),
            r.high0.clone(),
            r.high1.clone(),
        ],
        coefficients: vec![Scalar::new(1), -Scalar::new(1), -b, -b * Scalar::new(2)],
        constant: b,
    }
}
fn sum(r: &Roots) -> affine::Statement {
    affine::Statement {
        roots: vec![r.sum.clone(), r.low.clone(), r.slack.clone()],
        coefficients: vec![Scalar::new(1), -Scalar::new(1), -Scalar::new(1)],
        constant: Scalar::new(0),
    }
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    source: &Commitment,
    source_data: &ProverData,
    r: &Roots,
    d: &Data,
    w: &Witness,
    request: &[u8],
) -> Result<Proof, &'static str> {
    let (_, sb) = config.validate()?;
    let bind = binding(config, request)?;
    let version = affine::Version::Variables(b.num_variables());
    let mut ranges = Vec::new();
    for (i, (root, data, values, width)) in [
        (&r.low, &d.low, &w.low, config.limb_bits),
        (&r.high0, &d.high0, &w.high0, 1),
        (&r.high1, &d.high1, &w.high1, 1),
        (&r.slack, &d.slack, &w.slack, sb),
    ]
    .into_iter()
    .enumerate()
    {
        let _scope =
            crate::metrics::Scope::new(["row-low", "row-high0", "row-high1", "row-slack"][i]);
        ranges.push(range::prove_bound(
            boundary,
            b,
            root,
            data.clone(),
            values,
            0,
            width,
            &bind,
        )?);
    }
    let representation = affine::prove(
        boundary,
        version,
        b,
        &repr(config, source, r),
        &[
            source_data.clone(),
            d.low.clone(),
            d.high0.clone(),
            d.high1.clone(),
        ],
    )?;
    let sum = affine::prove(
        boundary,
        affine::Version::Variables(b.num_variables()),
        b,
        &sum(r),
        &[d.sum.clone(), d.low.clone(), d.slack.clone()],
    )?;
    let bits = |v: &[i64]| v.iter().copied().map(range::signed).collect::<Vec<_>>();
    let exclusive = product::prove_virtual(
        boundary,
        b,
        &r.high0,
        &r.high1,
        &d.high0,
        &d.high1,
        &bits(&w.high0),
        &bits(&w.high1),
        &zero(b, source, r, &bind, b"exclusive")?,
        &bind,
    )?;
    let conditional = product::prove_virtual_right_offset(
        boundary,
        b,
        &r.high1,
        &r.sum,
        &d.high1,
        &d.sum,
        &bits(&w.high1),
        &bits(&w.sum),
        -range::signed(config.extra),
        &zero(b, source, r, &bind, b"conditional")?,
        &bind,
    )?;
    Ok(Proof {
        ranges,
        representation,
        sum,
        exclusive,
        conditional,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    source: &Commitment,
    r: &Roots,
    p: &Proof,
    request: &[u8],
) -> Result<(), &'static str> {
    let (_, sb) = config.validate()?;
    let bind = binding(config, request)?;
    if p.ranges.len() != 4 {
        return Err("bounded limb range count");
    }
    for (i, ((root, width), proof)) in [
        (&r.low, config.limb_bits),
        (&r.high0, 1),
        (&r.high1, 1),
        (&r.slack, sb),
    ]
    .into_iter()
    .zip(&p.ranges)
    .enumerate()
    {
        let _scope =
            crate::metrics::Scope::new(["row-low", "row-high0", "row-high1", "row-slack"][i]);
        range::verify_bound(boundary, b, root, 0, width, proof, &bind)?;
    }
    affine::verify(
        boundary,
        affine::Version::Variables(b.num_variables()),
        b,
        &repr(config, source, r),
        &p.representation,
    )?;
    affine::verify(
        boundary,
        affine::Version::Variables(b.num_variables()),
        b,
        &sum(r),
        &p.sum,
    )?;
    product::verify_virtual(
        boundary,
        b,
        &r.high0,
        &r.high1,
        &zero(b, source, r, &bind, b"exclusive")?,
        &bind,
        &p.exclusive,
    )?;
    product::verify_virtual_right_offset(
        boundary,
        b,
        &r.high1,
        &r.sum,
        -range::signed(config.extra),
        &zero(b, source, r, &bind, b"conditional")?,
        &bind,
        &p.conditional,
    )
}

pub fn commit_named(
    b: &Backend,
    w: &Witness,
    source: &[u8],
) -> Result<(Roots, Data), &'static str> {
    let columns: Vec<_> = [&w.low, &w.high0, &w.high1, &w.slack, &w.sum]
        .into_iter()
        .map(|v| v.iter().copied().map(range::signed).collect())
        .collect();
    let mut views = b
        .commit_ready_named(source, &columns)
        .map_err(|_| "named witness commitment")?
        .into_iter();
    let (low, low_data) = views.next().ok_or("named witness shape")?;
    let (high0, high0_data) = views.next().ok_or("named witness shape")?;
    let (high1, high1_data) = views.next().ok_or("named witness shape")?;
    let (slack, slack_data) = views.next().ok_or("named witness shape")?;
    let (sum, sum_data) = views.next().ok_or("named witness shape")?;
    Ok((
        Roots {
            low,
            high0,
            high1,
            slack,
            sum,
        },
        Data {
            low: low_data,
            high0: high0_data,
            high1: high1_data,
            slack: slack_data,
            sum: sum_data,
        },
    ))
}

pub fn collect_witnesses(
    b: &Backend,
    c: Config,
    w: &Witness,
    source: &[u8],
) -> Result<(), &'static str> {
    let (_, sb) = c.validate()?;
    let columns: Vec<_> = [&w.low, &w.high0, &w.high1, &w.slack, &w.sum]
        .into_iter()
        .map(|v| v.iter().copied().map(range::signed).collect())
        .collect();
    b.register_ready(source, &columns)
        .map_err(|_| "row limb preparation")?;
    for (part, v, width) in [
        (0, &w.low, c.limb_bits),
        (1, &w.high0, 1),
        (2, &w.high1, 1),
        (3, &w.slack, sb),
    ] {
        range::register_prepared_bits(b, source, part, v, 0, width)?;
    }
    Ok(())
}

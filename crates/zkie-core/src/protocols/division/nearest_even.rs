//! Configurable signed nearest-even power-of-two conversion.
//! The numerator is virtual and its returned claim must be closed by the caller.
//! Reuses affine, product and range protocols; no independent numerator commitment.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{
    arithmetic::affine as linear, arithmetic::pointwise_product as product,
    opening::OpeningBoundary, range,
};
const Z: usize = 0;
const K: usize = 1;
const R: usize = 2;
const H: usize = 3;
const P: usize = 4;
const AP: usize = 5;
const AM: usize = 6;
const FP: usize = 7;
const FM: usize = 8;
const COUNT: usize = 9;
/// Input and rounded-output columns for graph binding.
pub const INPUT: usize = Z;
pub const ROUNDED: usize = K;
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct Config {
    pub shift: u8,
    pub input_bits: u8,
}
impl Config {
    pub fn validate(self) -> Result<(), &'static str> {
        if self.shift == 0 || self.shift >= self.input_bits || self.input_bits > 59 {
            return Err("nearest-even configuration");
        }
        Ok(())
    }
}
fn parameters(config: Config) -> Result<(i64, i64, Vec<(usize, i64, u8)>), &'static str> {
    config.validate()?;
    let shift = config.shift;
    let qbits = config.input_bits - shift + 2;
    let scale = 1i64 << shift;
    let half = scale / 2;
    Ok((
        scale,
        half,
        vec![
            (K, -(1i64 << (qbits - 1)), qbits),
            (H, -(1i64 << (qbits - 2)), qbits - 1),
            (R, -half, shift + 1),
            (R, -(3 * half - 1), shift + 1),
            (P, 0, 1),
            (FP, 0, shift),
            (FM, 0, shift),
        ],
    ))
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub columns: Vec<Commitment>,
}
pub struct Data {
    pub columns: Vec<ProverData>,
}
pub struct Witness {
    pub columns: Vec<Vec<i64>>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: Vec<range::Proof>,
    numerator: crate::protocols::arithmetic::affine_broadcast::Proof,
    linear: Vec<linear::Proof>,
    product: Vec<product::Proof>,
}
fn signed(v: i64) -> Scalar {
    if v >= 0 {
        Scalar::new(v as u64)
    } else {
        Scalar::new(0) - Scalar::new(v.unsigned_abs())
    }
}
fn rne(z: i64, scale: i64, half: i64) -> (i64, i64) {
    let q = z.div_euclid(scale);
    let rem = z.rem_euclid(scale);
    let k = if rem > half || (rem == half && q.rem_euclid(2) != 0) {
        q + 1
    } else {
        q
    };
    (k, z - scale * k)
}
/// Generate signed nearest-even witness columns from the frozen configuration.
pub fn compute(z: &[i64], config: Config) -> Result<Witness, &'static str> {
    let (scale, half, _) = parameters(config)?;
    if !z.len().is_power_of_two() {
        return Err("shape");
    }
    let mut cols = vec![Vec::with_capacity(z.len()); COUNT];
    for &v in z {
        if v.unsigned_abs() >= (1u64 << config.input_bits) {
            return Err("input range");
        }
        let (k, r) = rne(v, scale, half);
        if k.unsigned_abs() > (1u64 << (config.input_bits - config.shift)) {
            return Err("index range");
        }
        let h = k.div_euclid(2);
        let p = k.rem_euclid(2);
        let limit = half - 1;
        let vals = [
            v,
            k,
            r,
            h,
            p,
            limit + r,
            limit - r,
            p * (limit + r),
            p * (limit - r),
        ];
        for (out, x) in cols.iter_mut().zip(vals) {
            out.push(x);
        }
    }
    Ok(Witness { columns: cols })
}
pub fn commit_witness(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let _scope = crate::metrics::Scope::new("rne");
    if w.columns.len() != COUNT
        || w.columns
            .iter()
            .any(|x| x.len() != (1usize << b.num_variables()))
    {
        return Err("shape");
    }
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for column in &w.columns[1..] {
        let scalars: Vec<_> = column.iter().map(|x| signed(*x)).collect();
        let (r, d) = b.commit(&scalars, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        data.push(d);
    }
    roots.insert(0, roots[0].clone());
    data.insert(0, data[0].clone());
    Ok((Roots { columns: roots }, Data { columns: data }))
}
fn affine(roots: &Roots, which: &[(usize, i64)], constant: i64) -> linear::Statement {
    linear::Statement {
        roots: which
            .iter()
            .map(|(i, _)| roots.columns[*i].clone())
            .collect(),
        coefficients: which.iter().map(|(_, c)| signed(*c)).collect(),
        constant: signed(constant),
    }
}
fn forms(scale: i64, half: i64) -> Vec<(Vec<(usize, i64)>, i64)> {
    vec![
        (vec![(Z, 1), (K, -scale), (R, -1)], 0),
        (vec![(K, 1), (H, -2), (P, -1)], 0),
        (vec![(AP, 1), (R, -1)], -(half - 1)),
        (vec![(AM, 1), (R, 1)], -(half - 1)),
    ]
}
fn product_roots(roots: &Roots, a: usize, b: usize, c: usize) -> product::Roots {
    product::Roots {
        left: roots.columns[a].clone(),
        right: roots.columns[b].clone(),
        output: roots.columns[c].clone(),
    }
}
fn product_data(data: &Data, a: usize, b: usize, c: usize) -> product::Data {
    product::Data {
        left: data.columns[a].clone(),
        right: data.columns[b].clone(),
        output: data.columns[c].clone(),
    }
}
pub fn prove_with_rounded_bits(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    roots: &Roots,
    data: &Data,
    w: &Witness,
    config: Config,
    binding: &[u8],
) -> Result<
    (
        Proof,
        crate::protocols::multipoint::Evaluation,
        range::SharedBitWitness,
    ),
    &'static str,
> {
    let _scope = crate::metrics::Scope::new("rne");
    let (scale, half, rangespec) = parameters(config)?;
    if roots.columns.len() != COUNT
        || data.columns.len() != COUNT
        || w.columns.len() != COUNT
        || w.columns
            .iter()
            .any(|v| v.len() != (1usize << b.num_variables()))
    {
        return Err("shape");
    }
    // Fail early for malformed local witness; the verifier still checks all ranges.
    for &(i, min, width) in &rangespec {
        let low = i128::from(min);
        let high = low + (1i128 << width);
        if w.columns[i]
            .iter()
            .any(|&v| i128::from(v) < low || i128::from(v) >= high)
        {
            return Err("range");
        }
    }
    let mut ranges = Vec::new();
    let (first, shared) = range::prove_shared_bound(
        boundary,
        b,
        &roots.columns[K],
        data.columns[K].clone(),
        &w.columns[K],
        rangespec[0].1,
        rangespec[0].2,
        &scope(binding, config)?,
    )?;
    ranges.push(first);
    for &(i, min, width) in rangespec.iter().skip(1) {
        ranges.push(range::prove(
            boundary,
            b,
            &roots.columns[i],
            data.columns[i].clone(),
            &w.columns[i],
            min,
            width,
        )?);
    }
    let mut linears = Vec::new();
    for (form, constant) in forms(scale, half).into_iter().skip(1) {
        let s = affine(roots, &form, constant);
        let d: Vec<_> = form.iter().map(|(i, _)| data.columns[*i].clone()).collect();
        linears.push(linear::prove(
            boundary,
            linear::Version::Variables(b.num_variables()),
            b,
            &s,
            &d,
        )?);
    }
    let mut products = Vec::new();
    for (a, c, out) in [(P, AP, FP), (P, AM, FM)] {
        let av: Vec<_> = w.columns[a].iter().map(|x| signed(*x)).collect();
        let cv: Vec<_> = w.columns[c].iter().map(|x| signed(*x)).collect();
        products.push(product::prove(
            boundary,
            product::Version::Variables(b.num_variables()),
            b,
            &product_roots(roots, a, c, out),
            &product_data(data, a, c, out),
            &av,
            &cv,
        )?);
    }
    let statement = numerator_statement(b, roots, scale)?;
    let scope = scope(binding, config)?;
    let (numerator, claim) = crate::protocols::arithmetic::affine_broadcast::prove_virtual_column(
        boundary,
        b,
        &statement,
        &[data.columns[K].clone(), data.columns[R].clone()],
        &scope,
        signed(-1),
    )?;
    Ok((
        Proof {
            ranges,
            numerator,
            linear: linears,
            product: products,
        },
        claim,
        shared,
    ))
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    roots: &Roots,
    config: Config,
    p: &Proof,
    binding: &[u8],
) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
    let _scope = crate::metrics::Scope::new("rne");
    let (scale, half, rangespec) = parameters(config)?;
    if roots.columns.len() != COUNT
        || roots.columns[0] != roots.columns[K]
        || p.ranges.len() != rangespec.len()
        || p.linear.len() != 3
        || p.product.len() != 2
    {
        return Err("shape");
    }
    range::verify_bound(
        boundary,
        b,
        &roots.columns[K],
        rangespec[0].1,
        rangespec[0].2,
        &p.ranges[0],
        &scope(binding, config)?,
    )?;
    for ((i, min, width), proof) in rangespec.into_iter().skip(1).zip(p.ranges.iter().skip(1)) {
        range::verify(boundary, b, &roots.columns[i], min, width, proof)?;
    }
    for ((form, constant), proof) in forms(scale, half).into_iter().skip(1).zip(&p.linear) {
        linear::verify(
            boundary,
            linear::Version::Variables(b.num_variables()),
            b,
            &affine(roots, &form, constant),
            proof,
        )?;
    }
    for ((a, c, out), proof) in [(P, AP, FP), (P, AM, FM)].into_iter().zip(&p.product) {
        product::verify(
            boundary,
            product::Version::Variables(b.num_variables()),
            b,
            &product_roots(roots, a, c, out),
            proof,
        )?;
    }
    crate::protocols::arithmetic::affine_broadcast::verify_virtual_column(
        boundary,
        b,
        &numerator_statement(b, roots, scale)?,
        &p.numerator,
        &scope(binding, config)?,
        signed(-1),
    )
}

fn scope(binding: &[u8], config: Config) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("nearest-even binding");
    }
    let mut b = binding.to_vec();
    b.extend_from_slice(b"nearest-even-virtual-shared-v2");
    b.extend_from_slice(&[config.shift, config.input_bits]);
    Ok(b)
}
fn numerator_statement<'a>(
    b: &'a Backend,
    r: &'a Roots,
    scale: i64,
) -> Result<crate::protocols::arithmetic::affine_broadcast::Statement<'a>, &'static str> {
    use crate::protocols::{
        arithmetic::affine_broadcast::{Column, Statement},
        opening::OpeningRole,
        tensor::axis_map::AxisMap,
    };
    Ok(Statement {
        columns: vec![(K, scale), (R, 1)]
            .into_iter()
            .map(|(i, c)| {
                Ok(Column {
                    backend: b,
                    root: &r.columns[i],
                    coefficient: signed(c),
                    role: OpeningRole::Dynamic,
                    map: AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?,
                    zero_axes: vec![],
                })
            })
            .collect::<Result<_, &'static str>>()?,
        constant: signed(0),
    })
}

/// Offset encoding minimum is -2^(width-1); top bit is one exactly for q>=0.
pub fn rounded_width(config: Config) -> Result<u8, &'static str> {
    config.validate()?;
    Ok(config.input_bits - config.shift + 2)
}
/// Authenticated only after verify succeeds.
pub fn rounded_bit_roots(proof: &Proof) -> &[Commitment] {
    proof.ranges[0].bit_roots()
}

pub mod virtual_output;

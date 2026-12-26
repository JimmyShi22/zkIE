//! Experimental nonpositive Q51 nearest-even division relation.
//! Caller must connect all roots, bind configuration and prove upstream bounds.
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{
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
fn parameters(shift: u8) -> Result<(i64, i64, Vec<(usize, i64, u8)>), &'static str> {
    if !(37..=41).contains(&shift) {
        return Err("shift");
    }
    let f = 51 - shift;
    let scale = 1i64 << shift;
    let half = scale / 2;
    let zmin = -((1i64 << 61) + (1i64 << 55));
    let kmin = -((1i64 << (f + 10)) + (1i64 << (f + 4)) + 1);
    let hmin = kmin.div_euclid(2);
    let ranges = vec![
        (Z, zmin, 62),
        (Z, -((1i64 << 62) - 1), 62),
        (K, kmin, f + 11),
        (K, -((1i64 << (f + 11)) - 1), f + 11),
        (H, hmin, f + 10),
        (R, -half, shift + 1),
        (R, -(3 * half - 1), shift + 1),
        (P, 0, 1),
        (FP, 0, shift),
        (FM, 0, shift),
    ];
    Ok((scale, half, ranges))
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
/// Generates all non-challenge witness columns from non-positive Z.
pub fn compute(z: &[i64], shift: u8) -> Result<Witness, &'static str> {
    let (scale, half, _) = parameters(shift)?;
    if !z.len().is_power_of_two() {
        return Err("shape");
    }
    let mut cols = vec![Vec::with_capacity(z.len()); COUNT];
    for &v in z {
        if v < -((1i64 << 61) + (1i64 << 55)) || v > 0 {
            return Err("input range");
        }
        let (k, r) = rne(v, scale, half);
        if k > 0 {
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
    let _scope = zkie_core::metrics::Scope::new("rne");
    if w.columns.len() != COUNT
        || w.columns
            .iter()
            .any(|x| x.len() != (1usize << b.num_variables()))
    {
        return Err("shape");
    }
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for column in &w.columns {
        let scalars: Vec<_> = column.iter().map(|x| signed(*x)).collect();
        let (r, d) = b.commit(&scalars, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        data.push(d);
    }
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
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    roots: &Roots,
    data: &Data,
    w: &Witness,
    shift: u8,
) -> Result<Proof, &'static str> {
    let _scope = zkie_core::metrics::Scope::new("rne");
    let (scale, half, rangespec) = parameters(shift)?;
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
    for &(i, min, width) in &rangespec {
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
    for (form, constant) in forms(scale, half) {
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
    Ok(Proof {
        ranges,
        linear: linears,
        product: products,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    roots: &Roots,
    shift: u8,
    p: &Proof,
) -> Result<(), &'static str> {
    let _scope = zkie_core::metrics::Scope::new("rne");
    let (scale, half, rangespec) = parameters(shift)?;
    if roots.columns.len() != COUNT
        || p.ranges.len() != rangespec.len()
        || p.linear.len() != 4
        || p.product.len() != 2
    {
        return Err("shape");
    }
    for ((i, min, width), proof) in rangespec.into_iter().zip(&p.ranges) {
        range::verify(boundary, b, &roots.columns[i], min, width, proof)?;
    }
    for ((form, constant), proof) in forms(scale, half).into_iter().zip(&p.linear) {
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
    Ok(())
}

//! 256-item 22-bit integer normalization research proof. No mask support.
//! Unaudited; not an end-to-end Model or production security claim.
use crate::{
    node::data_node::affine_adapter as linear, node::data_node::product_adapter as product,
    node::data_node::range_adapter as range,
};
use crate::{
    node::data_node::{whir_open, whir_verify},
    DataKind,
};
use zkie_core::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use zkie_core::{protocols::sumcheck::sumcheck, Transcript};
const T: usize = 0;
const Y: usize = 1;
const U: usize = 2;
const H: usize = 3;
const P: usize = 4;
const DP: usize = 5;
const DM: usize = 6;
const AP: usize = 7;
const AM: usize = 8;
const FP: usize = 9;
const FM: usize = 10;
const DT: usize = 11;
const DY: usize = 12;
const COUNT: usize = 13;
const ONE: i64 = 1 << 22;
const RANGES: [(usize, i64, u8); 11] = [
    (T, 0, 23),
    (DT, 0, 23),
    (Y, 0, 23),
    (DY, 0, 23),
    (U, -(1i64 << 30), 31),
    (H, 0, 22),
    (P, 0, 1),
    (DP, 0, 32),
    (DM, 0, 32),
    (FP, 0, 32),
    (FM, 0, 32),
];
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
pub struct Statement {
    pub t: Commitment,
    pub y: Commitment,
}
pub struct Data {
    pub t: ProverData,
    pub y: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    a: i64,
    roots: Vec<Commitment>,
    sum: sumcheck::Proof<Scalar>,
    sum_value: Scalar,
    sum_open: Opening,
    ranges: Vec<range::Proof>,
    linear: Vec<linear::Proof>,
    products: Vec<product::Proof>,
}
pub fn compute(t: &[u64]) -> Result<(i64, Vec<i64>), &'static str> {
    if t.len() != 256 || t.iter().any(|&v| v > ONE as u64) {
        return Err("shape");
    }
    let a: i64 = t.iter().map(|v| *v as i64).sum();
    if !(ONE..=256 * ONE).contains(&a) {
        return Err("sum");
    }
    let y = t
        .iter()
        .map(|v| {
            let numerator = i128::from(*v) * i128::from(ONE);
            let den = i128::from(a);
            let q = numerator / den;
            let r = numerator % den;
            (q + if r > den - r || (r == den - r && q % 2 != 0) {
                1
            } else {
                0
            }) as i64
        })
        .collect();
    Ok((a, y))
}
fn cols(t: &[u64], a: i64, y: &[i64]) -> Vec<Vec<i64>> {
    let mut columns = vec![Vec::with_capacity(256); COUNT];
    for (&t, &y) in t.iter().zip(y) {
        let t = t as i64;
        let u = ONE * t - a * y;
        let h = y.div_euclid(2);
        let p = y.rem_euclid(2);
        let dp = a + 2 * u;
        let dm = a - 2 * u;
        let ap = dp - 1;
        let am = dm - 1;
        let values = [
            t,
            y,
            u,
            h,
            p,
            dp,
            dm,
            ap,
            am,
            p * ap,
            p * am,
            ONE - t,
            ONE - y,
        ];
        for (out, v) in columns.iter_mut().zip(values) {
            out.push(v);
        }
    }
    columns
}
fn affine(roots: &[Commitment], which: &[(usize, i64)], constant: i64) -> linear::Statement {
    linear::Statement {
        roots: which.iter().map(|(i, _)| roots[*i].clone()).collect(),
        coefficients: which.iter().map(|(_, v)| signed(*v)).collect(),
        constant: signed(constant),
    }
}
fn forms(a: i64) -> Vec<(Vec<(usize, i64)>, i64)> {
    vec![
        (vec![(T, 1), (DT, 1)], -ONE),
        (vec![(Y, 1), (DY, 1)], -ONE),
        (vec![(T, ONE), (Y, -a), (U, -1)], 0),
        (vec![(Y, 1), (H, -2), (P, -1)], 0),
        (vec![(DP, 1), (U, -2)], -a),
        (vec![(DM, 1), (U, 2)], -a),
        (vec![(AP, 1), (DP, -1)], 1),
        (vec![(AM, 1), (DM, -1)], 1),
    ]
}
fn product_roots(r: &[Commitment], a: usize, b: usize, c: usize) -> product::Roots {
    product::Roots {
        left: r[a].clone(),
        right: r[b].clone(),
        output: r[c].clone(),
    }
}
fn product_data(d: &[ProverData], a: usize, b: usize, c: usize) -> product::Data {
    product::Data {
        left: d[a].clone(),
        right: d[b].clone(),
        output: d[c].clone(),
    }
}
fn sum_context(b: &Backend, t: &Commitment, a: i64) -> Result<Context, &'static str> {
    let mut ctx = b.context();
    ctx.append(b"zkie-normalization-sum-v1", b"256");
    ctx.append(b"sum", &a.to_le_bytes());
    b.bind_commitment(t, &mut ctx).map_err(|_| "sum bind")?;
    Ok(ctx)
}
pub struct Witness {
    pub total: i64,
    columns: Vec<Vec<i64>>,
    pub output: Vec<i64>,
}
pub fn prepare(t: &[u64]) -> Result<Witness, &'static str> {
    let (total, output) = compute(t)?;
    let columns = cols(t, total, &output);
    Ok(Witness {
        total,
        columns,
        output,
    })
}
pub fn prove(b: &Backend, s: &Statement, data: &Data, t: &[u64]) -> Result<Proof, &'static str> {
    let w = prepare(t)?;
    prove_prepared(b, s, data, &w)
}
pub fn prove_prepared(
    b: &Backend,
    s: &Statement,
    data: &Data,
    w: &Witness,
) -> Result<Proof, &'static str> {
    let a = w.total;
    let columns = &w.columns;
    let mut roots = Vec::new();
    let mut ds = Vec::new();
    for column in columns {
        let scalars: Vec<_> = column.iter().map(|v| signed(*v)).collect();
        let (r, d) = b.commit(&scalars, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        ds.push(d);
    }
    roots[T] = s.t.clone();
    ds[T] = data.t.clone();
    roots[Y] = s.y.clone();
    ds[Y] = data.y.clone();
    let mut ctx = sum_context(b, &s.t, a)?;
    let values: Vec<_> = columns[T].iter().map(|v| signed(*v)).collect();
    let (sum, sumproof, end) =
        sumcheck::prove::<F, Context>(&values, &mut ctx).map_err(|_| "sum")?;
    if sum != signed(a) {
        return Err("sum");
    }
    let (sum_open, sum_value) = whir_open(
        b,
        DataKind::Dynamic,
        &s.t,
        data.t.clone(),
        &end.point,
        &mut ctx,
    )
    .map_err(|_| "sum opening")?;
    if sum_value != end.value {
        return Err("sum binding");
    }
    let mut ranges = Vec::new();
    for (i, min, width) in RANGES {
        ranges.push(range::prove(
            b,
            &roots[i],
            ds[i].clone(),
            &columns[i],
            min,
            width,
        )?);
    }
    let mut linears = Vec::new();
    for (form, constant) in forms(a) {
        let s = affine(&roots, &form, constant);
        let data: Vec<_> = form.iter().map(|(i, _)| ds[*i].clone()).collect();
        linears.push(linear::prove(b, &s, &data)?);
    }
    let mut products = Vec::new();
    for (left, right, out) in [(P, AP, FP), (P, AM, FM)] {
        let av: Vec<_> = columns[left].iter().map(|x| signed(*x)).collect();
        let bv: Vec<_> = columns[right].iter().map(|x| signed(*x)).collect();
        products.push(product::prove(
            b,
            &product_roots(&roots, left, right, out),
            &product_data(&ds, left, right, out),
            &av,
            &bv,
        )?);
    }
    Ok(Proof {
        a,
        roots,
        sum: sumproof,
        sum_value,
        sum_open,
        ranges,
        linear: linears,
        products,
    })
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    if !(ONE..=256 * ONE).contains(&p.a)
        || p.roots.len() != COUNT
        || p.roots[T] != s.t
        || p.roots[Y] != s.y
        || p.ranges.len() != RANGES.len()
        || p.linear.len() != 8
        || p.products.len() != 2
    {
        return Err("shape");
    }
    let mut ctx = sum_context(b, &s.t, p.a)?;
    let end =
        sumcheck::verify::<F, Context>(8, &signed(p.a), &p.sum, &mut ctx).map_err(|_| "sum")?;
    whir_verify(
        b,
        DataKind::Dynamic,
        &s.t,
        &end.point,
        &p.sum_value,
        &p.sum_open,
        &mut ctx,
    )
    .map_err(|_| "sum opening")?;
    if end.value != p.sum_value {
        return Err("sum binding");
    }
    for ((i, min, width), proof) in RANGES.into_iter().zip(&p.ranges) {
        range::verify(b, &p.roots[i], min, width, proof)?;
    }
    for ((form, constant), proof) in forms(p.a).into_iter().zip(&p.linear) {
        linear::verify(b, &affine(&p.roots, &form, constant), proof)?;
    }
    for ((l, r, o), proof) in [(P, AP, FP), (P, AM, FM)].into_iter().zip(&p.products) {
        product::verify(b, &product_roots(&p.roots, l, r, o), proof)?;
    }
    Ok(())
}

#[cfg(test)]
mod tamper_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn rejects_wrong_remainder_binding_and_missing_constraint() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let t = vec![1u64 << 22; 256];
        let (_, y) = compute(&t).unwrap();
        let ts: Vec<_> = t.iter().copied().map(Scalar::new).collect();
        let ys: Vec<_> = y.iter().map(|v| Scalar::new(*v as u64)).collect();
        let (tr, td) = b.commit(&ts, &mut b.context()).unwrap();
        let (yr, yd) = b.commit(&ys, &mut b.context()).unwrap();
        let s = Statement { t: tr, y: yr };
        let d = Data { t: td, y: yd };
        let mut p = prove(&b, &s, &d, &t).unwrap();
        assert!(verify(&b, &s, &p).is_ok());
        let wrong = vec![Scalar::new(1); 256];
        let (root, _) = b.commit(&wrong, &mut b.context()).unwrap();
        let original = p.roots[U].clone();
        p.roots[U] = root;
        assert!(verify(&b, &s, &p).is_err());
        p.roots[U] = original;
        let last = p.linear.pop().unwrap();
        assert!(verify(&b, &s, &p).is_err());
        p.linear.push(last);
        p.a += 1;
        assert!(verify(&b, &s, &p).is_err());
    }
}

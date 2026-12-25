//! Per-row Q14-grid C selection component. The max and two sums must be
//! bound by the caller to the same row of scores and two masked lookups.
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{
    arithmetic::{affine, pointwise_product as product},
    range,
};
const M: usize = 0;
const Q: usize = 1;
const F: usize = 2;
const QM: usize = 3;
const QX: usize = 4;
const C: usize = 5;
const D: usize = 6;
const T: usize = 7;
const PREV: usize = 8;
const N: usize = 8;
const ONE: i64 = 1 << 20;
const QMAX: i64 = 1 << 18;
const STEP: i64 = 1 << 37;
const MAX: i64 = 1 << 60;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct SelectionProof {
    roots: Vec<Commitment>,
    ranges: Vec<range::Proof>,
    forms: Vec<affine::Proof>,
    product: product::Proof,
}
impl SelectionProof {
    pub fn maximum_root(&self) -> Option<&Commitment> {
        self.roots.get(M)
    }
    pub fn offset_root(&self) -> Option<&Commitment> {
        self.roots.get(Q)
    }
    pub fn c_root(&self) -> Option<&Commitment> {
        self.roots.get(C)
    }
    pub fn flag_root(&self) -> Option<&Commitment> {
        self.roots.get(F)
    }
}
pub struct SelectionWitness {
    pub maximum: ProverData,
    pub offset: ProverData,
    pub c: ProverData,
    pub flag: ProverData,
}
fn signed(x: i64) -> Scalar {
    range::signed(x)
}
fn forms() -> Vec<(Vec<(usize, i64)>, i64)> {
    vec![
        (vec![(Q, 1), (F, -1), (QM, -1)], 0),
        (vec![(F, QMAX), (Q, -1), (QX, -1)], 0),
        (vec![(C, 1), (M, -1), (Q, -STEP)], 0),
        (vec![(D, 1), (PREV, -1)], ONE + 1),
    ]
}
fn statement(
    roots: &[Commitment],
    prev: &Commitment,
    form: &[(usize, i64)],
    constant: i64,
) -> affine::Statement {
    affine::Statement {
        roots: form
            .iter()
            .map(|(i, _)| {
                if *i == PREV {
                    prev.clone()
                } else {
                    roots[*i].clone()
                }
            })
            .collect(),
        coefficients: form.iter().map(|(_, x)| signed(*x)).collect(),
        constant: signed(constant),
    }
}
fn specs() -> Vec<(usize, i64, u8)> {
    vec![
        (M, -MAX, 62),
        (M, -(3 * MAX - 1), 62),
        (F, 0, 1),
        (QM, 0, 19),
        (QX, 0, 19),
        (T, 0, 27),
    ]
}
#[allow(clippy::too_many_arguments)]
pub fn prove_selection(
    b: &Backend,
    maxima: &[i64],
    offsets: &[u32],
    curr: &[i64],
    prev: &[i64],
    curr_root: &Commitment,
    curr_data: &ProverData,
    prev_root: &Commitment,
    prev_data: &ProverData,
) -> Result<(Vec<i64>, SelectionProof, SelectionWitness), &'static str> {
    let n = 1usize
        .checked_shl(b.num_variables() as u32)
        .ok_or("selection shape")?;
    if [maxima.len(), offsets.len(), curr.len(), prev.len()]
        .iter()
        .any(|&x| x != n)
    {
        return Err("selection shape");
    }
    let mut cols = vec![Vec::with_capacity(n); N];
    for i in 0..n {
        let m = maxima[i];
        let q = i64::from(offsets[i]);
        let f = i64::from(q > 0);
        let s = curr[i];
        let p = prev[i];
        if !(-MAX..=MAX).contains(&m)
            || !(0..=QMAX).contains(&q)
            || !(0..=ONE).contains(&s)
            || !(0..=(1 << 26)).contains(&p)
            || (f == 1 && p <= ONE)
        {
            return Err("selection value");
        }
        let d = p - ONE - 1;
        let values = [m, q, f, q - f, QMAX * f - q, m + q * STEP, d, f * d];
        for (c, v) in cols.iter_mut().zip(values) {
            c.push(v);
        }
    }
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for col in &cols {
        let v: Vec<_> = col.iter().copied().map(signed).collect();
        let (r, d) = b
            .commit(&v, &mut b.context())
            .map_err(|_| "selection commit")?;
        roots.push(r);
        data.push(d);
    }
    let mut ranges = Vec::new();
    for (i, min, width) in specs() {
        ranges.push(range::prove(
            &GraphBoundary,
            b,
            &roots[i],
            data[i].clone(),
            &cols[i],
            min,
            width,
        )?);
    }
    ranges.push(range::prove(
        &GraphBoundary,
        b,
        curr_root,
        curr_data.clone(),
        curr,
        0,
        21,
    )?);
    ranges.push(range::prove(
        &GraphBoundary,
        b,
        curr_root,
        curr_data.clone(),
        curr,
        -(ONE - 1),
        21,
    )?);
    ranges.push(range::prove(
        &GraphBoundary,
        b,
        prev_root,
        prev_data.clone(),
        prev,
        0,
        27,
    )?);
    ranges.push(range::prove(
        &GraphBoundary,
        b,
        prev_root,
        prev_data.clone(),
        prev,
        -((1 << 26) - 1),
        27,
    )?);
    let mut fs = Vec::new();
    for (form, k) in forms() {
        let st = statement(&roots, prev_root, &form, k);
        let d: Vec<_> = form
            .iter()
            .map(|(i, _)| {
                if *i == PREV {
                    prev_data.clone()
                } else {
                    data[*i].clone()
                }
            })
            .collect();
        fs.push(affine::prove(
            &GraphBoundary,
            affine::Version::Variables(b.num_variables()),
            b,
            &st,
            &d,
        )?);
    }
    let proots = product::Roots {
        left: roots[F].clone(),
        right: roots[D].clone(),
        output: roots[T].clone(),
    };
    let pdata = product::Data {
        left: data[F].clone(),
        right: data[D].clone(),
        output: data[T].clone(),
    };
    let left: Vec<_> = cols[F].iter().copied().map(signed).collect();
    let right: Vec<_> = cols[D].iter().copied().map(signed).collect();
    let prod = product::prove(
        &GraphBoundary,
        product::Version::Variables(b.num_variables()),
        b,
        &proots,
        &pdata,
        &left,
        &right,
    )?;
    let witness = SelectionWitness {
        maximum: data[M].clone(),
        offset: data[Q].clone(),
        c: data[C].clone(),
        flag: data[F].clone(),
    };
    Ok((
        cols[C].clone(),
        SelectionProof {
            roots,
            ranges,
            forms: fs,
            product: prod,
        },
        witness,
    ))
}
pub fn verify_selection(
    b: &Backend,
    curr_root: &Commitment,
    prev_root: &Commitment,
    p: &SelectionProof,
) -> Result<(), &'static str> {
    if p.roots.len() != N || p.ranges.len() != 10 || p.forms.len() != 4 {
        return Err("selection proof shape");
    }
    for ((i, min, width), proof) in specs().into_iter().zip(&p.ranges) {
        range::verify(&GraphBoundary, b, &p.roots[i], min, width, proof)?;
    }
    for (root, min, width, proof) in [
        (curr_root, 0, 21, &p.ranges[6]),
        (curr_root, -(ONE - 1), 21, &p.ranges[7]),
        (prev_root, 0, 27, &p.ranges[8]),
        (prev_root, -((1 << 26) - 1), 27, &p.ranges[9]),
    ] {
        range::verify(&GraphBoundary, b, root, min, width, proof)?;
    }
    for ((form, k), proof) in forms().into_iter().zip(&p.forms) {
        affine::verify(
            &GraphBoundary,
            affine::Version::Variables(b.num_variables()),
            b,
            &statement(&p.roots, prev_root, &form, k),
            proof,
        )?;
    }
    let roots = product::Roots {
        left: p.roots[F].clone(),
        right: p.roots[D].clone(),
        output: p.roots[T].clone(),
    };
    product::verify(
        &GraphBoundary,
        product::Version::Variables(b.num_variables()),
        b,
        &roots,
        &p.product,
    )
}
#[cfg(feature = "research-test-hooks")]
impl SelectionProof {
    pub fn research_swap_c_and_maximum(&mut self) {
        if self.roots.len() > C {
            self.roots.swap(C, M);
        }
    }
    pub fn research_omit_normalization_range(&mut self) {
        self.ranges.pop();
    }
}

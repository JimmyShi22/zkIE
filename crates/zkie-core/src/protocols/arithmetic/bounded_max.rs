//! Bounded signed pointwise maximum using existing range, affine and product
//! relations. The caller must bind these roots to the surrounding data graph.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{
    arithmetic::{affine, pointwise_product as product},
    opening::OpeningBoundary,
    range,
    shape::Shape,
};
const A: usize = 0;
const B: usize = 1;
const D: usize = 2;
const FLAG: usize = 3;
const OTHER: usize = 4;
const ND: usize = 5;
const POS: usize = 6;
const NEG: usize = 7;
const Y: usize = 8;
const COUNT: usize = 9;
pub const LEFT: usize = A;
pub const RIGHT: usize = B;
pub const OUTPUT: usize = Y;

/// Inputs are constrained to the inclusive interval [−2^bits, 2^bits].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub bits: u8,
}
impl Config {
    fn ranges(self) -> Result<Vec<(usize, i64, u8)>, &'static str> {
        if !(1..=60).contains(&self.bits) {
            return Err("max bound bits");
        }
        let b = 1_i64 << self.bits;
        let wide = self.bits + 2;
        Ok(vec![
            (A, -b, wide),
            (A, -(3 * b - 1), wide),
            (B, -b, wide),
            (B, -(3 * b - 1), wide),
            (FLAG, 0, 1),
            (POS, 0, wide),
            (NEG, 0, wide),
        ])
    }
}
pub struct Witness {
    pub columns: Vec<Vec<i64>>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub columns: Vec<Commitment>,
}
pub struct Data {
    pub columns: Vec<ProverData>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: Vec<range::Proof>,
    linear: Vec<affine::Proof>,
    products: Vec<product::Proof>,
}
fn signed(v: i64) -> Scalar {
    range::signed(v)
}
fn len(b: &Backend) -> Result<usize, &'static str> {
    Ok(Shape::new(b.num_variables())?.lanes())
}

pub fn compute(a: &[i64], b: &[i64], config: Config) -> Result<Witness, &'static str> {
    config.ranges()?;
    if !a.len().is_power_of_two() || a.len() != b.len() {
        return Err("max shape");
    }
    let bound = 1i64 << config.bits;
    let mut cols = vec![Vec::with_capacity(a.len()); COUNT];
    for (&x, &y) in a.iter().zip(b) {
        if x < -bound || x > bound || y < -bound || y > bound {
            return Err("max input bound");
        }
        let d = x - y;
        let flag = i64::from(d >= 0);
        let other = 1 - flag;
        let nd = -d - 1;
        let pos = flag * d;
        let neg = other * nd;
        for (column, value) in cols
            .iter_mut()
            .zip([x, y, d, flag, other, nd, pos, neg, y + pos])
        {
            column.push(value);
        }
    }
    Ok(Witness { columns: cols })
}
pub fn commit(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let length = len(b)?;
    if w.columns.len() != COUNT || w.columns.iter().any(|v| v.len() != length) {
        return Err("max shape");
    }
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for column in &w.columns {
        let values: Vec<_> = column.iter().copied().map(signed).collect();
        let (root, witness) = b
            .commit(&values, &mut b.context())
            .map_err(|_| "max commitment")?;
        roots.push(root);
        data.push(witness);
    }
    Ok((Roots { columns: roots }, Data { columns: data }))
}
fn forms() -> Vec<(Vec<(usize, i64)>, i64)> {
    vec![
        (vec![(D, 1), (A, -1), (B, 1)], 0),
        (vec![(FLAG, 1), (OTHER, 1)], -1),
        (vec![(ND, 1), (D, 1)], 1),
        (vec![(Y, 1), (B, -1), (POS, -1)], 0),
    ]
}
fn affine_statement(r: &Roots, form: &[(usize, i64)], constant: i64) -> affine::Statement {
    affine::Statement {
        roots: form.iter().map(|(i, _)| r.columns[*i].clone()).collect(),
        coefficients: form.iter().map(|(_, v)| signed(*v)).collect(),
        constant: signed(constant),
    }
}
fn product_roots(r: &Roots, a: usize, b: usize, c: usize) -> product::Roots {
    product::Roots {
        left: r.columns[a].clone(),
        right: r.columns[b].clone(),
        output: r.columns[c].clone(),
    }
}
fn product_data(d: &Data, a: usize, b: usize, c: usize) -> product::Data {
    product::Data {
        left: d.columns[a].clone(),
        right: d.columns[b].clone(),
        output: d.columns[c].clone(),
    }
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    r: &Roots,
    d: &Data,
    w: &Witness,
) -> Result<Proof, &'static str> {
    let rangespec = config.ranges()?;
    let length = len(b)?;
    if r.columns.len() != COUNT
        || d.columns.len() != COUNT
        || w.columns.len() != COUNT
        || w.columns.iter().any(|v| v.len() != length)
    {
        return Err("max shape");
    }
    let mut ranges = Vec::new();
    for &(i, min, width) in &rangespec {
        ranges.push(range::prove(
            boundary,
            b,
            &r.columns[i],
            d.columns[i].clone(),
            &w.columns[i],
            min,
            width,
        )?);
    }
    let mut linear = Vec::new();
    for (form, constant) in forms() {
        let s = affine_statement(r, &form, constant);
        let cols: Vec<_> = form.iter().map(|(i, _)| d.columns[*i].clone()).collect();
        linear.push(affine::prove(
            boundary,
            affine::Version::Variables(b.num_variables()),
            b,
            &s,
            &cols,
        )?);
    }
    let mut products = Vec::new();
    for (a, z, out) in [(FLAG, D, POS), (OTHER, ND, NEG)] {
        let left: Vec<_> = w.columns[a].iter().copied().map(signed).collect();
        let right: Vec<_> = w.columns[z].iter().copied().map(signed).collect();
        products.push(product::prove(
            boundary,
            product::Version::Variables(b.num_variables()),
            b,
            &product_roots(r, a, z, out),
            &product_data(d, a, z, out),
            &left,
            &right,
        )?);
    }
    Ok(Proof {
        ranges,
        linear,
        products,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    r: &Roots,
    p: &Proof,
) -> Result<(), &'static str> {
    let rangespec = config.ranges()?;
    if r.columns.len() != COUNT
        || p.ranges.len() != rangespec.len()
        || p.linear.len() != 4
        || p.products.len() != 2
    {
        return Err("max shape");
    }
    for ((i, min, width), proof) in rangespec.into_iter().zip(&p.ranges) {
        range::verify(boundary, b, &r.columns[i], min, width, proof)?;
    }
    for ((form, constant), proof) in forms().into_iter().zip(&p.linear) {
        affine::verify(
            boundary,
            affine::Version::Variables(b.num_variables()),
            b,
            &affine_statement(r, &form, constant),
            proof,
        )?;
    }
    for ((a, z, out), proof) in [(FLAG, D, POS), (OTHER, ND, NEG)]
        .into_iter()
        .zip(&p.products)
    {
        product::verify(
            boundary,
            product::Version::Variables(b.num_variables()),
            b,
            &product_roots(r, a, z, out),
            proof,
        )?;
    }
    Ok(())
}

/// Generic maximum with a verifier-owned constant right operand. The public
/// constant is substituted in affine relations and needs no commitment.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct PublicConstantRoots {
    columns: Vec<Commitment>,
}
pub struct PublicConstantData {
    columns: Vec<ProverData>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct PublicConstantProof {
    ranges: Vec<range::Proof>,
    linear: Vec<affine::Proof>,
    products: Vec<product::Proof>,
}
fn public_slot(index: usize) -> Result<usize, &'static str> {
    if index >= COUNT || index == B {
        Err("public max column")
    } else {
        Ok(if index < B { index } else { index - 1 })
    }
}
impl PublicConstantRoots {
    pub fn column(&self, index: usize) -> Result<&Commitment, &'static str> {
        self.columns
            .get(public_slot(index)?)
            .ok_or("public max root")
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_swap(&mut self, a: usize, b: usize) {
        if let (Ok(a), Ok(b)) = (public_slot(a), public_slot(b)) {
            self.columns.swap(a, b);
        }
    }
}
impl PublicConstantData {
    pub fn column(&self, index: usize) -> Result<&ProverData, &'static str> {
        self.columns
            .get(public_slot(index)?)
            .ok_or("public max data")
    }
}
fn public_constant_check(config: Config, constant: i64) -> Result<(), &'static str> {
    config.ranges()?;
    let bound = 1i64 << config.bits;
    if !(-bound..=bound).contains(&constant) {
        return Err("public max constant");
    }
    Ok(())
}
pub fn commit_public_constant(
    b: &Backend,
    w: &Witness,
    config: Config,
    constant: i64,
) -> Result<(PublicConstantRoots, PublicConstantData), &'static str> {
    let _scope = crate::metrics::Scope::new("public-constant-max");
    public_constant_check(config, constant)?;
    let n = len(b)?;
    if w.columns.len() != COUNT
        || w.columns.iter().any(|v| v.len() != n)
        || w.columns[B].iter().any(|&x| x != constant)
    {
        return Err("public max shape");
    }
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for (i, column) in w.columns.iter().enumerate() {
        if i == B {
            continue;
        }
        let values: Vec<_> = column.iter().copied().map(signed).collect();
        let (r, d) = b
            .commit(&values, &mut b.context())
            .map_err(|_| "public max commitment")?;
        roots.push(r);
        data.push(d);
    }
    Ok((
        PublicConstantRoots { columns: roots },
        PublicConstantData { columns: data },
    ))
}
fn public_form(
    r: &PublicConstantRoots,
    form: &[(usize, i64)],
    constant: i64,
    public: i64,
) -> Result<affine::Statement, &'static str> {
    let mut roots = Vec::new();
    let mut coefficients = Vec::new();
    let mut offset = i128::from(constant);
    for &(i, c) in form {
        if i == B {
            offset += i128::from(c) * i128::from(public);
        } else {
            roots.push(r.column(i)?.clone());
            coefficients.push(signed(c));
        }
    }
    Ok(affine::Statement {
        roots,
        coefficients,
        constant: signed(i64::try_from(offset).map_err(|_| "public max offset")?),
    })
}
fn checked_input_bound(config: Config, supplied: Option<(i64, i64)>) -> Result<bool, &'static str> {
    config.ranges()?;
    if let Some((lo, hi)) = supplied {
        let b = 1i64 << config.bits;
        if lo > hi || lo < -b || hi > b {
            return Err("max authenticated input bound");
        }
        return Ok(true);
    }
    Ok(false)
}

pub fn prove_public_constant(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    public: i64,
    r: &PublicConstantRoots,
    d: &PublicConstantData,
    w: &Witness,
) -> Result<PublicConstantProof, &'static str> {
    prove_public_constant_with_bound(boundary, b, config, public, None, r, d, w)
}

/// Bounds must already be authenticated for LEFT by the enclosing relation.
pub fn prove_public_constant_with_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    public: i64,
    authenticated_input: Option<(i64, i64)>,
    r: &PublicConstantRoots,
    d: &PublicConstantData,
    w: &Witness,
) -> Result<PublicConstantProof, &'static str> {
    let _scope = crate::metrics::Scope::new("public-constant-max");
    public_constant_check(config, public)?;
    let reuse = checked_input_bound(config, authenticated_input)?;
    let n = len(b)?;
    if r.columns.len() != COUNT - 1
        || d.columns.len() != COUNT - 1
        || w.columns.len() != COUNT
        || w.columns.iter().any(|v| v.len() != n)
        || w.columns[B].iter().any(|&v| v != public)
    {
        return Err("public max shape");
    }
    let mut ranges = Vec::new();
    for (i, min, width) in config
        .ranges()?
        .into_iter()
        .filter(|(i, _, _)| *i != B && !(reuse && *i == A))
    {
        ranges.push(range::prove(
            boundary,
            b,
            r.column(i)?,
            d.column(i)?.clone(),
            &w.columns[i],
            min,
            width,
        )?);
    }
    let mut linear = Vec::new();
    for (form, constant) in forms() {
        let stmt = public_form(r, &form, constant, public)?;
        let cols: Vec<_> = form
            .iter()
            .filter(|(i, _)| *i != B)
            .map(|(i, _)| d.column(*i).cloned())
            .collect::<Result<_, _>>()?;
        linear.push(affine::prove(
            boundary,
            affine::Version::Variables(b.num_variables()),
            b,
            &stmt,
            &cols,
        )?);
    }
    let mut products = Vec::new();
    for (a, z, out) in [(FLAG, D, POS), (OTHER, ND, NEG)] {
        let left: Vec<_> = w.columns[a].iter().copied().map(signed).collect();
        let right: Vec<_> = w.columns[z].iter().copied().map(signed).collect();
        let roots = product::Roots {
            left: r.column(a)?.clone(),
            right: r.column(z)?.clone(),
            output: r.column(out)?.clone(),
        };
        let data = product::Data {
            left: d.column(a)?.clone(),
            right: d.column(z)?.clone(),
            output: d.column(out)?.clone(),
        };
        products.push(product::prove(
            boundary,
            product::Version::Variables(b.num_variables()),
            b,
            &roots,
            &data,
            &left,
            &right,
        )?);
    }
    Ok(PublicConstantProof {
        ranges,
        linear,
        products,
    })
}
pub fn verify_public_constant(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    public: i64,
    r: &PublicConstantRoots,
    p: &PublicConstantProof,
) -> Result<(), &'static str> {
    verify_public_constant_with_bound(boundary, b, config, public, None, r, p)
}

/// Bounds must already be authenticated for LEFT by the enclosing relation.
pub fn verify_public_constant_with_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    config: Config,
    public: i64,
    authenticated_input: Option<(i64, i64)>,
    r: &PublicConstantRoots,
    p: &PublicConstantProof,
) -> Result<(), &'static str> {
    let _scope = crate::metrics::Scope::new("public-constant-max");
    public_constant_check(config, public)?;
    let reuse = checked_input_bound(config, authenticated_input)?;
    let ranges: Vec<_> = config
        .ranges()?
        .into_iter()
        .filter(|(i, _, _)| *i != B && !(reuse && *i == A))
        .collect();
    if r.columns.len() != COUNT - 1
        || p.ranges.len() != ranges.len()
        || p.linear.len() != 4
        || p.products.len() != 2
    {
        return Err("public max shape");
    }
    for ((i, min, width), proof) in ranges.into_iter().zip(&p.ranges) {
        range::verify(boundary, b, r.column(i)?, min, width, proof)?;
    }
    for ((form, constant), proof) in forms().into_iter().zip(&p.linear) {
        affine::verify(
            boundary,
            affine::Version::Variables(b.num_variables()),
            b,
            &public_form(r, &form, constant, public)?,
            proof,
        )?;
    }
    for ((a, z, out), proof) in [(FLAG, D, POS), (OTHER, ND, NEG)]
        .into_iter()
        .zip(&p.products)
    {
        let roots = product::Roots {
            left: r.column(a)?.clone(),
            right: r.column(z)?.clone(),
            output: r.column(out)?.clone(),
        };
        product::verify(
            boundary,
            product::Version::Variables(b.num_variables()),
            b,
            &roots,
            proof,
        )?;
    }
    Ok(())
}

//! Checked wide Euclidean-division witness arithmetic; this is not a proof.
use crate::protocols::range;
const CENTER: i128 = ((1u128 << 64) - (1u128 << 32)) as i128 / 2;
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub numerator_min: i64,
    pub numerator_bits: u8,
    pub quotient_min: i64,
    pub quotient_bits: u8,
    pub product_min: i64,
    pub product_bits: u8,
    pub denominator_min: i64,
    pub denominator_max: i64,
}
fn bounds(min: i64, bits: u8) -> Result<(i128, i128), &'static str> {
    range::checked_bounds(min, bits)?;
    let lo = i128::from(min);
    Ok((lo, lo + (1i128 << bits) - 1))
}
fn magnitude((lo, hi): (i128, i128)) -> i128 {
    lo.abs().max(hi.abs())
}
fn contains((lo, hi): (i128, i128), value: i128) -> bool {
    lo <= value && value <= hi
}
impl Config {
    /// Conservative field-capacity check. Every declared range must also be proved.
    pub fn validate(&self) -> Result<(), &'static str> {
        let n = bounds(self.numerator_min, self.numerator_bits)?;
        let q = bounds(self.quotient_min, self.quotient_bits)?;
        let p = bounds(self.product_min, self.product_bits)?;
        if self.denominator_min <= 0 || self.denominator_min > self.denominator_max {
            return Err("denominator range");
        }
        let d = i128::from(self.denominator_max);
        if d >= (1i128 << 62) {
            return Err("denominator width");
        }
        if magnitude(q) * d + magnitude(p) > CENTER {
            return Err("product field wrap");
        }
        if magnitude(n) + magnitude(p) + d - 1 > CENTER {
            return Err("division field wrap");
        }
        if 6 * d > CENTER {
            return Err("remainder field wrap");
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Witness {
    pub numerator: Vec<i64>,
    pub denominator: Vec<i64>,
    pub quotient: Vec<i64>,
    pub remainder: Vec<i64>,
    pub product: Vec<i64>,
    pub remainder_slack: Vec<i64>,
    pub denominator_slack: Vec<i64>,
}
pub fn compute(
    numerator: &[i64],
    denominator: &[i64],
    config: Config,
) -> Result<Witness, &'static str> {
    config.validate()?;
    if numerator.len() != denominator.len() || numerator.is_empty() {
        return Err("shape");
    }
    let nb = bounds(config.numerator_min, config.numerator_bits)?;
    let qb = bounds(config.quotient_min, config.quotient_bits)?;
    let pb = bounds(config.product_min, config.product_bits)?;
    let mut w = Witness {
        numerator: numerator.to_vec(),
        denominator: denominator.to_vec(),
        quotient: Vec::new(),
        remainder: Vec::new(),
        product: Vec::new(),
        remainder_slack: Vec::new(),
        denominator_slack: Vec::new(),
    };
    for (&n, &d) in numerator.iter().zip(denominator) {
        if !contains(nb, i128::from(n)) || d < config.denominator_min || d > config.denominator_max
        {
            return Err("input range");
        }
        let q = n.div_euclid(d);
        let r = n.rem_euclid(d);
        let p = i128::from(q) * i128::from(d);
        if !contains(qb, i128::from(q)) || !contains(pb, p) {
            return Err("output range");
        }
        w.quotient.push(q);
        w.remainder.push(r);
        w.product
            .push(i64::try_from(p).map_err(|_| "host overflow")?);
        w.remainder_slack.push(d - r - 1);
        w.denominator_slack.push(config.denominator_max - d);
    }
    Ok(w)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> Config {
        Config {
            numerator_min: -(1 << 58),
            numerator_bits: 59,
            quotient_min: -(1 << 17),
            quotient_bits: 18,
            product_min: -(1 << 59),
            product_bits: 60,
            denominator_min: 1 << 30,
            denominator_max: (3 << 44) - 1,
        }
    }
    #[test]
    fn euclidean_wide_division_and_ranges() {
        let c = config();
        c.validate().unwrap();
        let d = [1 << 40, 1 << 40, 1 << 42, c.denominator_max];
        let n = [-1, 1, c.numerator_min, (1 << 58) - 1];
        let w = compute(&n, &d, c).unwrap();
        assert_eq!(w.quotient[0], -1);
        assert_eq!(w.remainder[0], d[0] - 1);
        for i in 0..n.len() {
            assert_eq!(
                i128::from(n[i]),
                i128::from(w.quotient[i]) * i128::from(d[i]) + i128::from(w.remainder[i])
            );
        }
        assert!(compute(&[0], &[c.denominator_max + 1], c).is_err());
        assert!(compute(&[0], &[0], c).is_err());
    }
    #[test]
    fn rejects_capacity_that_could_wrap() {
        let mut c = config();
        c.denominator_max = (1 << 46) - 1;
        assert_eq!(c.validate(), Err("product field wrap"));
    }
}

// The caller must authenticate and route the external numerator, denominator
// and quotient roots. This component supplies the internal bounded relation.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{
    arithmetic::{affine, pointwise_product as product},
    opening::OpeningBoundary,
    shape::Shape,
};
const N: usize = 0;
const D: usize = 1;
const Q: usize = 2;
const R: usize = 3;
const P: usize = 4;
const RS: usize = 5;
const DS: usize = 6;
const COUNT: usize = 7;

impl Config {
    fn range_specs(&self) -> Result<[(i64, u8); COUNT], &'static str> {
        self.validate()?;
        let span = u64::try_from(self.denominator_max - self.denominator_min)
            .map_err(|_| "denominator")?;
        let d_bits = (64 - span.leading_zeros()).max(1) as u8;
        let aux_bits = (64 - (self.denominator_max as u64).leading_zeros()).max(1) as u8;
        range::checked_bounds(self.denominator_min, d_bits)?;
        range::checked_bounds(0, aux_bits)?;
        Ok([
            (self.numerator_min, self.numerator_bits),
            (self.denominator_min, d_bits),
            (self.quotient_min, self.quotient_bits),
            (0, aux_bits),
            (self.product_min, self.product_bits),
            (0, aux_bits),
            (0, aux_bits),
        ])
    }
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
    product: product::Proof,
}
fn columns(w: &Witness) -> [&Vec<i64>; COUNT] {
    [
        &w.numerator,
        &w.denominator,
        &w.quotient,
        &w.remainder,
        &w.product,
        &w.remainder_slack,
        &w.denominator_slack,
    ]
}
pub fn commit(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let lanes = Shape::new(b.num_variables())?.lanes();
    if columns(w).iter().any(|v| v.len() != lanes) {
        return Err("shape");
    }
    let mut roots = Vec::with_capacity(COUNT);
    let mut data = Vec::with_capacity(COUNT);
    for col in columns(w) {
        let field: Vec<Scalar> = col.iter().copied().map(range::signed).collect();
        let (r, d) = b.commit(&field, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        data.push(d);
    }
    Ok((Roots { columns: roots }, Data { columns: data }))
}
fn linear_forms(cfg: Config) -> [(Vec<(usize, i64)>, i64); 3] {
    [
        (vec![(N, 1), (P, -1), (R, -1)], 0),
        (vec![(R, 1), (RS, 1), (D, -1)], 1),
        (vec![(D, 1), (DS, 1)], -cfg.denominator_max),
    ]
}
fn statement(roots: &Roots, f: &[(usize, i64)], c: i64) -> affine::Statement {
    affine::Statement {
        roots: f.iter().map(|(i, _)| roots.columns[*i].clone()).collect(),
        coefficients: f.iter().map(|(_, v)| range::signed(*v)).collect(),
        constant: range::signed(c),
    }
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    cfg: Config,
    roots: &Roots,
    data: &Data,
    w: &Witness,
) -> Result<Proof, &'static str> {
    let specs = cfg.range_specs()?;
    let lanes = Shape::new(b.num_variables())?.lanes();
    if roots.columns.len() != COUNT
        || data.columns.len() != COUNT
        || columns(w).iter().any(|v| v.len() != lanes)
    {
        return Err("shape");
    }
    let cols = columns(w);
    let mut ranges = Vec::with_capacity(COUNT);
    for i in 0..COUNT {
        ranges.push(range::prove(
            boundary,
            b,
            &roots.columns[i],
            data.columns[i].clone(),
            cols[i],
            specs[i].0,
            specs[i].1,
        )?);
    }
    let mut linear = Vec::new();
    for (form, c) in linear_forms(cfg) {
        let ds: Vec<_> = form.iter().map(|(i, _)| data.columns[*i].clone()).collect();
        linear.push(affine::prove(
            boundary,
            affine::Version::Variables(b.num_variables()),
            b,
            &statement(roots, &form, c),
            &ds,
        )?);
    }
    let pr = product::Roots {
        left: roots.columns[D].clone(),
        right: roots.columns[Q].clone(),
        output: roots.columns[P].clone(),
    };
    let pd = product::Data {
        left: data.columns[D].clone(),
        right: data.columns[Q].clone(),
        output: data.columns[P].clone(),
    };
    let d: Vec<_> = w.denominator.iter().copied().map(range::signed).collect();
    let q: Vec<_> = w.quotient.iter().copied().map(range::signed).collect();
    let product = product::prove(
        boundary,
        product::Version::Variables(b.num_variables()),
        b,
        &pr,
        &pd,
        &d,
        &q,
    )?;
    Ok(Proof {
        ranges,
        linear,
        product,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    cfg: Config,
    roots: &Roots,
    proof: &Proof,
) -> Result<(), &'static str> {
    let specs = cfg.range_specs()?;
    if roots.columns.len() != COUNT || proof.ranges.len() != COUNT || proof.linear.len() != 3 {
        return Err("shape");
    }
    for i in 0..COUNT {
        range::verify(
            boundary,
            b,
            &roots.columns[i],
            specs[i].0,
            specs[i].1,
            &proof.ranges[i],
        )?;
    }
    for ((form, c), p) in linear_forms(cfg).into_iter().zip(&proof.linear) {
        affine::verify(
            boundary,
            affine::Version::Variables(b.num_variables()),
            b,
            &statement(roots, &form, c),
            p,
        )?;
    }
    let pr = product::Roots {
        left: roots.columns[D].clone(),
        right: roots.columns[Q].clone(),
        output: roots.columns[P].clone(),
    };
    product::verify(
        boundary,
        product::Version::Variables(b.num_variables()),
        b,
        &pr,
        &proof.product,
    )
}

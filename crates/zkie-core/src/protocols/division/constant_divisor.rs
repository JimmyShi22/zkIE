//! Fixed positive divisor with Euclidean floor and a bounded remainder.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{arithmetic::affine, opening::OpeningBoundary, range, shape::Shape};
const CENTER: i128 = ((1u128 << 64) - (1u128 << 32)) as i128 / 2;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub divisor: u32,
    pub numerator_min: i64,
    pub numerator_bits: u8,
    pub quotient_min: i64,
    pub quotient_bits: u8,
}
impl Config {
    /// Exact row-average contract from an authenticated signed input interval.
    /// No sampled extrema are used. The caller still proves the sum relation.
    pub fn for_signed_mean(input_bits: u8, count: u32) -> Result<Self, &'static str> {
        if !(2..=62).contains(&input_bits) || count < 2 {
            return Err("mean input configuration");
        }
        let half = 1u128 << (input_bits - 1);
        let sum_abs = half
            .checked_mul(u128::from(count))
            .ok_or("mean sum capacity")?;
        let sum_bits = (128 - (sum_abs - 1).leading_zeros()) as u8 + 1;
        if sum_bits > 62 {
            return Err("mean sum capacity");
        }
        let config = Self {
            divisor: count,
            numerator_min: -(1i64 << (sum_bits - 1)),
            numerator_bits: sum_bits,
            quotient_min: -(1i64 << (input_bits - 1)),
            quotient_bits: input_bits,
        };
        config.validate()?;
        Ok(config)
    }
    pub fn validate(self) -> Result<(), &'static str> {
        if self.divisor < 2 || self.divisor > (1 << 30) {
            return Err("divisor");
        }
        range::checked_bounds(self.numerator_min, self.numerator_bits)?;
        range::checked_bounds(self.quotient_min, self.quotient_bits)?;
        let d = self.divisor as i128;
        let n0 = self.numerator_min as i128;
        let n1 = n0 + (1i128 << self.numerator_bits) - 1;
        let q0 = self.quotient_min as i128;
        let q1 = q0 + (1i128 << self.quotient_bits) - 1;
        let rmax = (1i128 << self.remainder_bits()) - 1;
        if n0.abs().max(n1.abs()) + d * q0.abs().max(q1.abs()) + rmax > CENTER
            || 2 * rmax + d - 1 > CENTER
        {
            return Err("field wrap");
        }
        Ok(())
    }
    pub fn numerator_range_implied(self) -> Result<bool, &'static str> {
        self.validate()?;
        let d = self.divisor as i128;
        let qlo = self.quotient_min as i128;
        let qhi = qlo + (1i128 << self.quotient_bits) - 1;
        let nlo = self.numerator_min as i128;
        let nhi = nlo + (1i128 << self.numerator_bits) - 1;
        Ok(qlo * d >= nlo && qhi * d + d - 1 <= nhi)
    }
    fn remainder_bits(self) -> u8 {
        (32 - (self.divisor - 1).leading_zeros()) as u8
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub numerator: Commitment,
    pub quotient: Commitment,
    pub remainder: Commitment,
    pub slack: Commitment,
}
pub struct Data {
    pub numerator: ProverData,
    pub quotient: ProverData,
    pub remainder: ProverData,
    pub slack: ProverData,
}
pub struct Witness {
    pub numerator: Vec<i64>,
    pub quotient: Vec<i64>,
    pub remainder: Vec<i64>,
    pub slack: Vec<i64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    ranges: Vec<range::Proof>,
    equations: Vec<affine::Proof>,
}
fn version(b: &Backend) -> affine::Version {
    match b.num_variables() {
        8 => affine::Version::Rows256,
        9 => affine::Version::Rows512,
        n => affine::Version::Variables(n),
    }
}
fn equations(r: &Roots, c: Config) -> [affine::Statement; 2] {
    [
        affine::Statement {
            roots: vec![r.numerator.clone(), r.quotient.clone(), r.remainder.clone()],
            coefficients: vec![
                Scalar::new(1),
                Scalar::new(0) - Scalar::new(c.divisor as u64),
                Scalar::new(0) - Scalar::new(1),
            ],
            constant: Scalar::new(0),
        },
        affine::Statement {
            roots: vec![r.remainder.clone(), r.slack.clone()],
            coefficients: vec![Scalar::new(1), Scalar::new(1)],
            constant: Scalar::new(0) - Scalar::new((c.divisor - 1) as u64),
        },
    ]
}
pub fn compute(v: &[i64], c: Config) -> Result<Witness, &'static str> {
    c.validate()?;
    let d = c.divisor as i64;
    let q: Vec<_> = v.iter().map(|x| x.div_euclid(d)).collect();
    let r: Vec<_> = v.iter().map(|x| x.rem_euclid(d)).collect();
    let slack = r.iter().map(|x| d - 1 - x).collect();
    range::check_values(v, c.numerator_min, c.numerator_bits)?;
    range::check_values(&q, c.quotient_min, c.quotient_bits)?;
    Ok(Witness {
        numerator: v.to_vec(),
        quotient: q,
        remainder: r,
        slack,
    })
}
pub fn commit(b: &Backend, w: &Witness) -> Result<(Roots, Data), &'static str> {
    let n = Shape::new(b.num_variables())?.lanes();
    if [&w.numerator, &w.quotient, &w.remainder, &w.slack]
        .iter()
        .any(|c| c.len() != n)
    {
        return Err("shape");
    }
    let (mut roots, mut data) = (Vec::new(), Vec::new());
    for c in [&w.numerator, &w.quotient, &w.remainder, &w.slack] {
        let v: Vec<_> = c.iter().copied().map(range::signed).collect();
        let (r, d) = b.commit(&v, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        data.push(d);
    }
    Ok((
        Roots {
            numerator: roots.remove(0),
            quotient: roots.remove(0),
            remainder: roots.remove(0),
            slack: roots.remove(0),
        },
        Data {
            numerator: data.remove(0),
            quotient: data.remove(0),
            remainder: data.remove(0),
            slack: data.remove(0),
        },
    ))
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    r: &Roots,
    d: &Data,
    w: &Witness,
) -> Result<Proof, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::DivisorProve);
    c.validate()?;
    let n = Shape::new(b.num_variables())?.lanes();
    if [&w.numerator, &w.quotient, &w.remainder, &w.slack]
        .iter()
        .any(|v| v.len() != n)
    {
        return Err("shape");
    }
    let bits = c.remainder_bits();
    let mut cols = Vec::new();
    if !c.numerator_range_implied()? {
        cols.push((
            &r.numerator,
            &d.numerator,
            &w.numerator,
            c.numerator_min,
            c.numerator_bits,
        ));
    }
    cols.push((
        &r.quotient,
        &d.quotient,
        &w.quotient,
        c.quotient_min,
        c.quotient_bits,
    ));
    cols.push((&r.remainder, &d.remainder, &w.remainder, 0, bits));
    cols.push((&r.slack, &d.slack, &w.slack, 0, bits));
    let ranges = cols
        .into_iter()
        .map(|(r, d, v, min, bits)| range::prove(boundary, b, r, d.clone(), v, min, bits))
        .collect::<Result<Vec<_>, _>>()?;
    let [first, second] = equations(r, c);
    let equations = vec![
        affine::prove(
            boundary,
            version(b),
            b,
            &first,
            &[d.numerator.clone(), d.quotient.clone(), d.remainder.clone()],
        )?,
        affine::prove(
            boundary,
            version(b),
            b,
            &second,
            &[d.remainder.clone(), d.slack.clone()],
        )?,
    ];
    Ok(Proof { ranges, equations })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    r: &Roots,
    p: &Proof,
) -> Result<(), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::DivisorVerify);
    c.validate()?;
    if p.equations.len() != 2 {
        return Err("shape");
    }
    let bits = c.remainder_bits();
    let mut cols = Vec::new();
    match p.ranges.len() {
        4 => cols.push((&r.numerator, c.numerator_min, c.numerator_bits)),
        3 if c.numerator_range_implied()? => {}
        _ => return Err("shape"),
    }
    cols.push((&r.quotient, c.quotient_min, c.quotient_bits));
    cols.push((&r.remainder, 0, bits));
    cols.push((&r.slack, 0, bits));
    for ((root, min, width), proof) in cols.into_iter().zip(&p.ranges) {
        range::verify(boundary, b, root, min, width, proof)?;
    }
    for (eq, p) in equations(r, c).iter().zip(&p.equations) {
        affine::verify(boundary, version(b), b, eq, p)?;
    }
    Ok(())
}

#[cfg(test)]
mod inferred_mean_tests {
    use super::*;
    #[test]
    fn signed_mean_uses_certified_endpoints() {
        for bits in [16, 19] {
            for count in [3, 256, 768, 1024] {
                let c = Config::for_signed_mean(bits, count).unwrap();
                assert_eq!(c.quotient_bits, bits);
                assert!(c.numerator_range_implied().unwrap());
                let lo = -(1i64 << (bits - 1));
                let hi = -lo - 1;
                for x in [lo, lo + 1, -1, 0, 1, hi] {
                    let w = compute(&[x * i64::from(count)], c).unwrap();
                    assert_eq!(w.quotient, vec![x]);
                    assert_eq!(w.remainder, vec![0]);
                }
            }
        }
        assert!(Config::for_signed_mean(0, 768).is_err());
        assert!(Config::for_signed_mean(16, 1).is_err());
        assert!(Config::for_signed_mean(62, 768).is_err());
    }
}

pub fn commit_named(
    b: &Backend,
    w: &Witness,
    source: &[u8],
) -> Result<(Roots, Data), &'static str> {
    let columns: Vec<_> = [&w.numerator, &w.quotient, &w.remainder, &w.slack]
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
    let (slack, slack_data) = views.next().ok_or("division columns")?;
    Ok((
        Roots {
            numerator,
            quotient,
            remainder,
            slack,
        },
        Data {
            numerator: numerator_data,
            quotient: quotient_data,
            remainder: remainder_data,
            slack: slack_data,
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
        ranges.push((2, 0, c.remainder_bits()));
        ranges.push((3, 0, c.remainder_bits()));
        Ok(crate::pcs::witness::IntegerColumns {
            range_strategy: crate::protocols::range::strategy::Strategy::Bits,
            columns: vec![self.numerator, self.quotient, self.remainder, self.slack],
            ranges,
        })
    }
}

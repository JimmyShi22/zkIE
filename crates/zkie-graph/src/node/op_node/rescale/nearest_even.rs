//! Tensor rescaling adapter with virtual source and rounded output.
//! All returned claims are obligations of the graph caller.
use crate::{node::data_node::GraphBoundary, Claim};
pub use core::virtual_output::{Prepared, PreparedProof, Proof};
use zkie_core::{
    pcs::whir::{Backend, Scalar},
    protocols::division::nearest_even as core,
};
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct Config {
    pub source_fraction_bits: u8,
    pub target_fraction_bits: u8,
    pub shift: u8,
    pub input_bits: u8,
    pub quotient_min: i64,
    pub quotient_bits: u8,
}
impl Config {
    pub fn from_source_bound(source: u8, target: u8, bound: i128) -> Result<Self, &'static str> {
        let magnitude = u64::try_from(bound).map_err(|_| "RNE bound")?;
        if magnitude == 0 {
            return Err("RNE zero bound");
        }
        let input_bits = (64 - magnitude.leading_zeros()).max(1) as u8;
        let shift = source.checked_sub(target).ok_or("RNE precision")?;
        if shift == 0 || shift > 59 {
            return Err("RNE shift");
        }
        let q = (u128::from(magnitude) + (1u128 << shift) - 1) >> shift;
        let bits = (128 - q.leading_zeros() + 1).max(2) as u8;
        let c = Self::new(source, target, input_bits, -(1i64 << (bits - 1)), bits)?;
        c.validate_linked_source(-(magnitude as i64), magnitude as i64)?;
        Ok(c)
    }

    pub fn new(
        source: u8,
        target: u8,
        input_bits: u8,
        min: i64,
        bits: u8,
    ) -> Result<Self, &'static str> {
        let c = Self {
            source_fraction_bits: source,
            target_fraction_bits: target,
            shift: source.checked_sub(target).ok_or("RNE precision")?,
            input_bits,
            quotient_min: min,
            quotient_bits: bits,
        };
        c.validate()?;
        Ok(c)
    }
    pub fn validate(self) -> Result<(), &'static str> {
        if self
            .source_fraction_bits
            .checked_sub(self.target_fraction_bits)
            != Some(self.shift)
        {
            return Err("RNE precision");
        }
        self.core().validate()?;
        zkie_core::protocols::range::checked_bounds(self.quotient_min, self.quotient_bits)?;
        Ok(())
    }
    pub fn core(self) -> core::Config {
        core::Config {
            shift: self.shift,
            input_bits: self.input_bits,
        }
    }
    pub fn validate_linked_source(self, min: i64, max: i64) -> Result<(), &'static str> {
        self.validate()?;
        let s = 1i128 << self.shift;
        let h = s / 2;
        let lo = i128::from(self.quotient_min) * s - h;
        let hi = (i128::from(self.quotient_min) + (1i128 << self.quotient_bits) - 1) * s + h;
        let center = crate::numeric::contract::CENTERED_MAX;
        if min > max
            || i128::from(min) < -center
            || i128::from(max) > center
            || i128::from(min) - hi < -center
            || i128::from(max) - lo > center
        {
            return Err("RNE field wrap");
        }
        Ok(())
    }
}
pub struct Witness {
    pub quotient: Vec<i64>,
    pub remainder: Vec<i64>,
    pub inner: core::Witness,
}
pub fn compute(values: &[i64], cfg: Config) -> Result<Witness, &'static str> {
    cfg.validate()?;
    if values.is_empty() {
        return Err("RNE empty input");
    }
    let mut padded = values.to_vec();
    padded.resize(values.len().next_power_of_two(), 0);
    let inner = core::compute(&padded, cfg.core())?;
    let quotient = inner.columns[core::ROUNDED][..values.len()].to_vec();
    let remainder = inner.columns[2][..values.len()].to_vec();
    let high = i128::from(cfg.quotient_min) + (1i128 << cfg.quotient_bits);
    if quotient
        .iter()
        .any(|&x| x < cfg.quotient_min || i128::from(x) >= high)
    {
        return Err("RNE output range");
    }
    Ok(Witness {
        quotient,
        remainder,
        inner,
    })
}
type C = Claim<Vec<Scalar>, Scalar>;
pub fn prepare(
    b: &Backend,
    cfg: Config,
    w: &Witness,
    base: &[u8],
) -> Result<(Prepared, C), &'static str> {
    cfg.validate()?;
    let (p, c) = core::virtual_output::prepare(
        &GraphBoundary,
        b,
        &w.inner,
        cfg.core(),
        cfg.quotient_min,
        cfg.quotient_bits,
        base,
    )?;
    Ok((
        p,
        C {
            point: c.point,
            value: c.value,
        },
    ))
}
pub fn binding(base: &[u8], cfg: Config, p: &PreparedProof) -> Result<Vec<u8>, &'static str> {
    core::virtual_output::binding(base, cfg.core(), cfg.quotient_min, cfg.quotient_bits, p)
}
pub fn verify_ranges(b: &Backend, cfg: Config, p: &Proof, base: &[u8]) -> Result<C, &'static str> {
    cfg.validate()?;
    let c = core::virtual_output::verify_prepared(
        &GraphBoundary,
        b,
        cfg.core(),
        cfg.quotient_min,
        cfg.quotient_bits,
        &p.prepared,
        base,
    )?;
    Ok(C {
        point: c.point,
        value: c.value,
    })
}
pub fn prove(
    b: &Backend,
    cfg: Config,
    p: Prepared,
    c: &C,
    base: &[u8],
) -> Result<(Proof, C), &'static str> {
    let (p, c) = core::virtual_output::prove(
        &GraphBoundary,
        b,
        cfg.core(),
        cfg.quotient_min,
        cfg.quotient_bits,
        p,
        &zkie_core::protocols::multipoint::Evaluation {
            point: c.point.clone(),
            value: c.value,
        },
        base,
    )?;
    Ok((
        p,
        C {
            point: c.point,
            value: c.value,
        },
    ))
}
pub fn verify(b: &Backend, cfg: Config, p: &Proof, c: &C, base: &[u8]) -> Result<C, &'static str> {
    let c = core::virtual_output::verify(
        &GraphBoundary,
        b,
        cfg.core(),
        cfg.quotient_min,
        cfg.quotient_bits,
        p,
        &zkie_core::protocols::multipoint::Evaluation {
            point: c.point.clone(),
            value: c.value,
        },
        base,
    )?;
    Ok(C {
        point: c.point,
        value: c.value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::{
        pcs::whir::Parameters,
        protocols::{range::signed, tensor::public::evaluate},
    };
    #[test]
    fn signed_ties_and_adjacent_integers_at_both_production_shifts() {
        for (source, shift, bits) in [(51, 39, 19), (26, 14, 40)] {
            let cfg =
                Config::new(source, 12, shift + bits - 1, -(1i64 << (bits - 1)), bits).unwrap();
            let d = 1i64 << shift;
            for q in -5i64..5 {
                for offset in [-1i64, 0, 1] {
                    let x = q * d + d / 2 + offset;
                    let expected = if offset < 0 || (offset == 0 && q.rem_euclid(2) == 0) {
                        q
                    } else {
                        q + 1
                    };
                    let w = compute(&[x], cfg).unwrap();
                    assert_eq!(w.quotient, [expected]);
                    assert_eq!(
                        i128::from(x),
                        i128::from(expected) * i128::from(d) + i128::from(w.remainder[0])
                    );
                }
            }
            assert_eq!(
                compute(&[-3 * d / 2, -d / 2, d / 2, 3 * d / 2], cfg)
                    .unwrap()
                    .quotient,
                [-2, 0, 0, 2]
            );
        }
    }
    #[test]
    fn virtual_rne_roundtrip_binds_both_shifts_and_output_range() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        for (source, shift, bits) in [(51, 39, 19), (26, 14, 40)] {
            let cfg =
                Config::new(source, 12, shift + bits - 1, -(1i64 << (bits - 1)), bits).unwrap();
            let d = 1i64 << shift;
            let xs: Vec<_> = (0..256)
                .map(|i| ((i % 11) as i64 - 5) * d + d / 2 + ((i % 3) as i64 - 1))
                .collect();
            let w = compute(&xs, cfg).unwrap();
            let (p, range) = prepare(&b, cfg, &w, b"RNE-test").unwrap();
            let (proof, input) = prove(&b, cfg, p, &range, b"RNE-test").unwrap();
            let c = verify_ranges(&b, cfg, &proof, b"RNE-test").unwrap();
            let checked = verify(&b, cfg, &proof, &c, b"RNE-test").unwrap();
            assert_eq!(input.value, checked.value);
            assert_eq!(
                checked.value,
                evaluate(&checked.point, |i| signed(xs[i])).unwrap()
            );
            let wrong = C {
                point: c.point.clone(),
                value: c.value + Scalar::new(1),
            };
            assert!(verify(&b, cfg, &proof, &wrong, b"RNE-test").is_err());
            assert!(verify_ranges(&b, cfg, &proof, b"other-request").is_err());
            assert!(verify_ranges(
                &b,
                Config {
                    shift: shift - 1,
                    ..cfg
                },
                &proof,
                b"RNE-test"
            )
            .is_err());
        }
    }
}

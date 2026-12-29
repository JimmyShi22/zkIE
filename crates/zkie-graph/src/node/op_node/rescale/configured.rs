//! Tensor rescaling adapter with virtual source and rounded output.
//! All returned claims are obligations of the graph caller.
use crate::{node::data_node::GraphBoundary, Claim};
pub use core::virtual_output::{Prepared, PreparedProof, Proof};
use zkie_core::{
    pcs::whir::{Backend, Scalar},
    protocols::division::constant_floor as core,
};
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct Config {
    pub range_strategy: zkie_core::protocols::range::strategy::Strategy,
    pub rounding: core::Rounding,
    pub source_fraction_bits: u8,
    pub target_fraction_bits: u8,
    pub shift: u8,
    pub quotient_min: i64,
    pub quotient_bits: u8,
}
impl Config {
    pub fn from_source_bound(
        source: u8,
        target: u8,
        bound: i128,
        rounding: core::Rounding,
    ) -> Result<Self, &'static str> {
        let magnitude = u64::try_from(bound).map_err(|_| "rescale bound")?;
        if magnitude == 0 || magnitude > crate::numeric::contract::CENTERED_MAX as u64 {
            return Err("rescale zero bound");
        }
        let shift = source.checked_sub(target).ok_or("rescale precision")?;
        if shift == 0 || shift > 59 {
            return Err("rescale shift");
        }
        let q = (u128::from(magnitude) + (1u128 << shift) - 1) >> shift;
        let bits = (128 - q.leading_zeros() + 1).max(2) as u8;
        if bits > 61 {
            return Err("rescale quotient width");
        }
        let c = Self::new(source, target, -(1i64 << (bits - 1)), bits, rounding)?;
        c.validate_linked_source(-(magnitude as i64), magnitude as i64)?;
        Ok(c)
    }

    pub fn new(
        source: u8,
        target: u8,
        min: i64,
        bits: u8,
        rounding: core::Rounding,
    ) -> Result<Self, &'static str> {
        let c = Self {
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
            rounding,
            source_fraction_bits: source,
            target_fraction_bits: target,
            shift: source.checked_sub(target).ok_or("rescale precision")?,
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
            return Err("rescale precision");
        }
        if self.shift == 0
            || self.shift > 59
            || self.quotient_bits == 0
            || self
                .quotient_bits
                .checked_add(self.shift)
                .is_none_or(|v| v > 61)
        {
            return Err("rescale dimensions");
        }
        let lo = i128::from(self.quotient_min) * (1i128 << self.shift)
            - i128::from(self.rounding.offset(self.shift)?);
        i64::try_from(lo).map_err(|_| "rescale minimum")?;
        self.core()?.validate()?;
        zkie_core::protocols::range::checked_bounds(self.quotient_min, self.quotient_bits)?;
        Ok(())
    }
    pub fn core(self) -> Result<core::Config, &'static str> {
        if self.shift == 0 || self.shift > 59 {
            return Err("rescale shift");
        }
        let offset = self.rounding.offset(self.shift)?;
        let numerator_bits = self
            .quotient_bits
            .checked_add(self.shift)
            .ok_or("rescale width")?;
        let numerator_min = i64::try_from(
            i128::from(self.quotient_min) * (1i128 << self.shift) - i128::from(offset),
        )
        .map_err(|_| "rescale minimum")?;
        Ok(core::Config {
            range_strategy: self.range_strategy,
            shift: self.shift,
            offset,
            numerator_min,
            numerator_bits,
            quotient_min: self.quotient_min,
            quotient_bits: self.quotient_bits,
        })
    }
    pub fn validate_linked_source(self, min: i64, max: i64) -> Result<(), &'static str> {
        self.validate()?;
        let s = 1i128 << self.shift;
        let h = i128::from(self.rounding.offset(self.shift)?);
        let lo = i128::from(self.quotient_min) * s - h;
        let hi =
            (i128::from(self.quotient_min) + (1i128 << self.quotient_bits) - 1) * s + s - 1 - h;
        let center = crate::numeric::contract::CENTERED_MAX;
        if min > max
            || i128::from(min) < -center
            || i128::from(max) > center
            || i128::from(min) - hi < -center
            || i128::from(max) - lo > center
        {
            return Err("rescale field wrap");
        }
        Ok(())
    }
}
pub struct Witness {
    len: usize,
    pub inner: core::Witness,
}
pub fn compute(values: &[i64], cfg: Config) -> Result<Witness, &'static str> {
    cfg.validate()?;
    if values.is_empty() {
        return Err("rescale empty input");
    }
    let mut padded = values.to_vec();
    padded.resize(values.len().next_power_of_two(), 0);
    let inner = core::compute(&padded, cfg.core()?)?;
    let quotient = &inner.quotient[..values.len()];
    let high = i128::from(cfg.quotient_min) + (1i128 << cfg.quotient_bits);
    if quotient
        .iter()
        .any(|&x| x < cfg.quotient_min || i128::from(x) >= high)
    {
        return Err("rescale output range");
    }
    Ok(Witness {
        len: values.len(),
        inner,
    })
}
impl Witness {
    pub fn quotient(&self) -> &[i64] {
        &self.inner.quotient[..self.len]
    }
    pub fn remainder(&self) -> &[i64] {
        &self.inner.remainder[..self.len]
    }
}
type C = Claim<Vec<Scalar>, Scalar>;
pub fn prepare(
    b: &Backend,
    cfg: Config,
    w: &Witness,
    base: &[u8],
) -> Result<(Prepared, C), &'static str> {
    cfg.validate()?;
    let (p, c) = core::virtual_output::prepare(&GraphBoundary, b, &w.inner, cfg.core()?, base)?;
    Ok((
        p,
        C {
            point: c.point,
            value: c.value,
        },
    ))
}
pub fn binding(base: &[u8], cfg: Config, p: &PreparedProof) -> Result<Vec<u8>, &'static str> {
    core::virtual_output::binding(base, cfg.core()?, p)
}
pub fn verify_ranges(b: &Backend, cfg: Config, p: &Proof, base: &[u8]) -> Result<C, &'static str> {
    cfg.validate()?;
    let c =
        core::virtual_output::verify_prepared(&GraphBoundary, b, cfg.core()?, &p.prepared, base)?;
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
        cfg.core()?,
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
        cfg.core()?,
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

pub fn collect_witnesses(
    b: &Backend,
    cfg: Config,
    w: &Witness,
    base: &[u8],
) -> Result<(), &'static str> {
    cfg.validate()?;
    core::virtual_output::collect_witnesses(b, &w.inner, cfg.core()?, base)
}

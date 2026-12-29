//! Experimental split signed product and floor relation.
//! The surrounding graph must bind the input and row-shared multiplier,
//! establish any required normalization, and close every returned Claim.
//! This component alone is not a LayerNorm proof.
use crate::{builder::Builder, plan::execution::Slot};
use zkie_core::{
    pcs::whir::Scalar,
    protocols::division::{constant_divisor, constant_floor},
};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub input_min: i64,
    pub input_bits: u8,
    pub multiplier_max: u32,
    pub input_fraction_bits: u8,
    pub multiplier_fraction_bits: u8,
    pub output_fraction_bits: u8,
    pub split_bits: u8,
    pub output_bits: u8,
}
#[derive(Clone, Copy, Debug)]
pub struct Parameters {
    pub split: u8,
    pub high_shift: u8,
    pub multiplier_bits: u8,
    pub high_numerator_bits: u8,
}
impl Config {
    pub fn validate(self) -> Result<Parameters, &'static str> {
        if self.input_bits < 2
            || self.input_bits > 61
            || self.split_bits == 0
            || self.split_bits >= self.input_bits - 1
            || self.output_bits < 2
            || self.output_bits > 30
            || self.multiplier_max < 2
            || self.multiplier_max >= (1 << 30)
            || self.input_min != -(1i64 << (self.input_bits - 1))
        {
            return Err("split product configuration");
        }
        let multiplier_bits = (32 - self.multiplier_max.leading_zeros()) as u8;
        let shift = self
            .input_fraction_bits
            .checked_add(self.multiplier_fraction_bits)
            .and_then(|v| v.checked_sub(self.output_fraction_bits))
            .ok_or("split product precision")?;
        let high_shift = shift
            .checked_sub(self.split_bits)
            .filter(|&v| v > 0)
            .ok_or("split product shift")?;
        if shift > 62 || self.split_bits + multiplier_bits > 62 {
            return Err("split product capacity");
        }
        let h_abs = 1u128 << (self.input_bits - 1 - self.split_bits);
        let m = self.multiplier_max as u128;
        let high_abs = h_abs
            .checked_mul(m)
            .and_then(|x| x.checked_add(m))
            .ok_or("split product capacity")?;
        let high_numerator_bits = (128 - high_abs.leading_zeros()) as u8 + 1;
        if high_numerator_bits > 62 || high_shift >= high_numerator_bits {
            return Err("split product capacity");
        }
        let center = ((1u128 << 64) - (1u128 << 32)) / 2;
        let low_max = ((1u128 << self.split_bits) - 1) * m;
        let diff = (1u128 << self.output_bits) - 1;
        if low_max >= center || high_abs >= center || diff * diff + 2 >= center {
            return Err("split product capacity");
        }
        Ok(Parameters {
            split: self.split_bits,
            high_shift,
            multiplier_bits,
            high_numerator_bits,
        })
    }
}
pub struct Parts {
    pub quotient: Slot,
    pub remainder_low: Slot,
    pub remainder_high: Slot,
    /// Must be proved zero; it binds the multiplier to [1,multiplier_max].
    pub multiplier_guard: Slot,
}
/// Append a split product to a caller-owned graph. The caller must use every
/// returned component and close the multiplier and input claims.
pub fn append(
    g: &mut Builder,
    input: Slot,
    multiplier: Slot,
    cfg: Config,
) -> Result<Parts, &'static str> {
    let p = cfg.validate()?;
    let one = g.public_constant(Scalar::new(1));
    let lower = g.sub(multiplier, one)?;
    let multiplier_guard = g.floor_divisor(
        lower,
        constant_divisor::Config {
            divisor: cfg.multiplier_max,
            numerator_min: 0,
            numerator_bits: p.multiplier_bits,
            quotient_min: 0,
            quotient_bits: 1,
        },
    )?;
    let h = g.floor_div_const(
        input,
        constant_floor::Config {
            offset: 0,
            shift: p.split,
            numerator_min: cfg.input_min,
            numerator_bits: cfg.input_bits,
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
            quotient_min: -(1i64 << (cfg.input_bits - p.split - 1)),
            quotient_bits: cfg.input_bits - p.split,
        },
    )?;
    let base = g.public_constant(Scalar::new(1u64 << p.split));
    let hbase = g.mul(h, base)?;
    let low = g.sub(input, hbase)?;
    let low_product = g.mul(low, multiplier)?;
    let carry = g.floor_div_const(
        low_product,
        constant_floor::Config {
            offset: 0,
            shift: p.split,
            numerator_min: 0,
            numerator_bits: p.split + p.multiplier_bits,
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
            quotient_min: 0,
            quotient_bits: p.multiplier_bits,
        },
    )?;
    let carry_base = g.mul(carry, base)?;
    let remainder_low = g.sub(low_product, carry_base)?;
    let high_product = g.mul(h, multiplier)?;
    let combined = g.add_op(high_product, carry)?;
    let quotient = g.floor_div_const(
        combined,
        constant_floor::Config {
            offset: 0,
            shift: p.high_shift,
            numerator_min: -(1i64 << (p.high_numerator_bits - 1)),
            numerator_bits: p.high_numerator_bits,
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
            quotient_min: -(1i64 << (cfg.output_bits - 1)),
            quotient_bits: cfg.output_bits,
        },
    )?;
    let high_base = g.public_constant(Scalar::new(1u64 << p.high_shift));
    let qbase = g.mul(quotient, high_base)?;
    let remainder_high = g.sub(combined, qbase)?;
    Ok(Parts {
        quotient,
        remainder_low,
        remainder_high,
        multiplier_guard,
    })
}

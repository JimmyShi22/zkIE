//! Conditional epsilon correction for a positive fixed-point divisor.
//!
//! `append` returns the epsilon-square value and nonnegative guard outputs.
//! A caller must prove every guard is zero, bind the row-shared inputs, and
//! include the returned epsilon value in its normalization relation.
use crate::{builder::Builder, plan::execution::Slot};
use zkie_core::{pcs::whir::Scalar, protocols::division::constant_floor};

pub struct Terms {
    pub epsilon: Slot,
    pub guards: Vec<Slot>,
}
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub features: usize,
    pub epsilon_numerator: u64,
    pub epsilon_denominator: u64,
    pub divisor_fraction_bits: u8,
    pub correction_fraction_bits: u8,
    pub output_fraction_bits: u8,
    pub divisor_bits: u8,
    pub correction_bits: u8,
    pub limb_bits: u8,
    pub constant: u64,
}
fn floor(shift: u8, numerator_bits: u8, quotient_bits: u8) -> constant_floor::Config {
    constant_floor::Config {
        shift,
        numerator_min: 0,
        numerator_bits,
        quotient_min: 0,
        quotient_bits,
    }
}
impl Config {
    /// Certify c=floor(sqrt(features*epsilon)*2^(divisor_frac+correction_frac)).
    pub fn validate(self) -> Result<(), &'static str> {
        if self.features == 0
            || self.epsilon_numerator == 0
            || self.epsilon_denominator == 0
            || self.constant == 0
            || self.constant >= (1u64 << 62)
        {
            return Err("epsilon configuration");
        }
        let total = self
            .divisor_fraction_bits
            .checked_add(self.correction_fraction_bits)
            .ok_or("epsilon scale")?;
        let exponent = total.checked_mul(2).ok_or("epsilon scale")?;
        if exponent >= 128 {
            return Err("epsilon scale");
        }
        let target = (self.features as u128)
            .checked_mul(self.epsilon_numerator as u128)
            .and_then(|v| v.checked_mul(1u128 << exponent))
            .ok_or("epsilon target")?;
        let square = |x: u128| {
            x.checked_mul(x)
                .and_then(|v| v.checked_mul(self.epsilon_denominator as u128))
                .ok_or("epsilon constant")
        };
        if square(self.constant as u128)? > target || square(self.constant as u128 + 1)? <= target {
            return Err("epsilon constant");
        }
        let numerator_bits = self.correction_bits.checked_mul(2).ok_or("epsilon width")?;
        let product_bits = self
            .correction_bits
            .checked_add(self.limb_bits)
            .ok_or("epsilon width")?;
        let hi_product_bits = self
            .correction_bits
            .checked_add(
                self.divisor_bits
                    .checked_sub(self.limb_bits)
                    .ok_or("epsilon width")?,
            )
            .and_then(|v| v.checked_add(1))
            .ok_or("epsilon width")?;
        let correction_shift = self
            .correction_fraction_bits
            .checked_mul(2)
            .and_then(|v| v.checked_sub(self.output_fraction_bits))
            .ok_or("epsilon scale")?;
        let constant_bits = (64 - self.constant.leading_zeros()) as u8;
        let hi_bits = constant_bits
            .checked_sub(self.limb_bits)
            .ok_or("epsilon width")?;
        if self.limb_bits == 0
            || self.divisor_bits > 62
            || self.divisor_bits <= self.limb_bits
            || self.correction_bits == 0
            || numerator_bits > 62
            || product_bits > 62
            || hi_product_bits > 62
            || hi_bits == 0
            || hi_bits >= hi_product_bits
            || correction_shift == 0
            || correction_shift >= numerator_bits
        {
            return Err("epsilon width");
        }
        Ok(())
    }
}
pub fn append(g: &mut Builder, divisor: Slot, h: Slot, cfg: Config) -> Result<Terms, &'static str> {
    cfg.validate()?;
    let h_guard = g.floor_div_const(h, floor(cfg.correction_bits, cfg.correction_bits, 1))?;
    let d_hi = g.floor_div_const(
        divisor,
        floor(
            cfg.limb_bits,
            cfg.divisor_bits,
            cfg.divisor_bits - cfg.limb_bits,
        ),
    )?;
    let base = g.public_constant(Scalar::new(1u64 << cfg.limb_bits));
    let hi_base = g.mul(d_hi, base)?;
    let d_lo = g.sub(divisor, hi_base)?;
    let low_product = g.mul(h, d_lo)?;
    let carry = g.floor_div_const(
        low_product,
        floor(
            cfg.limb_bits,
            cfg.correction_bits + cfg.limb_bits,
            cfg.correction_bits,
        ),
    )?;
    let carry_base = g.mul(carry, base)?;
    let lo = g.sub(low_product, carry_base)?;
    let high_product = g.mul(h, d_hi)?;
    let hi = g.add_op(high_product, carry)?;
    let hi_bits = (64 - cfg.constant.leading_zeros()) as u8 - cfg.limb_bits;
    let hi_product_bits = cfg.correction_bits + (cfg.divisor_bits - cfg.limb_bits) + 1;
    let hi_guard = g.floor_div_const(
        hi,
        floor(hi_bits, hi_product_bits, hi_product_bits - hi_bits),
    )?;
    let high_base = g.mul(hi, base)?;
    let product = g.add_op(high_base, lo)?;
    let constant = g.public_constant(Scalar::new(cfg.constant));
    let remainder = g.sub(constant, product)?;
    let rem_guard = g.floor_div_const(remainder, floor(cfg.divisor_bits, cfg.divisor_bits, 1))?;
    let one = g.public_constant(Scalar::new(1));
    let gap = g.sub(divisor, remainder)?;
    let gap = g.sub(gap, one)?;
    let gap_guard = g.floor_div_const(gap, floor(cfg.divisor_bits, cfg.divisor_bits, 1))?;
    let h2 = g.mul(h, h)?;
    let shift = 2 * cfg.correction_fraction_bits - cfg.output_fraction_bits;
    let bits = 2 * cfg.correction_bits;
    let epsilon = g.floor_div_const(h2, floor(shift, bits, bits - shift))?;
    Ok(Terms {
        epsilon,
        guards: vec![h_guard, hi_guard, rem_guard, gap_guard],
    })
}

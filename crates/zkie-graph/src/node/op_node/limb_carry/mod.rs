//! General signed affine limb-column relation.
//! The caller must bind and range-check every term, digit and carry, connect
//! adjacent columns, and prove this residual zero. Alone it is not a proof
//! of an integer multiplication, comparison, or LayerNorm.
use crate::{builder::Builder, plan::execution::Slot};
use zkie_core::pcs::whir::Scalar;

#[derive(Clone, Debug)]
pub struct Config {
    pub limb_bits: u8,
    pub carry_bits: u8,
    /// Each term is a signed limb digit in [-2^limb_bits, 2^limb_bits),
    /// multiplied by this power of two.
    pub term_shifts: Vec<u8>,
}

impl Config {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.limb_bits == 0
            || self.limb_bits > 24
            || self.carry_bits < 2
            || self.carry_bits > 40
            || self.term_shifts.is_empty()
            || self.term_shifts.len() > 64
            || self.term_shifts.iter().any(|&s| s >= self.limb_bits)
        {
            return Err("limb column configuration");
        }
        let base = 1u128 << self.limb_bits;
        let carry = 1u128 << (self.carry_bits - 1);
        let mut bound = (base - 1) + carry + base * carry;
        for &shift in &self.term_shifts {
            bound = bound
                .checked_add(base << shift)
                .ok_or("limb column capacity")?;
        }
        let center = ((1u128 << 64) - (1u128 << 32)) / 2;
        if bound >= center {
            return Err("limb column capacity");
        }
        Ok(())
    }
}

/// Build carry_in + sum(terms[i]*2^shift[i]) - output_digit - base*carry_out.
pub fn append(
    g: &mut Builder,
    cfg: &Config,
    terms: &[Slot],
    output_digit: Slot,
    carry_in: Slot,
    carry_out: Slot,
) -> Result<Slot, &'static str> {
    cfg.validate()?;
    if terms.len() != cfg.term_shifts.len() {
        return Err("limb column terms");
    }
    let mut total = carry_in;
    for (&term, &shift) in terms.iter().zip(&cfg.term_shifts) {
        let factor = g.public_constant(Scalar::new(1u64 << shift));
        let product = g.mul(term, factor)?;
        total = g.add_op(total, product)?;
    }
    let base = g.public_constant(Scalar::new(1u64 << cfg.limb_bits));
    let carry = g.mul(carry_out, base)?;
    let right = g.add_op(output_digit, carry)?;
    g.sub(total, right)
}

/// Bounded convolution-column relation. The caller must prove each input and
/// digit is in [0,2^limb_bits), carries are in their configured range, and
/// connect all columns and terminal Claims.
#[derive(Clone, Copy, Debug)]
pub struct ProductConfig {
    pub limb_bits: u8,
    pub carry_bits: u8,
    pub terms: usize,
}
impl ProductConfig {
    pub fn validate(self) -> Result<(), &'static str> {
        if self.limb_bits == 0
            || self.limb_bits > 20
            || self.carry_bits < 2
            || self.carry_bits > 30
            || self.terms == 0
            || self.terms > 64
        {
            return Err("limb product column configuration");
        }
        let base = 1u128 << self.limb_bits;
        let carry = 1u128 << self.carry_bits;
        let bound =
            (self.terms as u128) * (base - 1) * (base - 1) + carry + (base - 1) + base * carry;
        let center = ((1u128 << 64) - (1u128 << 32)) / 2;
        if bound >= center {
            return Err("limb product column capacity");
        }
        Ok(())
    }
}
/// Build carry_in + sum(left[i]*right[i]) - digit - base*carry_out.
pub fn append_product(
    g: &mut Builder,
    cfg: ProductConfig,
    left: &[Slot],
    right: &[Slot],
    digit: Slot,
    carry_in: Slot,
    carry_out: Slot,
) -> Result<Slot, &'static str> {
    cfg.validate()?;
    if left.len() != cfg.terms || right.len() != cfg.terms {
        return Err("limb product column terms");
    }
    let mut total = carry_in;
    for (&a, &b) in left.iter().zip(right) {
        let p = g.mul(a, b)?;
        total = g.add_op(total, p)?;
    }
    let base = g.public_constant(Scalar::new(1u64 << cfg.limb_bits));
    let carry = g.mul(carry_out, base)?;
    let rhs = g.add_op(digit, carry)?;
    g.sub(total, rhs)
}

/// Build left + base*borrow_out - right - borrow_in - digit.
/// The caller must bind source limbs, prove digit ranges and both borrows
/// boolean, and connect neighboring columns including boundary borrows.
pub fn append_difference(
    g: &mut Builder,
    limb_bits: u8,
    left: Slot,
    right: Slot,
    digit: Slot,
    borrow_in: Slot,
    borrow_out: Slot,
) -> Result<Slot, &'static str> {
    if limb_bits == 0 || limb_bits > 24 {
        return Err("limb difference configuration");
    }
    let base = g.public_constant(Scalar::new(1u64 << limb_bits));
    let b = g.mul(borrow_out, base)?;
    let lhs = g.add_op(left, b)?;
    let rhs = g.add_op(right, borrow_in)?;
    let rhs = g.add_op(rhs, digit)?;
    g.sub(lhs, rhs)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_and_overflowing_columns() {
        let good = Config {
            limb_bits: 20,
            carry_bits: 30,
            term_shifts: vec![0, 19],
        };
        assert!(good.validate().is_ok());
        assert!(Config {
            limb_bits: 24,
            carry_bits: 40,
            ..good.clone()
        }
        .validate()
        .is_err());
        assert!(ProductConfig {
            limb_bits: 20,
            carry_bits: 30,
            terms: 64
        }
        .validate()
        .is_ok());
        assert!(ProductConfig {
            limb_bits: 21,
            carry_bits: 30,
            terms: 64
        }
        .validate()
        .is_err());
        assert!(Config {
            term_shifts: vec![20],
            ..good
        }
        .validate()
        .is_err());
    }
}

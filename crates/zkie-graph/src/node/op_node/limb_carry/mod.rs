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
    /// Each term is a signed limb digit multiplied by this power of two.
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
                .checked_add((base - 1) << shift)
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
        assert!(Config {
            term_shifts: vec![20],
            ..good
        }
        .validate()
        .is_err());
    }
}

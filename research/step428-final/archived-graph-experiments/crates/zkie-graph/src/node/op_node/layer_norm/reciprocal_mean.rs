//! One signed limb column for the experimental reciprocal mean identity.
//! The enclosing relation must bind every input to the original row values,
//! prove all stated ranges, prove the returned residual zero, and connect
//! successive carries. This component is not a complete LayerNorm proof.
use crate::{builder::Builder, plan::execution::Slot};
use zkie_core::pcs::whir::Scalar;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub features: usize,
    pub limb_bits: u8,
    pub quotient_bits: u8,
    pub carry_bits: u8,
    pub quotient_shift_in_column: Option<u8>,
}

impl Config {
    pub fn validate(self) -> Result<(), &'static str> {
        if self.features == 0
            || self.features > 4096
            || self.limb_bits == 0
            || self.limb_bits > 24
            || self.quotient_bits < 2
            || self.quotient_bits > 30
            || self.carry_bits < 2
            || self.carry_bits > 40
            || self
                .quotient_shift_in_column
                .is_some_and(|s| s >= self.limb_bits)
        {
            return Err("reciprocal mean column configuration");
        }
        let base = 1u128 << self.limb_bits;
        let carry = 1u128 << (self.carry_bits - 1);
        let z = (self.features as u128) * (1u128 << (self.quotient_bits - 1));
        let shift = self.quotient_shift_in_column.map_or(0, u32::from);
        let sum = (self.features as u128) * (base - 1)
            + z * (1u128 << shift)
            + (base - 1)
            + carry
            + base * carry;
        let center = ((1u128 << 64) - (1u128 << 32)) / 2;
        if sum >= center {
            return Err("reciprocal mean column capacity");
        }
        Ok(())
    }
}

/// Build the integer column residual:
/// carry_in + sum(remainder_limb) + 2^shift sum(z) - rhs_limb - 2^w carry_out.
/// sum(z) is used only in the column holding the 2^k shift.
pub fn append(
    g: &mut Builder,
    cfg: Config,
    remainder_sum: Slot,
    quotient_sum: Option<Slot>,
    rhs_limb: Slot,
    carry_in: Slot,
    carry_out: Slot,
) -> Result<Slot, &'static str> {
    cfg.validate()?;
    if cfg.quotient_shift_in_column.is_some() != quotient_sum.is_some() {
        return Err("reciprocal mean quotient column");
    }
    let mut left = g.add_op(carry_in, remainder_sum)?;
    if let (Some(shift), Some(q)) = (cfg.quotient_shift_in_column, quotient_sum) {
        let scale = g.public_constant(Scalar::new(1u64 << shift));
        let term = g.mul(q, scale)?;
        left = g.add_op(left, term)?;
    }
    let base = g.public_constant(Scalar::new(1u64 << cfg.limb_bits));
    let next = g.mul(carry_out, base)?;
    let right = g.add_op(rhs_limb, next)?;
    g.sub(left, right)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unsafe_configuration() {
        let cfg = Config {
            features: 768,
            limb_bits: 20,
            quotient_bits: 18,
            carry_bits: 30,
            quotient_shift_in_column: Some(18),
        };
        assert!(cfg.validate().is_ok());
        assert!(Config {
            carry_bits: 40,
            limb_bits: 24,
            ..cfg
        }
        .validate()
        .is_err());
        assert!(Config {
            quotient_shift_in_column: Some(20),
            ..cfg
        }
        .validate()
        .is_err());
    }
}

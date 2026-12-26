//! Instance-configured integer affine relation for reciprocal LayerNorm.
//! The caller authenticates inputs, source ranges and the returned output Claim.
use crate::{builder::Builder, plan::execution::Slot};
use zkie_core::protocols::division::constant_floor;
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub normalized_fraction_bits: u8,
    pub normalized_bits: u8,
    pub gamma_fraction_bits: u8,
    pub gamma_bits: u8,
    pub beta_fraction_bits: u8,
    pub beta_bits: u8,
    pub output_fraction_bits: u8,
}
impl Config {
    pub fn floor(self) -> Result<constant_floor::Config, &'static str> {
        if self.normalized_bits < 2
            || self.gamma_bits < 2
            || self.beta_bits < 2
            || self.beta_bits > 30
            || self.normalized_fraction_bits != self.beta_fraction_bits
            || self.normalized_fraction_bits != self.output_fraction_bits
        {
            return Err("reciprocal affine configuration");
        }
        let n = self
            .normalized_bits
            .checked_add(self.gamma_bits)
            .filter(|&v| v <= 61)
            .ok_or("reciprocal affine width")?;
        let q = n
            .checked_sub(self.gamma_fraction_bits)
            .filter(|&v| (2..=30).contains(&v))
            .ok_or("reciprocal affine precision")?;
        let cfg = constant_floor::Config {
            shift: self.gamma_fraction_bits,
            numerator_min: -(1i64 << (n - 1)),
            numerator_bits: n,
            quotient_min: -(1i64 << (q - 1)),
            quotient_bits: q,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}
/// Return floor(Z*gamma/2^gamma_fraction_bits)+beta as a virtual output.
pub fn append(
    g: &mut Builder,
    c: Config,
    z: Slot,
    gamma: Slot,
    beta: Slot,
) -> Result<Slot, &'static str> {
    let floor = c.floor()?;
    let product = g.mul(z, gamma)?;
    let scaled = g.floor_div_const(product, floor)?;
    g.add_op(scaled, beta)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn precision_controls_floor_and_rejects_invalid() {
        let c = Config {
            normalized_fraction_bits: 12,
            normalized_bits: 18,
            gamma_fraction_bits: 12,
            gamma_bits: 14,
            beta_fraction_bits: 12,
            beta_bits: 14,
            output_fraction_bits: 12,
        };
        let f = c.floor().unwrap();
        assert_eq!((f.shift, f.numerator_bits, f.quotient_bits), (12, 32, 20));
        assert!(Config {
            output_fraction_bits: 11,
            ..c
        }
        .floor()
        .is_err());
        assert!(Config {
            gamma_bits: 60,
            ..c
        }
        .floor()
        .is_err());
    }
}

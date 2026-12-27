//! Compile-time product strategy for reciprocal LayerNorm instances.
//! Bounds supplied here must be independently enforced by the surrounding
//! graph; selecting a strategy does not prove any range or normalization.
use crate::node::op_node::rescale::reciprocal_product;
use zkie_core::protocols::division::constant_floor;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// The centered input is constrained to the signed range of this width.
    pub centered_bits: u8,
    /// Positive reciprocal is constrained to [1, reciprocal_max].
    pub reciprocal_max: u32,
    pub input_fraction_bits: u8,
    pub reciprocal_fraction_bits: u8,
    pub output_fraction_bits: u8,
    /// Output bound must be enforced, not inferred from sample values.
    pub output_bits: u8,
}
#[derive(Clone, Copy, Debug)]
pub enum Strategy {
    Direct(constant_floor::Config),
    Split(reciprocal_product::Config),
}
pub fn select(c: Config) -> Result<Strategy, &'static str> {
    if c.centered_bits < 2
        || c.centered_bits > 61
        || c.reciprocal_max < 2
        || c.output_bits < 2
        || c.output_bits > 30
    {
        return Err("reciprocal strategy configuration");
    }
    let shift = c
        .input_fraction_bits
        .checked_add(c.reciprocal_fraction_bits)
        .and_then(|v| v.checked_sub(c.output_fraction_bits))
        .filter(|&v| v > 0 && v <= 62)
        .ok_or("reciprocal strategy precision")?;
    let magnitude = (1u128 << (c.centered_bits - 1)) * u128::from(c.reciprocal_max);
    let bits = (128 - magnitude.leading_zeros()) as u8 + 1;
    if bits <= 62 {
        let direct = constant_floor::Config {
            shift,
            numerator_min: -(1i64 << (bits - 1)),
            numerator_bits: bits,
            quotient_min: -(1i64 << (c.output_bits - 1)),
            quotient_bits: c.output_bits,
        };
        let center = ((1u128 << 64) - (1u128 << 32)) / 2;
        if magnitude < center && direct.validate().is_ok() {
            return Ok(Strategy::Direct(direct));
        }
    }
    let mut best: Option<(u8, reciprocal_product::Config)> = None;
    for split_bits in 1..c.centered_bits.saturating_sub(1).min(shift) {
        let config = reciprocal_product::Config {
            input_min: -(1i64 << (c.centered_bits - 1)),
            input_bits: c.centered_bits,
            multiplier_max: c.reciprocal_max,
            input_fraction_bits: c.input_fraction_bits,
            multiplier_fraction_bits: c.reciprocal_fraction_bits,
            output_fraction_bits: c.output_fraction_bits,
            split_bits,
            output_bits: c.output_bits,
        };
        if let Ok(p) = config.validate() {
            let score = (split_bits + p.multiplier_bits).max(p.high_numerator_bits);
            if best.as_ref().is_none_or(|(current, _)| score < *current) {
                best = Some((score, config));
            }
        }
    }
    best.map(|(_, c)| Strategy::Split(c))
        .ok_or("reciprocal strategy unsupported")
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chooses_from_instance_ranges_and_fraction_bits() {
        let ln1 = Config {
            centered_bits: 17,
            reciprocal_max: 1295268,
            input_fraction_bits: 12,
            reciprocal_fraction_bits: 12,
            output_fraction_bits: 12,
            output_bits: 20,
        };
        let ln2 = Config {
            centered_bits: 59,
            reciprocal_max: 165794422,
            input_fraction_bits: 51,
            reciprocal_fraction_bits: 19,
            output_fraction_bits: 12,
            output_bits: 18,
        };
        match select(ln1).unwrap() {
            Strategy::Direct(c) => assert_eq!(c.shift, 12),
            _ => panic!("expected direct"),
        }
        match select(ln2).unwrap() {
            Strategy::Split(c) => {
                assert_eq!(
                    c.input_fraction_bits + c.multiplier_fraction_bits - c.output_fraction_bits,
                    58
                );
                c.validate().unwrap();
            }
            _ => panic!("expected split"),
        }
        assert!(select(Config {
            output_fraction_bits: 40,
            ..ln1
        })
        .is_err());
        assert!(select(Config {
            reciprocal_max: 1,
            ..ln2
        })
        .is_err());
    }
}

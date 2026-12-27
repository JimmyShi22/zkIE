//! Connect integer squared deviations and mean remainder to the reciprocal
//! variance numerator using bounded limb relations. Input ranges, source
//! Claims, carry ranges and zero outputs are the enclosing graph's duties.
use crate::{builder::Builder, plan::execution::Slot};
use num_bigint::BigUint;
use zkie_core::pcs::whir::Scalar;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub features: u32,
    pub input_fraction_bits: u8,
    pub epsilon_numerator: u32,
    pub epsilon_denominator: u32,
    pub limb_bits: u8,
    pub carry_bits: u8,
}
pub struct Inputs<'a> {
    pub squared_deviations: &'a [Slot],
    pub mean_remainder: Slot,
    /// Range-check this and mean_remainder at ceil(log2(features)) bits.
    pub mean_remainder_guard: Slot,
    pub variance: &'a [Slot],
    pub carries: &'a [Slot],
}
fn limbs(mut value: BigUint, bits: u8) -> Vec<u64> {
    let mask = (BigUint::from(1u8) << bits) - BigUint::from(1u8);
    let mut result = Vec::new();
    while value != BigUint::from(0u8) {
        result.push(
            (&value & &mask)
                .to_u64_digits()
                .first()
                .copied()
                .unwrap_or(0),
        );
        value >>= bits;
    }
    result
}
/// Builds I = den*(N*S - RA²) + N²*eps_num*2^(2*input_bits).
/// Digits are unsigned little-endian. Carries are signed. All must be
/// independently range checked, linked to their source and zero roots closed.
pub fn append(g: &mut Builder, c: Config, i: &Inputs<'_>) -> Result<Vec<Slot>, &'static str> {
    if c.features < 2
        || c.features > 4096
        || c.input_fraction_bits > 61
        || c.epsilon_numerator == 0
        || c.epsilon_numerator > (1 << 20)
        || c.epsilon_denominator == 0
        || c.epsilon_denominator > (1 << 20)
        || c.limb_bits == 0
        || c.limb_bits > 20
        || c.carry_bits < 2
        || c.carry_bits > 30
        || i.squared_deviations.is_empty()
        || i.variance.is_empty()
        || i.carries.len() + 1 != i.variance.len()
    {
        return Err("reciprocal variance configuration");
    }
    let base = 1u128 << c.limb_bits;
    let carry = 1u128 << (c.carry_bits - 1);
    let coefficient = limbs(
        BigUint::from(c.features) * BigUint::from(c.epsilon_denominator),
        c.limb_bits,
    );
    let constant = limbs(
        (BigUint::from(c.features)
            * BigUint::from(c.features)
            * BigUint::from(c.epsilon_numerator))
            << (2 * usize::from(c.input_fraction_bits)),
        c.limb_bits,
    );
    if i.squared_deviations.len() + coefficient.len() > i.variance.len() + 1
        || constant.len() > i.variance.len()
    {
        return Err("reciprocal variance width");
    }
    let ra = u128::from(c.features - 1);
    let bound = (coefficient.len() as u128) * (base - 1) * (base - 1)
        + (base - 1) * 2
        + carry * (base + 1)
        + u128::from(c.epsilon_denominator) * ra * ra;
    let center = ((1u128 << 64) - (1u128 << 32)) / 2;
    if bound >= center {
        return Err("reciprocal variance capacity");
    }
    let zero = g.public_constant(Scalar::new(0));
    let radix = g.public_constant(Scalar::new(base as u64));
    let squared_ra = g.mul(i.mean_remainder, i.mean_remainder)?;
    let mut roots = Vec::new();
    let mean_bits = 32 - (c.features - 1).leading_zeros();
    let offset = (1u64 << mean_bits) - u64::from(c.features);
    let offset = g.public_constant(Scalar::new(offset));
    let guarded = g.add_op(i.mean_remainder, offset)?;
    roots.push(g.sub(guarded, i.mean_remainder_guard)?);
    for col in 0..i.variance.len() {
        let mut acc = if col == 0 { zero } else { i.carries[col - 1] };
        for (k, &v) in i.squared_deviations.iter().enumerate() {
            if col >= k && col - k < coefficient.len() {
                let factor = g.public_constant(Scalar::new(coefficient[col - k]));
                let term = g.mul(v, factor)?;
                acc = g.add_op(acc, term)?;
            }
        }
        if let Some(&v) = constant.get(col) {
            let term = g.public_constant(Scalar::new(v));
            acc = g.add_op(acc, term)?;
        }
        if col == 0 {
            let factor = g.public_constant(Scalar::new(u64::from(c.epsilon_denominator)));
            let term = g.mul(squared_ra, factor)?;
            acc = g.sub(acc, term)?;
        }
        let out_carry = if col + 1 == i.variance.len() {
            zero
        } else {
            i.carries[col]
        };
        let shifted = g.mul(out_carry, radix)?;
        let rhs = g.add_op(i.variance[col], shifted)?;
        roots.push(g.sub(acc, rhs)?);
    }
    Ok(roots)
}

//! Host-side adjacent-square and carry witness for reciprocal LayerNorm.
//! No value or carry here is authenticated until constrained by a proof.
use super::reciprocal_compute::{Config, Row};
use num_bigint::BigUint;
use zkie_core::protocols::tensor::limbs::{self, DifferenceTrace, ProductTrace};

#[derive(Clone, Debug)]
pub struct Witness {
    pub variance_numerator: Vec<u64>,
    pub reciprocal_target: Vec<u64>,
    pub reciprocal_digits: Vec<u64>,
    pub successor_digits: Vec<u64>,
    pub reciprocal_square: ProductTrace,
    pub successor_square: ProductTrace,
    pub lower_product: ProductTrace,
    pub upper_product: ProductTrace,
    pub lower_gap: DifferenceTrace,
    pub upper_gap: DifferenceTrace,
}
fn digits(n: &BigUint, bits: u8) -> Vec<u64> {
    let mut n = n.clone();
    let mask = (BigUint::from(1u8) << bits) - BigUint::from(1u8);
    let mut out = Vec::new();
    while n != BigUint::from(0u8) {
        let d = (&n & &mask).to_u64_digits();
        out.push(d.first().copied().unwrap_or(0));
        n >>= bits;
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}
/// Construct exact adjacent-square witnesses. Callers must prove every
/// source, product, difference, range and carry relation before use.
pub fn prepare(
    cfg: Config,
    input: &[i64],
    row: &Row,
    limb_bits: u8,
) -> Result<Witness, &'static str> {
    if cfg.features == 0
        || cfg.features > 4096
        || input.len() != cfg.features
        || row.normalized.len() != cfg.features
        || row.remainder.len() != cfg.features
        || cfg.input_fraction_bits > 61
        || cfg.reciprocal_fraction_bits > 30
        || cfg.epsilon_numerator == 0
        || cfg.epsilon_denominator == 0
        || cfg.input_min > cfg.input_max
        || input
            .iter()
            .any(|&v| v < cfg.input_min || v > cfg.input_max)
    {
        return Err("reciprocal witness configuration");
    }
    let shift = (u32::from(cfg.input_fraction_bits) + u32::from(cfg.reciprocal_fraction_bits))
        .checked_sub(u32::from(cfg.normalized_fraction_bits))
        .ok_or("reciprocal witness precision")?;
    if shift > 62 || row.reciprocal == 0 {
        return Err("reciprocal witness precision");
    }
    let n = cfg.features as i128;
    let sum = input.iter().try_fold(0i128, |s, &v| {
        s.checked_add(i128::from(v)).ok_or("mean overflow")
    })?;
    let mean = sum.div_euclid(n);
    let ra = sum.rem_euclid(n) as u64;
    if mean != i128::from(row.mean) || ra != row.mean_remainder {
        return Err("mean witness");
    }
    let mut square = BigUint::from(0u8);
    for ((&x, &z), &r) in input.iter().zip(&row.normalized).zip(&row.remainder) {
        let v = i128::from(x) - mean;
        let magnitude = BigUint::from(v.unsigned_abs());
        square += &magnitude * &magnitude;
        let product = v
            .checked_mul(i128::from(row.reciprocal))
            .ok_or("product overflow")?;
        let rebuilt = i128::from(z)
            .checked_mul(1i128 << shift)
            .and_then(|v| v.checked_add(i128::from(r)))
            .ok_or("division overflow")?;
        if r >= (1u64 << shift) || product != rebuilt {
            return Err("division witness");
        }
    }
    let nn = BigUint::from(cfg.features as u64);
    let ns = &nn * &square;
    let ra2 = BigUint::from(ra) * BigUint::from(ra);
    if ns < ra2 {
        return Err("variance witness");
    }
    let variance = BigUint::from(cfg.epsilon_denominator) * (ns - ra2)
        + ((&nn * &nn * BigUint::from(cfg.epsilon_numerator))
            << (2 * usize::from(cfg.input_fraction_bits)));
    let target = (&nn * &nn * BigUint::from(cfg.epsilon_denominator))
        << (2 * usize::from(cfg.input_fraction_bits)
            + 2 * usize::from(cfg.reciprocal_fraction_bits));
    let limb = limbs::Config {
        limb_bits,
        max_limbs: 16,
    };
    limb.validate()?;
    let id = digits(&variance, limb_bits);
    let jd = digits(&target, limb_bits);
    let bd = digits(&BigUint::from(row.reciprocal), limb_bits);
    let next = row.reciprocal.checked_add(1).ok_or("reciprocal overflow")?;
    let bpd = digits(&BigUint::from(next), limb_bits);
    let b2 = limbs::multiply(limb, &bd, &bd)?;
    let bp2 = limbs::multiply(limb, &bpd, &bpd)?;
    let lower = limbs::multiply(limb, &b2.digits, &id)?;
    let upper = limbs::multiply(limb, &bp2.digits, &id)?;
    let lo = limbs::subtract(limb, &jd, &lower.digits).map_err(|_| "reciprocal lower bound")?;
    let target_plus_one = digits(&(target + BigUint::from(1u8)), limb_bits);
    let hi = limbs::subtract(limb, &upper.digits, &target_plus_one)
        .map_err(|_| "reciprocal upper bound")?;
    Ok(Witness {
        variance_numerator: id,
        reciprocal_target: jd,
        reciprocal_digits: bd,
        successor_digits: bpd,
        reciprocal_square: b2,
        successor_square: bp2,
        lower_product: lower,
        upper_product: upper,
        lower_gap: lo,
        upper_gap: hi,
    })
}

#[cfg(test)]
mod tests {
    use super::super::reciprocal_compute;
    use super::*;
    fn cfg() -> Config {
        Config {
            features: 4,
            input_fraction_bits: 51,
            reciprocal_fraction_bits: 19,
            normalized_fraction_bits: 12,
            weight_fraction_bits: 12,
            epsilon_numerator: 1,
            epsilon_denominator: 100000,
            input_min: -(1 << 57),
            input_max: (1 << 57) - 1,
        }
    }
    #[test]
    fn exact_bounds_and_corrupt_witnesses() {
        let x = [
            -(1i64 << 51) - 1,
            -(1i64 << 50),
            1i64 << 50,
            (1i64 << 51) + 2,
        ];
        let row = reciprocal_compute::compute(cfg(), &x, &[4096; 4], &[0; 4]).unwrap();
        let w = prepare(cfg(), &x, &row, 20).unwrap();
        let lc = limbs::Config {
            limb_bits: 20,
            max_limbs: 16,
        };
        limbs::check_product(
            lc,
            &w.reciprocal_digits,
            &w.reciprocal_digits,
            &w.reciprocal_square,
        )
        .unwrap();
        limbs::check_product(
            lc,
            &w.reciprocal_square.digits,
            &w.variance_numerator,
            &w.lower_product,
        )
        .unwrap();
        for change in [-1i64, 1] {
            let mut bad = row.clone();
            bad.reciprocal = (bad.reciprocal as i64 + change) as u64;
            for (i, &value) in x.iter().enumerate() {
                let product = i128::from(value - bad.mean) * i128::from(bad.reciprocal);
                bad.normalized[i] = product.div_euclid(1i128 << 58) as i64;
                bad.remainder[i] = product.rem_euclid(1i128 << 58) as u64;
            }
            let failure = prepare(cfg(), &x, &bad, 20).unwrap_err();
            assert!(failure == "reciprocal lower bound" || failure == "reciprocal upper bound");
        }
        let mut bad = row;
        bad.remainder[0] ^= 1;
        assert!(prepare(cfg(), &x, &bad, 20).is_err());
    }
}

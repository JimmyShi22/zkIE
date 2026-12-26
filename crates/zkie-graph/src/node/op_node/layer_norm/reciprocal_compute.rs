//! Experimental deterministic reciprocal LayerNorm row witness.
//! This computes values only; it does not prove or authenticate them.
use num_bigint::BigUint;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub features: usize,
    pub input_fraction_bits: u8,
    pub reciprocal_fraction_bits: u8,
    pub normalized_fraction_bits: u8,
    pub weight_fraction_bits: u8,
    pub epsilon_numerator: u64,
    pub epsilon_denominator: u64,
    pub input_min: i64,
    pub input_max: i64,
}

impl Config {
    fn shift(self) -> Result<u32, &'static str> {
        if self.features == 0
            || self.features > 4096
            || self.epsilon_numerator == 0
            || self.epsilon_denominator == 0
            || self.input_min > self.input_max
            || self.input_fraction_bits > 61
            || self.reciprocal_fraction_bits > 30
            || self.normalized_fraction_bits > 30
            || self.weight_fraction_bits > 30
        {
            return Err("reciprocal configuration");
        }
        let shift = (u32::from(self.input_fraction_bits)
            + u32::from(self.reciprocal_fraction_bits))
        .checked_sub(u32::from(self.normalized_fraction_bits))
        .ok_or("reciprocal precision")?;
        if shift > 62 {
            return Err("reciprocal precision");
        }
        Ok(shift)
    }
}

#[derive(Clone, Debug)]
pub struct Row {
    pub mean: i64,
    pub mean_remainder: u64,
    pub reciprocal: u64,
    pub normalized: Vec<i64>,
    pub remainder: Vec<u64>,
    pub output: Vec<i64>,
}

/// Compute Euclidean-floor targets, including the mean remainder in variance.
pub fn compute(cfg: Config, x: &[i64], gamma: &[i64], beta: &[i64]) -> Result<Row, &'static str> {
    let shift = cfg.shift()?;
    if x.len() != cfg.features
        || gamma.len() != cfg.features
        || beta.len() != cfg.features
        || x.iter().any(|v| *v < cfg.input_min || *v > cfg.input_max)
    {
        return Err("reciprocal input shape or range");
    }
    let n = cfg.features as i128;
    let sum = x.iter().try_fold(0i128, |s, &v| {
        s.checked_add(i128::from(v)).ok_or("mean overflow")
    })?;
    let a = sum.div_euclid(n);
    let ra = sum.rem_euclid(n) as u64;
    let mut centered = Vec::with_capacity(x.len());
    let mut squared = BigUint::from(0u8);
    for &v in x {
        let c = i128::from(v).checked_sub(a).ok_or("centered overflow")?;
        let magnitude = BigUint::from(c.unsigned_abs());
        squared += &magnitude * &magnitude;
        centered.push(c);
    }
    let nn = BigUint::from(cfg.features as u64);
    let remainder_square = BigUint::from(ra) * BigUint::from(ra);
    let ns = &nn * &squared;
    if ns < remainder_square {
        return Err("variance range");
    }
    let w = ns - remainder_square;
    let scale = 2 * usize::from(cfg.input_fraction_bits);
    let eps = &nn * &nn * BigUint::from(cfg.epsilon_numerator) << scale;
    let i = BigUint::from(cfg.epsilon_denominator) * w + eps;
    let j = (&nn * &nn * BigUint::from(cfg.epsilon_denominator))
        << (scale + 2 * usize::from(cfg.reciprocal_fraction_bits));
    let b_digits = (&j / &i).sqrt().to_u64_digits();
    let b = match b_digits.as_slice() {
        [] => return Err("nonpositive reciprocal"),
        [b] => *b,
        _ => return Err("reciprocal overflow"),
    };
    let b_integer = BigUint::from(b);
    let b_next = BigUint::from(b.checked_add(1).ok_or("reciprocal overflow")?);
    if &b_integer * &b_integer * &i > j || &b_next * &b_next * &i <= j {
        return Err("reciprocal floor");
    }
    let base = 1i128 << shift;
    let weight_base = 1i128 << cfg.weight_fraction_bits;
    let mut normalized = Vec::with_capacity(x.len());
    let mut remainder = Vec::with_capacity(x.len());
    let mut output = Vec::with_capacity(x.len());
    for ((v, &g), &bias) in centered.into_iter().zip(gamma).zip(beta) {
        let product = v
            .checked_mul(i128::from(b))
            .ok_or("reciprocal product overflow")?;
        let z = product.div_euclid(base);
        let r = product.rem_euclid(base);
        let out = z
            .checked_mul(i128::from(g))
            .ok_or("affine overflow")?
            .div_euclid(weight_base)
            .checked_add(i128::from(bias))
            .ok_or("affine overflow")?;
        normalized.push(i64::try_from(z).map_err(|_| "normalized overflow")?);
        remainder.push(u64::try_from(r).map_err(|_| "remainder overflow")?);
        output.push(i64::try_from(out).map_err(|_| "output overflow")?);
    }
    Ok(Row {
        mean: i64::try_from(a).map_err(|_| "mean overflow")?,
        mean_remainder: ra,
        reciprocal: b,
        normalized,
        remainder,
        output,
    })
}

#[cfg(test)]
mod tests {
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
    fn row_floor_and_affine() {
        let x = [
            -(1i64 << 51) - 1,
            -(1i64 << 50),
            1i64 << 50,
            (1i64 << 51) + 2,
        ];
        let g = [4096, -4096, 8192, 0];
        let beta = [1, 2, 3, 4];
        let w = compute(cfg(), &x, &g, &beta).unwrap();
        assert_eq!(w.mean, 0);
        assert_eq!(w.mean_remainder, 1);
        assert!(w.reciprocal > 0);
        for i in 0..4 {
            let p = i128::from(x[i] - w.mean) * i128::from(w.reciprocal);
            assert_eq!(
                p,
                (1i128 << 58) * i128::from(w.normalized[i]) + i128::from(w.remainder[i])
            );
            assert!(w.remainder[i] < 1u64 << 58);
            assert_eq!(
                i128::from(w.output[i]),
                (i128::from(w.normalized[i]) * i128::from(g[i])).div_euclid(4096)
                    + i128::from(beta[i])
            );
        }
    }
    #[test]
    fn rejects_bad_configuration_and_range() {
        assert!(compute(
            Config {
                epsilon_numerator: 0,
                ..cfg()
            },
            &[0; 4],
            &[0; 4],
            &[0; 4]
        )
        .is_err());
        assert!(compute(cfg(), &[1 << 58; 4], &[0; 4], &[0; 4]).is_err());
        assert!(compute(cfg(), &[0; 3], &[0; 4], &[0; 4]).is_err());
    }
}

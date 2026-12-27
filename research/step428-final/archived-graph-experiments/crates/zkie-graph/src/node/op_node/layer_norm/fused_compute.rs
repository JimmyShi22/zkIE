//! Deterministic row witness construction for the experimental fused relation.
//! This computes a candidate; a caller must still prove the configured relation.
use super::fused_relation::Config;
use num_bigint::BigUint;
use zkie_core::protocols::division::{constant_floor, wide_floor};

#[derive(Clone, Debug)]
pub struct Row {
    pub mean: i64,
    pub divisor: i64,
    pub correction: i64,
    pub normalized: Vec<i64>,
    pub remainder: Vec<i64>,
    pub output: Vec<i64>,
}

pub fn compute(
    cfg: Config,
    input: &[i64],
    gamma: &[i64],
    beta: &[i64],
) -> Result<Row, &'static str> {
    cfg.validate()?;
    let n = cfg.epsilon.features;
    if input.len() != n || gamma.len() != n || beta.len() != n {
        return Err("fused row shape");
    }
    let sum = input.iter().try_fold(0i128, |s, &v| {
        s.checked_add(i128::from(v)).ok_or("mean overflow")
    })?;
    let mean = i64::try_from(sum.div_euclid(n as i128)).map_err(|_| "mean overflow")?;
    let mean_limit = 1i128 << (cfg.mean_bits - 1);
    if i128::from(mean) < -mean_limit || i128::from(mean) >= mean_limit {
        return Err("mean range");
    }
    let centered: Vec<i64> = input
        .iter()
        .map(|&v| i64::try_from(i128::from(v) - i128::from(mean)).map_err(|_| "centered overflow"))
        .collect::<Result<_, _>>()?;
    let mut squared = BigUint::from(0u8);
    for &v in &centered {
        let a = BigUint::from(v.unsigned_abs());
        squared += &a * &a;
    }
    let eps = cfg.epsilon;
    let numerator = squared * BigUint::from(eps.epsilon_denominator)
        + ((BigUint::from(n) * BigUint::from(eps.epsilon_numerator))
            << (2 * usize::from(cfg.input_fraction_bits)));
    let shift = usize::from(cfg.input_fraction_bits - eps.divisor_fraction_bits) * 2;
    let denominator = (BigUint::from(eps.epsilon_denominator) * BigUint::from(n)) << shift;
    let digits = (numerator / denominator).sqrt().to_u64_digits();
    let divisor_u64 = match digits.as_slice() {
        [] => 0,
        [x] => *x,
        _ => return Err("divisor overflow"),
    };
    let divisor = i64::try_from(divisor_u64).map_err(|_| "divisor overflow")?;
    if divisor < cfg.division.denominator_min || divisor > cfg.division.denominator_max {
        return Err("divisor range");
    }
    let division = wide_floor::compute(&centered, &vec![divisor; n], cfg.division)?;
    let correction =
        i64::try_from(eps.constant / divisor_u64).map_err(|_| "correction overflow")?;
    let mut norm = 0u128;
    for &z in &division.quotient {
        let a = u128::from(z.unsigned_abs());
        norm = norm.checked_add(a * a).ok_or("normalization overflow")?;
    }
    let correction_shift = 2 * eps.correction_fraction_bits - eps.output_fraction_bits;
    norm = norm
        .checked_add(
            (u128::try_from(correction)
                .map_err(|_| "correction range")?
                .pow(2))
                >> correction_shift,
        )
        .ok_or("normalization overflow")?;
    let target = (n as u128) << eps.output_fraction_bits;
    if norm.abs_diff(target) > u128::from(cfg.normalization_tolerance) {
        return Err("normalization tolerance");
    }
    let weight_limit = 1i128 << (cfg.weight_bits - 1);
    let mut products = Vec::with_capacity(n);
    for (&z, (&g, &b)) in division.quotient.iter().zip(gamma.iter().zip(beta)) {
        if i128::from(g) < -weight_limit
            || i128::from(g) >= weight_limit
            || i128::from(b) < -weight_limit
            || i128::from(b) >= weight_limit
        {
            return Err("weight range");
        }
        products.push(i64::try_from(i128::from(z) * i128::from(g)).map_err(|_| "weight product")?);
    }
    let scaled = constant_floor::compute(&products, cfg.output_floor)?;
    let output_limit = 1i128 << (cfg.output_bits - 1);
    let mut output = Vec::with_capacity(n);
    for (&q, &b) in scaled.quotient.iter().zip(beta) {
        let v = i128::from(q) + i128::from(b);
        if v < -output_limit || v >= output_limit {
            return Err("output range");
        }
        output.push(i64::try_from(v).map_err(|_| "output range")?);
    }
    Ok(Row {
        mean,
        divisor,
        correction,
        normalized: division.quotient,
        remainder: division.remainder,
        output,
    })
}

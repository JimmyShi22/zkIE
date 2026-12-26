//! Compile-time numerical configuration for experimental reciprocal LayerNorm.
//! This is an integer Compute interface only. It is not an OpNode proof and
//! must not be used as a substitute for proving the complete LayerNorm.
use super::{reciprocal_compute, reciprocal_strategy, PortPrecisions};
use num_bigint::BigUint;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub features: usize,
    pub ports: PortPrecisions,
    pub normalized_fraction_bits: u8,
    pub normalized_total_bits: u8,
    pub limb_bits: u8,
    pub epsilon_numerator: u64,
    pub epsilon_denominator: u64,
}

/// Conservative, configuration-derived native limb sizes. These bounds
/// select shapes only; the relation must still prove every required range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    pub product_shift: u8,
    pub remainder_limbs: usize,
    pub reciprocal_limbs: usize,
    pub reciprocal_bits: u8,
    pub reciprocal_square_limbs: usize,
    pub squared_deviation_limbs: usize,
    pub variance_limbs: usize,
    pub bound_product_limbs: usize,
    pub target_limbs: usize,
    pub row_square_limbs: usize,
}
pub struct Frozen {
    config: Config,
    row: reciprocal_compute::Config,
    strategy: reciprocal_strategy::Strategy,
}

impl Frozen {
    pub fn new(config: Config) -> Result<Self, &'static str> {
        let p = config.ports;
        for port in [p.x, p.a, p.b, p.gamma, p.beta, p.y] {
            port.validate()?;
        }
        if p.x != p.a
            || p.b.min < 1
            || p.b.max < p.b.min
            || config.features == 0
            || config.features > 4096
            || config.epsilon_numerator == 0
            || config.epsilon_denominator == 0
            || config.limb_bits == 0
            || config.limb_bits > 20
            || config.normalized_total_bits < 2
            || config.normalized_total_bits > 30
            || config.normalized_fraction_bits >= config.normalized_total_bits
            || p.beta.fraction_bits != config.normalized_fraction_bits
            || p.y.fraction_bits != config.normalized_fraction_bits
        {
            return Err("reciprocal instance configuration");
        }
        // Derive the affine range from the enforced normalized, gamma and beta
        // ranges; a host-side output check alone is not a frozen contract.
        let z_abs = 1i128 << (config.normalized_total_bits - 1);
        let gamma_abs = i128::from(p.gamma.min)
            .abs()
            .max(i128::from(p.gamma.max).abs());
        let product_abs = z_abs
            .checked_mul(gamma_abs)
            .ok_or("reciprocal affine overflow")?;
        let scale = 1i128 << p.gamma.fraction_bits;
        let low = (-product_abs).div_euclid(scale) + i128::from(p.beta.min);
        let high = product_abs.div_euclid(scale) + i128::from(p.beta.max);
        const FIELD_HALF: i128 = 9_223_372_034_707_292_160;
        if product_abs > FIELD_HALF
            || low < -FIELD_HALF
            || high > FIELD_HALF
            || low < i128::from(p.y.min)
            || high > i128::from(p.y.max)
        {
            return Err("reciprocal affine output range");
        }
        let span = (i128::from(p.x.max) - i128::from(p.x.min)) as u128;
        let centered_bits = (128 - span.leading_zeros()) as u8 + 1;
        let epsilon_bound = ((BigUint::from(config.epsilon_denominator)
            << (2 * usize::from(p.b.fraction_bits)))
            / BigUint::from(config.epsilon_numerator))
        .sqrt();
        let max_digits = epsilon_bound.to_u64_digits();
        let epsilon_max = match max_digits.as_slice() {
            [] => 0,
            [x] => *x,
            _ => return Err("reciprocal bound overflow"),
        };
        let reciprocal_max = epsilon_max.min(p.b.max as u64);
        if reciprocal_max < p.b.min as u64 || reciprocal_max > u32::MAX as u64 {
            return Err("reciprocal bound");
        }
        let strategy = reciprocal_strategy::select(reciprocal_strategy::Config {
            centered_bits,
            reciprocal_max: reciprocal_max as u32,
            input_fraction_bits: p.x.fraction_bits,
            reciprocal_fraction_bits: p.b.fraction_bits,
            output_fraction_bits: config.normalized_fraction_bits,
            output_bits: config.normalized_total_bits,
        })?;
        let row = reciprocal_compute::Config {
            features: config.features,
            input_fraction_bits: p.x.fraction_bits,
            reciprocal_fraction_bits: p.b.fraction_bits,
            normalized_fraction_bits: config.normalized_fraction_bits,
            weight_fraction_bits: p.gamma.fraction_bits,
            epsilon_numerator: config.epsilon_numerator,
            epsilon_denominator: config.epsilon_denominator,
            input_min: p.x.min,
            input_max: p.x.max,
        };
        Ok(Self {
            config,
            row,
            strategy,
        })
    }
    /// Select per-row limb domains from the configured integer ranges.
    /// The same result applies to each row of every supported token bucket.
    pub fn profile(&self) -> Result<Profile, &'static str> {
        let limb_bits = self.config.limb_bits;
        let c = self.config;
        let p = c.ports;
        let shift =
            p.x.fraction_bits
                .checked_add(p.b.fraction_bits)
                .and_then(|v| v.checked_sub(c.normalized_fraction_bits))
                .filter(|&v| v > 0)
                .ok_or("reciprocal profile precision")?;
        let n = BigUint::from(c.features as u64);
        let span = BigUint::from((i128::from(p.x.max) - i128::from(p.x.min)) as u128);
        let smax = &n * &span * &span;
        let eps =
            (&n * &n * BigUint::from(c.epsilon_numerator)) << (2 * usize::from(p.x.fraction_bits));
        let imax = BigUint::from(c.epsilon_denominator) * &n * &smax + eps;
        let b_epsilon = ((BigUint::from(c.epsilon_denominator)
            << (2 * usize::from(p.b.fraction_bits)))
            / BigUint::from(c.epsilon_numerator))
        .sqrt();
        let bmax = b_epsilon.min(BigUint::from(p.b.max as u64));
        let b2 = &bmax * &bmax;
        let bound = &b2 * &imax;
        let square = &b2 * &smax;
        let target = (&n * &n * BigUint::from(c.epsilon_denominator))
            << (2 * (usize::from(p.x.fraction_bits) + usize::from(p.b.fraction_bits)));
        let count = |v: &BigUint| -> Result<usize, &'static str> {
            usize::try_from(v.bits().max(1))
                .map_err(|_| "reciprocal limb width")
                .map(|n| n.div_ceil(usize::from(limb_bits)))
        };
        Ok(Profile {
            product_shift: shift,
            remainder_limbs: usize::from(shift).div_ceil(usize::from(limb_bits)),
            reciprocal_limbs: count(&bmax)?,
            reciprocal_bits: u8::try_from(bmax.bits()).map_err(|_| "reciprocal width")?,
            reciprocal_square_limbs: count(&b2)?,
            squared_deviation_limbs: count(&smax)?,
            variance_limbs: count(&imax)?,
            bound_product_limbs: count(&bound)?,
            target_limbs: count(&target)?,
            row_square_limbs: count(&square)?,
        })
    }
    /// Canonical instance configuration for future graph compilation. The
    /// enclosing graph must explicitly bind these bytes to its DAG identity.
    pub fn canonical_spec(&self) -> Vec<u8> {
        let mut out = b"tensor-layer-norm-reciprocal-instance-v1".to_vec();
        out.extend_from_slice(&(self.config.features as u64).to_le_bytes());
        out.extend_from_slice(&self.config.epsilon_numerator.to_le_bytes());
        out.extend_from_slice(&self.config.epsilon_denominator.to_le_bytes());
        out.extend([
            self.config.normalized_fraction_bits,
            self.config.normalized_total_bits,
            self.config.limb_bits,
        ]);
        let p = self.config.ports;
        for v in [p.x, p.a, p.b, p.gamma, p.beta, p.y] {
            out.extend([v.fraction_bits, v.total_bits]);
            out.extend_from_slice(&v.min.to_le_bytes());
            out.extend_from_slice(&v.max.to_le_bytes());
            out.extend_from_slice(&v.zero_point.to_le_bytes());
            for name in [
                v.budget.reference,
                v.budget.metric,
                v.budget.aggregation,
                v.budget.domain,
            ] {
                out.extend_from_slice(&(name.len() as u64).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
            }
            out.extend_from_slice(&v.budget.numerator.to_le_bytes());
            out.extend_from_slice(&v.budget.denominator.to_le_bytes());
            out.push(u8::from(v.budget.worst_case));
        }
        match self.strategy {
            reciprocal_strategy::Strategy::Direct(c) => out.extend([0, c.shift]),
            reciprocal_strategy::Strategy::Split(c) => out.extend([1, c.split_bits]),
        }
        out
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn strategy(&self) -> reciprocal_strategy::Strategy {
        self.strategy
    }
    pub fn compute_row(
        &self,
        x: &[i64],
        gamma: &[i64],
        beta: &[i64],
    ) -> Result<reciprocal_compute::Row, &'static str> {
        let p = self.config.ports;
        if gamma.iter().any(|&v| v < p.gamma.min || v > p.gamma.max)
            || beta.iter().any(|&v| v < p.beta.min || v > p.beta.max)
        {
            return Err("reciprocal affine input range");
        }
        let row = reciprocal_compute::compute(self.row, x, gamma, beta)?;
        let bound = 1i64 << (self.config.normalized_total_bits - 1);
        if row.mean < p.a.min
            || row.mean > p.a.max
            || row.reciprocal < p.b.min as u64
            || row.reciprocal > p.b.max as u64
            || row.normalized.iter().any(|&v| v < -bound || v >= bound)
            || row.output.iter().any(|&v| v < p.y.min || v > p.y.max)
        {
            return Err("reciprocal output range");
        }
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::op_node::layer_norm::{PortBudget, PortPrecision};
    fn port(fraction_bits: u8, total_bits: u8, min: i64, max: i64) -> PortPrecision {
        PortPrecision {
            fraction_bits,
            total_bits,
            min,
            max,
            zero_point: 0,
            budget: PortBudget {
                reference: "experimental",
                metric: "absolute",
                aggregation: "element",
                domain: "bounded inputs",
                numerator: 1,
                denominator: 1,
                worst_case: false,
            },
        }
    }
    fn cfg(fx: u8, fb: u8, width: u8, bmax: i64) -> Config {
        let bound = 1i64 << (width - 1);
        let x = port(fx, width, -bound, bound - 1);
        let p = port(12, 14, -(1 << 13), (1 << 13) - 1);
        let output = port(12, 21, -(1 << 20), (1 << 20) - 1);
        Config {
            features: 768,
            ports: PortPrecisions {
                x,
                a: x,
                b: port(fb, 29, 1, bmax),
                gamma: p,
                beta: p,
                y: output,
            },
            normalized_fraction_bits: 12,
            normalized_total_bits: 18,
            limb_bits: 20,
            epsilon_numerator: 1,
            epsilon_denominator: 100000,
        }
    }
    #[test]
    fn two_instances_share_compute_and_choose_from_certified_bounds() {
        let low = Frozen::new(cfg(12, 12, 13, 1295268)).unwrap();
        let high = Frozen::new(cfg(51, 19, 58, 165794422)).unwrap();
        assert_ne!(low.canonical_spec(), high.canonical_spec());
        let lp = low.profile().unwrap();
        let hp = high.profile().unwrap();
        assert_eq!((lp.product_shift, hp.product_shift), (12, 58));
        assert_eq!((lp.remainder_limbs, hp.remainder_limbs), (1, 3));
        assert!(lp.squared_deviation_limbs < hp.squared_deviation_limbs);
        assert!(lp.variance_limbs < hp.variance_limbs);
        assert!(lp.bound_product_limbs < hp.bound_product_limbs);
        let mut bad = cfg(51, 19, 58, 165794422);
        bad.limb_bits = 0;
        assert!(Frozen::new(bad).is_err());
        let mut bad = cfg(12, 12, 13, 1295268);
        bad.ports.y.min = -1;
        assert!(Frozen::new(bad).is_err());
        let mut bad = cfg(12, 12, 13, 1295268);
        bad.ports.gamma = port(12, 22, -(1 << 20), (1 << 20) - 1);
        assert!(Frozen::new(bad).is_err());
        let mut changed = cfg(12, 12, 13, 1295268);
        changed.epsilon_numerator = 2;
        assert_ne!(
            low.canonical_spec(),
            Frozen::new(changed).unwrap().canonical_spec()
        );
        assert!(matches!(
            low.strategy(),
            reciprocal_strategy::Strategy::Direct(_)
        ));
        assert!(matches!(
            high.strategy(),
            reciprocal_strategy::Strategy::Split(_)
        ));
        for (f, node) in [(12, low), (51, high)] {
            let mut x = vec![0; 768];
            x[0] = 1i64 << (f - 1);
            x[1] = -(1i64 << (f - 1));
            let row = node
                .compute_row(&x, &vec![4096; 768], &vec![0; 768])
                .unwrap();
            assert_eq!(row.mean, 0);
            assert!(row.reciprocal > 0);
            assert!(row.output[0] > 0);
            assert!(row.output[1] < 0);
        }
        assert!(Frozen::new(cfg(51, 19, 62, 165794422)).is_err());
    }
}

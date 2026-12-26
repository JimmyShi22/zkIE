//! Checked nonnegative limb arithmetic and carry traces.
//! These routines construct and check integer witnesses; they do not prove or
//! authenticate any values. A caller must constrain every digit and carry,
//! and bind the complete trace to its surrounding proof.
const CENTER: u128 = ((1u128 << 64) - (1u128 << 32)) / 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub limb_bits: u8,
    pub max_limbs: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductTrace {
    pub digits: Vec<u64>,
    /// One carry before every column, followed by the final carry.
    pub carries: Vec<u64>,
}
impl Config {
    pub fn validate(self) -> Result<(), &'static str> {
        if self.limb_bits == 0 || self.limb_bits > 24 || self.max_limbs == 0 || self.max_limbs > 64
        {
            return Err("limb configuration");
        }
        let m = (1u128 << self.limb_bits) - 1;
        let k = self.max_limbs as u128;
        if k * m * m + k * m >= CENTER {
            return Err("limb field capacity");
        }
        Ok(())
    }
    fn check(self, a: &[u64]) -> Result<(), &'static str> {
        self.validate()?;
        if a.is_empty()
            || a.len() > self.max_limbs
            || a.iter().any(|&x| x >= 1u64 << self.limb_bits)
        {
            return Err("limb input range");
        }
        Ok(())
    }
}
/// Returns little-endian product digits and a complete nonnegative carry trace.
pub fn multiply(config: Config, a: &[u64], b: &[u64]) -> Result<ProductTrace, &'static str> {
    config.check(a)?;
    config.check(b)?;
    let n = a.len().checked_add(b.len()).ok_or("limb shape")?;
    let base = 1u128 << config.limb_bits;
    let mut digits = Vec::with_capacity(n);
    let mut carries = Vec::with_capacity(n + 1);
    carries.push(0);
    let mut carry = 0u128;
    for column in 0..n {
        let mut total = carry;
        for (i, &left) in a.iter().enumerate() {
            if let Some(j) = column.checked_sub(i) {
                if j < b.len() {
                    total += u128::from(left) * u128::from(b[j]);
                }
            }
        }
        if total >= CENTER {
            return Err("limb field capacity");
        }
        digits.push((total % base) as u64);
        carry = total / base;
        carries.push(u64::try_from(carry).map_err(|_| "limb carry")?);
    }
    if carry != 0 {
        return Err("limb overflow");
    }
    Ok(ProductTrace { digits, carries })
}
/// Validates every column as an integer equality, not a modular equality.
pub fn check_product(
    config: Config,
    a: &[u64],
    b: &[u64],
    trace: &ProductTrace,
) -> Result<(), &'static str> {
    config.check(a)?;
    config.check(b)?;
    let n = a.len().checked_add(b.len()).ok_or("limb shape")?;
    if trace.digits.len() != n
        || trace.carries.len() != n + 1
        || trace.carries[0] != 0
        || trace.carries[n] != 0
    {
        return Err("limb trace shape");
    }
    let base = 1u128 << config.limb_bits;
    let max_carry = config.max_limbs as u128 * (base - 1);
    for column in 0..n {
        if u128::from(trace.digits[column]) >= base
            || u128::from(trace.carries[column]) > max_carry
            || u128::from(trace.carries[column + 1]) > max_carry
        {
            return Err("limb trace range");
        }
        let mut total = u128::from(trace.carries[column]);
        for (i, &left) in a.iter().enumerate() {
            if let Some(j) = column.checked_sub(i) {
                if j < b.len() {
                    total += u128::from(left) * u128::from(b[j]);
                }
            }
        }
        let right = u128::from(trace.digits[column]) + base * u128::from(trace.carries[column + 1]);
        if total >= CENTER || right >= CENTER || total != right {
            return Err("limb carry relation");
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn product_carries_match_integer_and_reject_tampering() {
        let c = Config {
            limb_bits: 20,
            max_limbs: 16,
        };
        let base = 1u128 << 20;
        for a in [0u128, 1, base - 1, base, base * base - 1, (1u128 << 60) - 1] {
            for b in [0u128, 1, base - 1, base + 1, (1u128 << 50) - 1] {
                let split = |n: u128| {
                    vec![
                        (n % base) as u64,
                        ((n / base) % base) as u64,
                        ((n / base / base) % base) as u64,
                    ]
                };
                let av = split(a);
                let bv = split(b);
                let t = multiply(c, &av, &bv).unwrap();
                check_product(c, &av, &bv, &t).unwrap();
                let actual = t
                    .digits
                    .iter()
                    .rev()
                    .fold(0u128, |v, &d| v * base + u128::from(d));
                assert_eq!(actual, a * b);
                let mut bad = t.clone();
                bad.carries[1] += 1;
                assert!(check_product(c, &av, &bv, &bad).is_err());
            }
        }
    }
    #[test]
    fn larger_than_u128_remains_checked_by_columns() {
        let c = Config {
            limb_bits: 20,
            max_limbs: 16,
        };
        let a = vec![(1 << 20) - 1; 10];
        let b = vec![(1 << 20) - 1; 10];
        let mut t = multiply(c, &a, &b).unwrap();
        check_product(c, &a, &b, &t).unwrap();
        t.digits[8] ^= 1;
        assert!(check_product(c, &a, &b, &t).is_err());
        assert!(Config {
            limb_bits: 25,
            max_limbs: 16
        }
        .validate()
        .is_err());
    }
}

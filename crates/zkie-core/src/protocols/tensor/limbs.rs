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
/// Nonnegative difference digits and per-column borrow bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DifferenceTrace {
    pub digits: Vec<u64>,
    pub borrows: Vec<u8>,
}
/// Compute a-b. Inputs use fixed little-endian limbs; underflow is rejected.
pub fn subtract(config: Config, a: &[u64], b: &[u64]) -> Result<DifferenceTrace, &'static str> {
    config.check(a)?;
    config.check(b)?;
    let n = a.len().max(b.len());
    let base = 1i128 << config.limb_bits;
    let mut digits = Vec::with_capacity(n);
    let mut borrows = Vec::with_capacity(n + 1);
    borrows.push(0);
    let mut borrow = 0i128;
    for i in 0..n {
        let mut value =
            i128::from(*a.get(i).unwrap_or(&0)) - i128::from(*b.get(i).unwrap_or(&0)) - borrow;
        borrow = if value < 0 {
            value += base;
            1
        } else {
            0
        };
        digits.push(value as u64);
        borrows.push(borrow as u8);
    }
    if borrow != 0 {
        return Err("limb underflow");
    }
    Ok(DifferenceTrace { digits, borrows })
}
/// Check integer borrow relations; no result is authenticated by this function.
pub fn check_difference(
    config: Config,
    a: &[u64],
    b: &[u64],
    trace: &DifferenceTrace,
) -> Result<(), &'static str> {
    config.check(a)?;
    config.check(b)?;
    let n = a.len().max(b.len());
    if trace.digits.len() != n
        || trace.borrows.len() != n + 1
        || trace.borrows[0] != 0
        || trace.borrows[n] != 0
    {
        return Err("limb difference shape");
    }
    let base = 1u128 << config.limb_bits;
    for i in 0..n {
        if u128::from(trace.digits[i]) >= base || trace.borrows[i] > 1 || trace.borrows[i + 1] > 1 {
            return Err("limb difference range");
        }
        let left = u128::from(*a.get(i).unwrap_or(&0)) + base * u128::from(trace.borrows[i + 1]);
        let right = u128::from(*b.get(i).unwrap_or(&0))
            + u128::from(trace.borrows[i])
            + u128::from(trace.digits[i]);
        if left >= CENTER || right >= CENTER || left != right {
            return Err("limb borrow relation");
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
    fn borrow_trace_checks_comparison_and_underflow() {
        let c = Config {
            limb_bits: 20,
            max_limbs: 16,
        };
        let a = [0, 0, 2];
        let b = [1, 1];
        let trace = subtract(c, &a, &b).unwrap();
        assert_eq!(trace.digits, vec![(1 << 20) - 1, (1 << 20) - 2, 1]);
        check_difference(c, &a, &b, &trace).unwrap();
        let mut wrong = trace.clone();
        wrong.borrows[1] = 0;
        assert!(check_difference(c, &a, &b, &wrong).is_err());
        assert_eq!(subtract(c, &b, &a), Err("limb underflow"));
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

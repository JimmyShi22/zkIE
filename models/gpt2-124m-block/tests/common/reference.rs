use zkie_gpt2_124m_block::{Config, FEATURES};
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ln1Row {
    pub a: i128,
    pub ra: u128,
    pub q: u128,
    pub r: u128,
    pub d: u128,
    pub l: u128,
    pub b: u128,
    pub u: u128,
    pub z: Vec<i128>,
    pub y: Vec<i128>,
}
pub fn floor_div(n: i128, d: i128) -> Result<(i128, i128), &'static str> {
    if d <= 0 {
        return Err("divisor");
    }
    Ok((n.div_euclid(d), n.rem_euclid(d)))
}
fn isqrt(n: u128) -> u128 {
    let (mut lo, mut hi) = (0u128, 1u128 << 64);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if mid.checked_mul(mid).is_some_and(|v| v <= n) {
            lo = mid
        } else {
            hi = mid
        }
    }
    lo
}
pub fn compute_row(
    x: &[i128],
    gamma: &[i128],
    beta: &[i128],
    c: Config,
) -> Result<Ln1Row, &'static str> {
    if x.len() != FEATURES || gamma.len() != FEATURES || beta.len() != FEATURES {
        return Err("shape");
    }
    if c.epsilon == 0 || c.target == 0 || c.l_min == 0 {
        return Err("configuration");
    }
    let sum = x
        .iter()
        .try_fold(0i128, |a, &v| a.checked_add(v).ok_or("overflow"))?;
    let (a, ra) = floor_div(sum, FEATURES as i128)?;
    let mut q = c.epsilon;
    for &x in x {
        let v = x.checked_sub(a).ok_or("overflow")?;
        let square = v.checked_mul(v).ok_or("overflow")?;
        q = q.checked_add(square as u128).ok_or("overflow")?;
    }
    let r = isqrt(q);
    let d = q - r * r;
    let l = (r.checked_add(1).ok_or("overflow")?).max(c.l_min);
    let b = c.target / l;
    let u = c.target % l;
    if b == 0 {
        return Err("zero scale");
    }
    let b = i128::try_from(b).map_err(|_| "overflow")?;
    let divisor = 1i128
        .checked_shl(c.k)
        .filter(|v| *v > 0)
        .ok_or("precision")?;
    let affine_shift =
        c.fg.checked_add(c.fx)
            .and_then(|v| v.checked_add(c.fb))
            .and_then(|v| v.checked_sub(c.k))
            .and_then(|v| v.checked_sub(c.fy))
            .ok_or("precision")?;
    let affine_divisor = 1i128
        .checked_shl(affine_shift)
        .filter(|v| *v > 0)
        .ok_or("precision")?;
    let mut z = Vec::with_capacity(FEATURES);
    let mut y = Vec::with_capacity(FEATURES);
    for ((&value, &g), &bias) in x.iter().zip(gamma).zip(beta) {
        let num = value
            .checked_sub(a)
            .and_then(|v| v.checked_mul(b))
            .ok_or("overflow")?;
        let rounding_bias = if c.requantization
            == zkie_core::protocols::division::constant_floor::Rounding::Floor
        {
            0
        } else {
            divisor / 2
        };
        let zi = floor_div(num + rounding_bias, divisor)?.0;
        let gn = g.checked_mul(zi).ok_or("overflow")?;
        let yi = floor_div(
            gn + if c.requantization
                == zkie_core::protocols::division::constant_floor::Rounding::Floor
            {
                0
            } else {
                affine_divisor / 2
            },
            affine_divisor,
        )?
        .0
        .checked_add(bias)
        .ok_or("overflow")?;
        z.push(zi);
        y.push(yi);
    }
    Ok(Ln1Row {
        a,
        ra: ra as u128,
        q,
        r,
        d,
        l,
        b: b as u128,
        u,
        z,
        y,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q8_constants_follow_scales() {
        let numerator = 768u128 * (1u128 << 16);
        let q = numerator / 100000;
        let rem = numerator % 100000;
        assert_eq!(
            q + u128::from(2 * rem > 100000 || (2 * rem == 100000 && q % 2 == 1)),
            503
        );
        assert_eq!(isqrt(768u128 * (1u128 << 32)), 1816186);
    }
    #[test]
    fn signed_floor() {
        for (n, d, q, r) in [
            (-7, 3, -3, 2),
            (-6, 3, -2, 0),
            (-1, 3, -1, 2),
            (0, 3, 0, 0),
            (7, 3, 2, 1),
        ] {
            assert_eq!(floor_div(n, d).unwrap(), (q, r));
        }
        assert!(floor_div(1, 0).is_err());
    }
    #[test]
    fn sqrt_neighbors() {
        for q in 0..1000u128 {
            let r = isqrt(q);
            assert!(r * r <= q);
            assert!((r + 1) * (r + 1) > q);
        }
    }
    #[test]
    fn nondefault_normalization_shift_is_rescaled() {
        let mut x = vec![0; FEATURES];
        x[0] = 256;
        let gamma = vec![256; FEATURES];
        let beta = vec![0; FEATURES];
        let c = Config {
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
            requantization: zkie_core::protocols::division::constant_floor::Rounding::Floor,
            fx: 8,
            input_bits: 12,
            sqrt_bits: 40,
            fg: 8,
            fb: 8,
            fy: 8,
            k: 7,
            epsilon: 503,
            target: 1816186,
            l_min: 64,
        };
        let row = compute_row(&x, &gamma, &beta, c).unwrap();
        for i in 0..FEATURES {
            assert_eq!(row.y[i], (gamma[i] * row.z[i]).div_euclid(512));
        }
    }
    #[test]
    fn errors() {
        let c = Config {
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
            requantization: zkie_core::protocols::division::constant_floor::Rounding::Floor,
            fx: 8,
            input_bits: 12,
            sqrt_bits: 40,
            fg: 8,
            fb: 8,
            fy: 8,
            k: 8,
            epsilon: 503,
            target: 1816186,
            l_min: 64,
        };
        assert!(compute_row(&[], &[], &[], c).is_err());
        let mut bad = c;
        bad.l_min = 0;
        assert!(compute_row(
            &vec![0; FEATURES],
            &vec![0; FEATURES],
            &vec![0; FEATURES],
            bad
        )
        .is_err());
    }
}

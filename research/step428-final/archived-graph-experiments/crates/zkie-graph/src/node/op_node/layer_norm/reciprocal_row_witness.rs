//! Deterministic experimental row-witness generation; not a proof.
use super::{reciprocal_compute, reciprocal_instance::Frozen, reciprocal_row_plan};
use num_bigint::BigUint;
fn digits(x: &BigUint, n: usize, w: u8) -> Result<Vec<i64>, &'static str> {
    if x.bits() > (n * usize::from(w)) as u64 {
        return Err("witness digit width");
    }
    let mask = (BigUint::from(1u8) << w) - BigUint::from(1u8);
    Ok((0..n)
        .map(|i| {
            ((x >> (i * usize::from(w))) & &mask)
                .to_u64_digits()
                .first()
                .copied()
                .unwrap_or(0) as i64
        })
        .collect())
}
fn mult(a: &[i64], b: &[i64], w: u8) -> Result<(Vec<i64>, Vec<i64>), &'static str> {
    let base = 1i128 << w;
    let mut carry = 0i128;
    let (mut out, mut cs) = (Vec::new(), Vec::new());
    for col in 0..a.len() + b.len() {
        let mut x = carry;
        for i in 0..a.len() {
            if col >= i && col - i < b.len() {
                x = x
                    .checked_add(i128::from(a[i]) * i128::from(b[col - i]))
                    .ok_or("witness multiplication")?;
            }
        }
        if x < 0 {
            return Err("witness unsigned multiplication");
        }
        out.push((x % base) as i64);
        carry = x / base;
        if col + 1 < a.len() + b.len() {
            cs.push(i64::try_from(carry).map_err(|_| "witness carry")?);
        }
    }
    if carry != 0 {
        return Err("witness multiplication overflow");
    }
    Ok((out, cs))
}
fn subtract(a: &[i64], b: &[i64], w: u8) -> Result<(Vec<i64>, Vec<i64>), &'static str> {
    if a.len() != b.len() {
        return Err("witness subtraction shape");
    }
    let base = 1i64 << w;
    let mut borrow = 0;
    let (mut out, mut cs) = (Vec::new(), Vec::new());
    for i in 0..a.len() {
        let x = a[i] - b[i] - borrow;
        borrow = i64::from(x < 0);
        out.push(x + borrow * base);
        if i + 1 < a.len() {
            cs.push(borrow);
        }
    }
    if borrow != 0 {
        return Err("witness subtraction underflow");
    }
    Ok((out, cs))
}
fn increment(a: &[i64], w: u8) -> Result<Vec<i64>, &'static str> {
    let base = 1i64 << w;
    let mut carry = 1;
    let mut v = Vec::new();
    for &x in a.iter().take(a.len().saturating_sub(1)) {
        carry = (x + carry) / base;
        v.push(carry);
    }
    if a.last().copied().ok_or("witness empty")? + carry >= base {
        return Err("witness increment overflow");
    }
    Ok(v)
}
fn narrow(x: i128) -> Result<i64, &'static str> {
    i64::try_from(x).map_err(|_| "witness signed overflow")
}
/// Returns the row Compute result and row-plan terminals in plan order.
pub fn compute(
    instance: &Frozen,
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
) -> Result<(reciprocal_compute::Row, Vec<i64>), &'static str> {
    let terminal_count = reciprocal_row_plan::build(instance)?.terminals.len();
    compute_with_terminal_count(instance, x, gamma, beta, terminal_count)
}

pub(crate) fn compute_with_terminal_count(
    instance: &Frozen,
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
    terminal_count: usize,
) -> Result<(reciprocal_compute::Row, Vec<i64>), &'static str> {
    let c = instance.config();
    let p = instance.profile()?;
    let row = instance.compute_row(x, gamma, beta)?;
    let (n, w, base) = (c.features, c.limb_bits, 1i128 << c.limb_bits);
    let (r, bn, sn, vn, on) = (
        p.remainder_limbs,
        p.reciprocal_limbs,
        p.squared_deviation_limbs,
        p.variance_limbs,
        p.row_square_limbs,
    );
    let (sqn, pn) = (2 * bn, 2 * bn + vn);
    let mut s = BigUint::from(0u8);
    for &v in x {
        let d = i128::from(v) - i128::from(row.mean);
        let z = BigUint::from(d.unsigned_abs());
        s += &z * &z;
    }
    let nn = BigUint::from(n as u64);
    let ra = BigUint::from(row.mean_remainder);
    let ns = &nn * &s;
    let ra2 = &ra * &ra;
    if ns < ra2 {
        return Err("witness variance");
    }
    let variance = BigUint::from(c.epsilon_denominator) * (ns - ra2)
        + ((&nn * &nn * BigUint::from(c.epsilon_numerator))
            << (2 * usize::from(c.ports.x.fraction_bits)));
    let target = (&nn * &nn * BigUint::from(c.epsilon_denominator))
        << (2 * (usize::from(c.ports.x.fraction_bits) + usize::from(c.ports.b.fraction_bits)));
    let b = BigUint::from(row.reciprocal);
    let one = BigUint::from(1u8);
    if b < one {
        return Err("witness positive reciprocal");
    }
    let bd = digits(&b, bn, w)?;
    let bp = digits(&(&b + &one), bn, w)?;
    let bm = digits(&(&b - &one), bn, w)?;
    let sd = digits(&s, sn, w)?;
    let iv = digits(&variance, vn, w)?;
    let (sq, sc) = mult(&bd, &bd, w)?;
    let (sq2, sc2) = mult(&bp, &bp, w)?;
    let (lo, lc) = mult(&sq, &iv, w)?;
    let (hi, hc) = mult(&sq2, &iv, w)?;
    let (lg, lb) = subtract(&digits(&target, pn, w)?, &lo, w)?;
    let (ug, ub) = subtract(&hi, &digits(&(&target + &one), pn, w)?, w)?;
    let inc = increment(&bd, w)?;
    let preinc = increment(&bm, w)?;
    let coefficient = BigUint::from(n as u64) * BigUint::from(c.epsilon_denominator);
    let coef = digits(
        &coefficient,
        (coefficient.bits().max(1) as usize).div_ceil(usize::from(w)),
        w,
    )?;
    let constant = digits(
        &((&nn * &nn * BigUint::from(c.epsilon_numerator))
            << (2 * usize::from(c.ports.x.fraction_bits))),
        vn,
        w,
    )?;
    let mut vc = Vec::new();
    let mut carry = 0i128;
    let ra_i = i128::from(row.mean_remainder);
    for col in 0..vn {
        let mut t = carry + i128::from(constant[col]) - i128::from(iv[col]);
        for k in 0..sn {
            if col >= k && col - k < coef.len() {
                t = t
                    .checked_add(i128::from(sd[k]) * i128::from(coef[col - k]))
                    .ok_or("witness variance carry")?;
            }
        }
        if col == 0 {
            t = t
                .checked_sub(
                    i128::from(c.epsilon_denominator)
                        .checked_mul(ra_i * ra_i)
                        .ok_or("witness variance carry")?,
                )
                .ok_or("witness variance carry")?;
        }
        if t.rem_euclid(base) != 0 {
            return Err("witness variance relation");
        }
        carry = t.div_euclid(base);
        if col + 1 < vn {
            vc.push(narrow(carry)?);
        }
    }
    if carry != 0 {
        return Err("witness variance final carry");
    }
    let st = reciprocal_compute::limb_statistics(&row, p.product_shift, w)?;
    let mut stats = vec![i128::try_from(st.quotient_square_sum).map_err(|_| "witness statistic")?];
    stats.extend(st.quotient_remainder_sums.iter().copied());
    for i in 0..r {
        for j in i..r {
            stats.push(
                i128::try_from(st.remainder_product_sums[i][j]).map_err(|_| "witness statistic")?,
            );
        }
    }
    let mut ds = Vec::new();
    for &v in &stats {
        let sign = if v < 0 { -1 } else { 1 };
        ds.push(
            digits(&BigUint::from(v.unsigned_abs()), 3, w)?
                .into_iter()
                .map(|x| x * sign)
                .collect::<Vec<_>>(),
        );
    }
    let output = digits(&(&b * &b * &s), on, w)?;
    let mut columns = vec![Vec::<i128>::new(); on];
    let mut term = |i: usize, offset: usize| -> Result<(), &'static str> {
        for d in 0..3 {
            let bit = offset + usize::from(w) * d;
            let col = bit / usize::from(w);
            if col >= on {
                return Err("witness square width");
            }
            columns[col].push(i128::from(ds[i][d]) * (1i128 << (bit % usize::from(w))));
        }
        Ok(())
    };
    let shift = usize::from(p.product_shift);
    term(0, 2 * shift)?;
    for k in 0..r {
        term(1 + k, shift + 1 + usize::from(w) * k)?;
    }
    let triangle = |a: usize, b: usize| {
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        1 + r + a * r - a * a.saturating_sub(1) / 2 + (b - a)
    };
    for i in 0..r {
        for j in 0..r {
            term(triangle(i, j), usize::from(w) * (i + j))?;
        }
    }
    let mut rc = Vec::new();
    carry = 0;
    for col in 0..on {
        let mut t = carry - i128::from(output[col]);
        for &v in &columns[col] {
            t = t.checked_add(v).ok_or("witness square carry")?;
        }
        if t.rem_euclid(base) != 0 {
            return Err("witness square relation");
        }
        carry = t.div_euclid(base);
        if col + 1 < on {
            rc.push(narrow(carry)?);
        }
    }
    if carry != 0 {
        return Err("witness square final carry");
    }
    let (product, square_carries) = mult(&sq, &sd, w)?;
    if product.len() < on || product[..on] != output || product[on..].iter().any(|&v| v != 0) {
        return Err("witness square product");
    }
    let mean_bits = (usize::BITS - (n - 1).leading_zeros()) as usize;
    let guard = row
        .mean_remainder
        .checked_add((1u64 << mean_bits) - (n as u64))
        .ok_or("witness mean guard")?;
    let mut out = vec![i64::try_from(row.reciprocal).map_err(|_| "witness reciprocal")?];
    out.extend(bp);
    out.extend(iv);
    out.extend(sq);
    out.extend(sq2);
    out.extend(lo);
    out.extend(hi);
    out.extend(sc);
    out.extend(sc2);
    out.extend(lc);
    out.extend(hc);
    out.extend(lg);
    out.extend(ug);
    out.extend(lb);
    out.extend(ub);
    out.extend(inc);
    out.extend(bm);
    out.extend(preinc);
    out.extend(sd);
    out.push(i64::try_from(row.mean_remainder).map_err(|_| "witness mean")?);
    out.extend(vc);
    out.push(i64::try_from(guard).map_err(|_| "witness mean guard")?);
    for &v in &stats {
        out.push(narrow(v)?);
    }
    for v in ds {
        out.extend(v);
    }
    out.extend(output);
    out.extend(rc);
    out.extend(square_carries);
    if out.len() != terminal_count {
        return Err("witness terminal shape");
    }
    let _ = sqn;
    Ok((row, out))
}

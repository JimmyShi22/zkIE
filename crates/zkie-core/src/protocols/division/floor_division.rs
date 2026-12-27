//! Integer witness calculation shared independently of Graph.
pub const N: usize = 0;
pub const D: usize = 1;
pub const Q: usize = 2;
pub const R: usize = 3;
pub const DQ: usize = 4;
pub const SLACK: usize = 5;
pub const COUNT: usize = 6;
pub const NUMERATOR: usize = N;
pub const DENOMINATOR: usize = D;
pub const QUOTIENT: usize = Q;
pub const RANGES: [(usize, i64, u8); COUNT] = [
    (N, -(1i64 << 43), 44),
    (D, 1, 20),
    (Q, -(1i64 << 23), 24),
    (R, 0, 20),
    (DQ, -(1i64 << 43), 44),
    (SLACK, 0, 20),
];

pub fn ranges(denominator_bits: u8) -> Result<[(usize, i64, u8); COUNT], &'static str> {
    if denominator_bits == 0 || denominator_bits > 30 {
        return Err("denominator width");
    }
    Ok([
        (N, -(1i64 << 43), 44),
        (D, 1, denominator_bits),
        (Q, -(1i64 << 23), 24),
        (R, 0, denominator_bits),
        (DQ, -(1i64 << 43), 44),
        (SLACK, 0, denominator_bits),
    ])
}
pub struct Witness {
    pub columns: Vec<Vec<i64>>,
}
pub fn compute(n: &[i64], d: &[i64]) -> Result<Witness, &'static str> {
    compute_with_bits(n, d, 20)
}
pub fn compute_with_bits(
    n: &[i64],
    d: &[i64],
    denominator_bits: u8,
) -> Result<Witness, &'static str> {
    let ranges_config = ranges(denominator_bits)?;
    if crate::protocols::shape::Shape::from_lanes(n.len()).is_err() || d.len() != n.len() {
        return Err("shape");
    }
    let mut out = vec![Vec::with_capacity(n.len()); COUNT];
    for (&n, &d) in n.iter().zip(d) {
        if !(-(1i64 << 43)..(1i64 << 43)).contains(&n)
            || !(1..=(1i64 << denominator_bits)).contains(&d)
        {
            return Err("input range");
        }
        let q = n.div_euclid(d);
        let r = n.rem_euclid(d);
        if !(-(1i64 << 23)..(1i64 << 23)).contains(&q) {
            return Err("quotient range");
        }
        let dq = d.checked_mul(q).ok_or("overflow")?;
        let slack = d - r - 1;
        for (c, v) in out.iter_mut().zip([n, d, q, r, dq, slack]) {
            c.push(v);
        }
    }
    for &(i, min, width) in &ranges_config {
        let lo = min as i128;
        let hi = lo + (1i128 << width);
        if out[i]
            .iter()
            .any(|&v| (v as i128) < lo || (v as i128) >= hi)
        {
            return Err("witness range");
        }
    }
    Ok(Witness { columns: out })
}

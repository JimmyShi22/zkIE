//! Integer witness calculation shared independently of Graph.
pub const N: usize = 0;
pub const D: usize = 1;
pub const Q: usize = 2;
pub const R: usize = 3;
pub const H: usize = 4;
pub const P: usize = 5;
pub const CP: usize = 6;
pub const CM: usize = 7;
pub const AP: usize = 8;
pub const AM: usize = 9;
pub const FP: usize = 10;
pub const FM: usize = 11;
pub const DQ: usize = 12;
pub const COUNT: usize = 13;
pub const NUMERATOR_COLUMN: usize = N;
pub const DENOMINATOR_COLUMN: usize = D;
pub const QUOTIENT_COLUMN: usize = Q;
pub const RANGE: [(usize, i64, u8); 13] = [
    (N, -(1i64 << 35), 36),
    (D, 1, 20),
    (Q, -(1i64 << 15), 16),
    (R, -(1i64 << 20), 21),
    (H, -(1i64 << 14), 15),
    (P, 0, 1),
    (CP, 0, 22),
    (CM, 0, 22),
    (AP, -1, 22),
    (AM, -1, 22),
    (FP, 0, 22),
    (FM, 0, 22),
    (DQ, -(1i64 << 35), 36),
];

pub struct Witness {
    pub columns: Vec<Vec<i64>>,
}
pub fn compute(n: &[i64], d: &[i64]) -> Result<Witness, &'static str> {
    if n.len() != 256 || d.len() != 256 {
        return Err("shape");
    }
    let mut columns = vec![Vec::with_capacity(256); COUNT];
    for (&n, &d) in n.iter().zip(d) {
        if !(-(1i64 << 35)..(1i64 << 35)).contains(&n) || !(1..=(1i64 << 20)).contains(&d) {
            return Err("input range");
        }
        let floor = n.div_euclid(d);
        let rem = n.rem_euclid(d);
        let q = if rem > d - rem || (rem == d - rem && floor.rem_euclid(2) != 0) {
            floor + 1
        } else {
            floor
        };
        if !(-(1i64 << 15)..(1i64 << 15)).contains(&q) {
            return Err("quotient range");
        }
        let dq = d * q;
        let r = n - dq;
        let h = q.div_euclid(2);
        let p = q.rem_euclid(2);
        let cp = d + 2 * r;
        let cm = d - 2 * r;
        let ap = cp - 1;
        let am = cm - 1;
        let values = [n, d, q, r, h, p, cp, cm, ap, am, p * ap, p * am, dq];
        for (column, value) in columns.iter_mut().zip(values) {
            column.push(value);
        }
    }
    Ok(Witness { columns })
}

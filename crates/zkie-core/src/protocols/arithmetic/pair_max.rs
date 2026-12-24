//! Integer witness calculation shared independently of Graph.
pub const A: usize = 0;
pub const B: usize = 1;
pub const D: usize = 2;
pub const FLAG: usize = 3;
pub const OTHER: usize = 4;
pub const ND: usize = 5;
pub const POS: usize = 6;
pub const NEG: usize = 7;
pub const Y: usize = 8;
pub const COUNT: usize = 9;
pub const LEFT: usize = A;
pub const RIGHT: usize = B;
pub const OUTPUT: usize = Y;
pub const RANGES: [(usize, i64, u8); 5] = [
    (A, -(1 << 30), 31),
    (B, -(1 << 30), 31),
    (FLAG, 0, 1),
    (POS, 0, 31),
    (NEG, 0, 31),
];

pub struct Witness {
    pub columns: Vec<Vec<i64>>,
}
pub fn compute(a: &[i64], b: &[i64]) -> Result<Witness, &'static str> {
    if crate::protocols::shape::Shape::from_lanes(a.len()).is_err() || b.len() != a.len() {
        return Err("shape");
    }
    let mut columns = vec![Vec::with_capacity(a.len()); COUNT];
    for (&a, &b) in a.iter().zip(b) {
        if !(-(1 << 30)..(1 << 30)).contains(&a) || !(-(1 << 30)..(1 << 30)).contains(&b) {
            return Err("input range");
        }
        let d = a - b;
        let flag = i64::from(d >= 0);
        let other = 1 - flag;
        let nd = -d - 1;
        let pos = flag * d;
        let neg = other * nd;
        for (c, v) in columns
            .iter_mut()
            .zip([a, b, d, flag, other, nd, pos, neg, b + pos])
        {
            c.push(v);
        }
    }
    Ok(Witness { columns })
}

//! Integer witness calculation shared independently of Graph.
pub const T: usize = 0;
pub const S: usize = 1;
pub const S2: usize = 2;
pub const LOW: usize = 3;
pub const HIGH: usize = 4;
pub const COUNT: usize = 5;
pub const RADICAND_COLUMN: usize = T;
pub const ROOT_COLUMN: usize = S;
pub const RANGE: [(usize, i64, u8); 5] = [
    (T, 0, 40),
    (S, 0, 20),
    (S2, 0, 40),
    (LOW, 0, 21),
    (HIGH, 0, 21),
];

/// Per-instance unsigned radicand and witness widths.
pub fn ranges(input_bits: u8) -> Result<[(usize, i64, u8); 5], &'static str> {
    if input_bits == 0 || input_bits > 60 || input_bits % 2 != 0 {
        return Err("sqrt width");
    }
    let root = input_bits / 2;
    Ok([
        (T, 0, input_bits),
        (S, 0, root),
        (S2, 0, input_bits),
        (LOW, 0, root + 1),
        (HIGH, 0, root + 1),
    ])
}
pub struct Witness {
    pub columns: Vec<Vec<i64>>,
}
pub fn compute(values: &[i64]) -> Result<Witness, &'static str> {
    compute_with_bits(values, 40)
}
pub fn compute_with_bits(values: &[i64], input_bits: u8) -> Result<Witness, &'static str> {
    ranges(input_bits)?;
    if crate::protocols::shape::Shape::from_lanes(values.len()).is_err() {
        return Err("shape");
    }
    let mut columns = vec![Vec::with_capacity(values.len()); COUNT];
    for &t in values {
        if !(0..(1i64 << input_bits)).contains(&t) {
            return Err("input range");
        }
        let mut lo = 0i64;
        let mut hi = 1i64 << (input_bits / 2);
        while lo + 1 < hi {
            let middle = (lo + hi) / 2;
            if middle * middle <= t {
                lo = middle
            } else {
                hi = middle
            }
        }
        let square = lo * lo;
        let values = [t, lo, square, t - square, square + 2 * lo - t];
        for (column, value) in columns.iter_mut().zip(values) {
            column.push(value);
        }
    }
    Ok(Witness { columns })
}

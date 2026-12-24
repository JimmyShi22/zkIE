//! Research-only binary adapter for independent row comparison.
//! Input/output are little-endian; see research/v13-step3/compare_rows.py.
use std::io::{self, Read, Write};
use zkie_graph::numeric::softmax_integer::{compute_row, Config};
fn u64read(b: &[u8], pos: &mut usize) -> u64 {
    let end = *pos + 8;
    let bytes: [u8; 8] = b[*pos..end].try_into().expect("truncated");
    *pos = end;
    u64::from_le_bytes(bytes)
}
fn main() {
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).unwrap();
    let mut p = 0;
    let a = u64read(&bytes, &mut p) as u32;
    let b = u64read(&bytes, &mut p) as u32;
    let h = u64read(&bytes, &mut p) as u32;
    let cutoff = i64::from_le_bytes(u64read(&bytes, &mut p).to_le_bytes());
    let len = u64read(&bytes, &mut p) as usize;
    let table: Vec<_> = (0..len).map(|_| u64read(&bytes, &mut p)).collect();
    let config = Config {
        x_fraction_bits: 27,
        exp_index_fraction_bits: a,
        exp_output_bits: b,
        output_bits: h,
        zero_cutoff: cutoff,
        table: &table,
    };
    let rows = u64read(&bytes, &mut p) as usize;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for _ in 0..rows {
        let n = u64read(&bytes, &mut p) as usize;
        let x: Vec<_> = (0..n)
            .map(|_| Some(i64::from_le_bytes(u64read(&bytes, &mut p).to_le_bytes())))
            .collect();
        let row = compute_row(&config, &x).expect("unsupported input");
        for y in row.output {
            out.write_all(&y.to_le_bytes()).unwrap();
        }
    }
    assert_eq!(p, bytes.len());
}

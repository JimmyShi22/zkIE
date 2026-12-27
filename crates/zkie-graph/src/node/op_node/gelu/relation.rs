//! Fixed-Q8 GELU research component. The verifier must bind inputs and approved tables.
use crate::{
    node::data_node::affine_adapter as linear, node::data_node::lookup_adapter as lookup,
    node::data_node::product_adapter as product, node::data_node::range_adapter as range,
    node::op_node::nearest_rounding as rne,
};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
const L: usize = 0;
const M: usize = 1;
const H: usize = 2;
const XP: usize = 3;
const XM: usize = 4;
const LA: usize = 5;
const HA: usize = 6;
const MLA: usize = 7;
const MHA: usize = 8;
const SA: usize = 9;
const LG: usize = 10;
const HG: usize = 11;
const MG1: usize = 12;
const MG2: usize = 13;
const SHIFT: usize = 14;
const IDX: usize = 15;
const REM: usize = 16;
const INV: usize = 17;
const A: usize = 18;
const B: usize = 19;
const WA: usize = 20;
const WB: usize = 21;
const NUM: usize = 22;
const MR: usize = 23;
const HX: usize = 24;
const COUNT: usize = 25;
const X: usize = COUNT;
const K: usize = COUNT + 1;
const Y: usize = COUNT + 2;
const RANGES: [(usize, i64, u8); 11] = [
    (L, 0, 1),
    (M, 0, 1),
    (H, 0, 1),
    (XP, 0, 32),
    (XM, 0, 32),
    (LG, 0, 31),
    (HG, 0, 31),
    (MG1, 0, 11),
    (MG2, 0, 11),
    (IDX, 0, 4),
    (REM, 0, 7),
];
const GELU: [i64; 17] = [
    0, 0, -1, -3, -6, -14, -41, -39, 0, 89, 215, 370, 506, 637, 767, 896, 1024,
];
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
pub fn tables() -> (Vec<i64>, Vec<i64>) {
    let mut a = vec![0; 256];
    let mut b = vec![0; 256];
    for i in 0..16 {
        a[i] = GELU[i];
        b[i] = GELU[i + 1];
    }
    (a, b)
}
pub struct Statement {
    pub x: Commitment,
    pub y: Commitment,
    pub table_a: Commitment,
    pub table_b: Commitment,
}
pub struct Data {
    pub x: ProverData,
    pub y: ProverData,
    pub table_a: ProverData,
    pub table_b: ProverData,
}
pub struct Witness {
    cols: Vec<Vec<i64>>,
    pub output: Vec<i64>,
    round: rne::Witness,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    roots: Vec<Commitment>,
    ranges: Vec<range::Proof>,
    linears: Vec<linear::Proof>,
    products: Vec<product::Proof>,
    round_roots: rne::Roots,
    round: rne::Proof,
    lookups: Vec<lookup::Proof>,
}
pub fn prepare(x: &[i64]) -> Result<Witness, &'static str> {
    if x.len() != 256 || x.iter().any(|&v| !(-(1 << 30)..=(1 << 30)).contains(&v)) {
        return Err("shape or range");
    }
    let mut cols = vec![Vec::with_capacity(256); COUNT];
    let mut nums = Vec::new();
    for &x in x {
        let l = i64::from(x <= -1024);
        let h = i64::from(x >= 1024);
        let m = 1 - l - h;
        let la = -1024 - x;
        let ha = x - 1024;
        let mla = x + 1023;
        let mha = 1023 - x;
        let sa = x + 1024;
        let shift = m * sa;
        let idx = shift / 128;
        let rem = shift % 128;
        let a = GELU[idx as usize];
        let b = GELU[idx as usize + 1];
        let wa = a * (128 - rem);
        let wb = b * rem;
        let num = wa + wb;
        nums.push(num);
        let row = [
            l,
            m,
            h,
            x + (1 << 30),
            (1 << 30) - x,
            la,
            ha,
            mla,
            mha,
            sa,
            l * la,
            h * ha,
            m * mla,
            m * mha,
            shift,
            idx,
            rem,
            128 - rem,
            a,
            b,
            wa,
            wb,
            num,
            0,
            h * x,
        ];
        for (c, v) in cols.iter_mut().zip(row) {
            c.push(v)
        }
    }
    let round = rne::compute(&nums, 7)?;
    let mut output = Vec::new();
    for i in 0..256 {
        cols[MR][i] = cols[M][i] * round.columns[1][i];
        output.push(cols[MR][i] + cols[HX][i]);
    }
    Ok(Witness {
        cols,
        output,
        round,
    })
}
fn forms() -> Vec<(Vec<(usize, i64)>, i64)> {
    vec![
        (vec![(L, 1), (M, 1), (H, 1)], -1),
        (vec![(XP, 1), (X, -1)], -(1 << 30)),
        (vec![(XM, 1), (X, 1)], -(1 << 30)),
        (vec![(LA, 1), (X, 1)], 1024),
        (vec![(HA, 1), (X, -1)], 1024),
        (vec![(MLA, 1), (X, -1)], -1023),
        (vec![(MHA, 1), (X, 1)], -1023),
        (vec![(SA, 1), (X, -1)], -1024),
        (vec![(SHIFT, 1), (IDX, -128), (REM, -1)], 0),
        (vec![(INV, 1), (REM, 1)], -128),
        (vec![(NUM, 1), (WA, -1), (WB, -1)], 0),
        (vec![(Y, 1), (MR, -1), (HX, -1)], 0),
    ]
}
fn products() -> [(usize, usize, usize); 9] {
    [
        (L, LA, LG),
        (H, HA, HG),
        (M, MLA, MG1),
        (M, MHA, MG2),
        (M, SA, SHIFT),
        (A, INV, WA),
        (B, REM, WB),
        (M, K, MR),
        (H, X, HX),
    ]
}
fn affine(r: &[Commitment], f: &[(usize, i64)], c: i64) -> linear::Statement {
    linear::Statement {
        roots: f.iter().map(|(i, _)| r[*i].clone()).collect(),
        coefficients: f.iter().map(|(_, v)| signed(*v)).collect(),
        constant: signed(c),
    }
}
fn pr(r: &[Commitment], a: usize, b: usize, c: usize) -> product::Roots {
    product::Roots {
        left: r[a].clone(),
        right: r[b].clone(),
        output: r[c].clone(),
    }
}
fn pd(d: &[ProverData], a: usize, b: usize, c: usize) -> product::Data {
    product::Data {
        left: d[a].clone(),
        right: d[b].clone(),
        output: d[c].clone(),
    }
}
pub fn prove(
    b: &Backend,
    s: &Statement,
    d: &Data,
    x: &[i64],
    w: &Witness,
) -> Result<Proof, &'static str> {
    if x.len() != 256 || w.cols.len() != COUNT || w.cols.iter().any(|c| c.len() != 256) {
        return Err("shape");
    }
    let (mut rr, mut rd) = rne::commit_witness(b, &w.round)?;
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for c in &w.cols {
        let v: Vec<_> = c.iter().map(|&v| signed(v)).collect();
        let (r, d) = b.commit(&v, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        data.push(d);
    }
    rr.columns[0] = roots[NUM].clone();
    rd.columns[0] = data[NUM].clone();
    let round = rne::prove(b, &rr, &rd, &w.round, 7)?;
    let mut ranges = Vec::new();
    for &(i, min, width) in &RANGES {
        ranges.push(range::prove(
            b,
            &roots[i],
            data[i].clone(),
            &w.cols[i],
            min,
            width,
        )?);
    }
    let mut er = roots.clone();
    er.push(s.x.clone());
    er.push(rr.columns[1].clone());
    er.push(s.y.clone());
    let mut ed = data.clone();
    ed.push(d.x.clone());
    ed.push(rd.columns[1].clone());
    ed.push(d.y.clone());
    let mut vals = w.cols.clone();
    vals.push(x.to_vec());
    vals.push(w.round.columns[1].clone());
    vals.push(w.output.clone());
    let mut linears = Vec::new();
    for (f, c) in forms() {
        let ds: Vec<_> = f.iter().map(|(i, _)| ed[*i].clone()).collect();
        linears.push(linear::prove(b, &affine(&er, &f, c), &ds)?);
    }
    let mut ps = Vec::new();
    for (a, c, out) in products() {
        let av: Vec<_> = vals[a].iter().map(|&v| signed(v)).collect();
        let cv: Vec<_> = vals[c].iter().map(|&v| signed(v)).collect();
        ps.push(product::prove(
            b,
            &pr(&er, a, c, out),
            &pd(&ed, a, c, out),
            &av,
            &cv,
        )?);
    }
    let indices: Vec<_> = w.cols[IDX].iter().map(|&x| x as u8).collect();
    let (ta, tb) = tables();
    let mut lookups = Vec::new();
    for (col, tr, td, t) in [
        (A, &s.table_a, &d.table_a, ta),
        (B, &s.table_b, &d.table_b, tb),
    ] {
        let vv: Vec<_> = w.cols[col].iter().map(|&v| signed(v)).collect();
        let tv: Vec<_> = t.iter().map(|&v| signed(v)).collect();
        lookups.push(lookup::prove(
            b,
            &lookup::Roots {
                index: roots[IDX].clone(),
                value: roots[col].clone(),
                table: tr.clone(),
            },
            &lookup::Data {
                index: data[IDX].clone(),
                value: data[col].clone(),
                table: td.clone(),
            },
            &indices,
            &vv,
            &tv,
        )?);
    }
    Ok(Proof {
        roots,
        ranges,
        linears,
        products: ps,
        round_roots: rr,
        round,
        lookups,
    })
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    if p.roots.len() != COUNT
        || p.ranges.len() != RANGES.len()
        || p.linears.len() != forms().len()
        || p.products.len() != products().len()
        || p.lookups.len() != 2
        || p.round_roots.columns.len() != 9
        || p.round_roots.columns[0] != p.roots[NUM]
    {
        return Err("shape");
    }
    rne::verify(b, &p.round_roots, 7, &p.round)?;
    for ((i, min, width), proof) in RANGES.into_iter().zip(&p.ranges) {
        range::verify(b, &p.roots[i], min, width, proof)?;
    }
    let mut er = p.roots.clone();
    er.push(s.x.clone());
    er.push(p.round_roots.columns[1].clone());
    er.push(s.y.clone());
    for ((f, c), proof) in forms().into_iter().zip(&p.linears) {
        linear::verify(b, &affine(&er, &f, c), proof)?;
    }
    for ((a, c, out), proof) in products().into_iter().zip(&p.products) {
        product::verify(b, &pr(&er, a, c, out), proof)?;
    }
    for ((col, tr), proof) in [(A, &s.table_a), (B, &s.table_b)]
        .into_iter()
        .zip(&p.lookups)
    {
        lookup::verify(
            b,
            &lookup::Roots {
                index: p.roots[IDX].clone(),
                value: p.roots[col].clone(),
                table: tr.clone(),
            },
            proof,
        )?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn boundary_values() {
        let mut x = vec![0; 256];
        x[..8].copy_from_slice(&[-1025, -1024, -1023, -1, 0, 1023, 1024, 1025]);
        let w = prepare(&x).unwrap();
        assert_eq!(&w.output[..8], &[0, 0, 0, 0, 0, 1023, 1024, 1025]);
    }
    #[test]
    fn component_roundtrip() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let mut x: Vec<_> = (0..256).map(|i| (i as i64 - 128) * 17).collect();
        x[..6].copy_from_slice(&[-1025, -1024, -1023, 1023, 1024, 1025]);
        let t = std::time::Instant::now();
        let w = prepare(&x).unwrap();
        let compute = t.elapsed();
        let (a, c) = tables();
        let commit = |v: &[i64]| {
            b.commit(
                &v.iter().map(|&x| signed(x)).collect::<Vec<_>>(),
                &mut b.context(),
            )
            .unwrap()
        };
        let t = std::time::Instant::now();
        let (xr, xd) = commit(&x);
        let (yr, yd) = commit(&w.output);
        let (ar, ad) = commit(&a);
        let (br, bd) = commit(&c);
        let external = t.elapsed();
        let s = Statement {
            x: xr,
            y: yr,
            table_a: ar,
            table_b: br,
        };
        let d = Data {
            x: xd,
            y: yd,
            table_a: ad,
            table_b: bd,
        };
        let t = std::time::Instant::now();
        let mut p = prove(&b, &s, &d, &x, &w).unwrap();
        let proving = t.elapsed();
        let t = std::time::Instant::now();
        verify(&b, &s, &p).unwrap();
        let verifying = t.elapsed();
        eprintln!(
            "compute={:?} external_commit={:?} prove={:?} verify={:?}",
            compute, external, proving, verifying
        );
        let last = p.products.pop().unwrap();
        assert!(verify(&b, &s, &p).is_err());
        p.products.push(last);
        let bytes = bincode::serialize(&p).unwrap();
        eprintln!("proof_bytes={}", bytes.len());
        let decoded: Proof = bincode::deserialize(&bytes).unwrap();
        verify(&b, &s, &decoded).unwrap();
    }
}

//! Fixed-Q8 exponential lookup and zero-tail research component.
//! The caller must bind input, output and the approved static table roots.
use crate::{
    node::data_node::affine_adapter as linear, node::data_node::lookup_adapter as lookup,
    node::data_node::product_adapter as product, node::data_node::range_adapter as range,
    node::op_node::nearest_rounding as rne,
};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
const B: usize = 0;
const NB: usize = 1;
const NZ: usize = 2;
const C: usize = 3;
const NEG: usize = 4;
const POS: usize = 5;
const TAIL: usize = 6;
const INDEX: usize = 7;
const LOOK: usize = 8;
const NK: usize = 9;
const COUNT: usize = 10;
const RANGES: [(usize, i64, u8); 6] = [
    (B, 0, 1),
    (NZ, 0, 31),
    (POS, 0, 12),
    (TAIL, 0, 31),
    (INDEX, 0, 8),
    (NK, 0, 28),
];
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}

/// The fixed experimental table: indices 0..=128, with unused indices zero.
/// Integer recurrence and ties-to-even match the Q8 numerical block.
pub fn static_table() -> Vec<u64> {
    let mut table = vec![0u64; 256];
    table[0] = 65536;
    for i in 1..=128 {
        let n = table[i - 1] * 61566;
        let q = n / 65536;
        let r = n % 65536;
        table[i] = q + u64::from(r > 65536 - r || (r == 65536 - r && q % 2 == 1));
    }
    table
}
pub struct Statement {
    pub z: Commitment,
    pub output: Commitment,
    pub table: Commitment,
}
pub struct Data {
    pub z: ProverData,
    pub output: ProverData,
    pub table: ProverData,
}
pub struct Witness {
    pub rne: rne::Witness,
    columns: Vec<Vec<i64>>,
    pub output: Vec<i64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    rne_roots: rne::Roots,
    rne: rne::Proof,
    roots: Vec<Commitment>,
    ranges: Vec<range::Proof>,
    linears: Vec<linear::Proof>,
    products: Vec<product::Proof>,
    lookup: lookup::Proof,
}

pub fn prepare(z: &[i64], table: &[u64]) -> Result<Witness, &'static str> {
    if z.len() != 256 || table != static_table() {
        return Err("shape or table");
    }
    if z.iter().any(|&v| v > 0 || v <= -(1i64 << 31)) {
        return Err("input range");
    }
    let round = rne::compute(z, 4)?;
    let mut columns = vec![Vec::with_capacity(256); COUNT];
    let mut output = Vec::with_capacity(256);
    for (&z, &k) in z.iter().zip(&round.columns[1]) {
        let b = i64::from(z >= -2048);
        let nb = 1 - b;
        let nz = -z;
        let c = z + 2048;
        let neg = -1 - c;
        let pos = b * c;
        let tail = nb * neg;
        let nk = -k;
        let index = b * nk;
        if !(0..=128).contains(&index) {
            return Err("lookup index");
        }
        let value = table[index as usize] as i64;
        let t = b * value;
        for (column, value) in columns
            .iter_mut()
            .zip([b, nb, nz, c, neg, pos, tail, index, value, nk])
        {
            column.push(value);
        }
        output.push(t);
    }
    Ok(Witness {
        rne: round,
        columns,
        output,
    })
}
fn forms() -> Vec<(Vec<(usize, i64)>, i64)> {
    let z = COUNT;
    let k = COUNT + 1;
    vec![
        (vec![(B, 1), (NB, 1)], -1),
        (vec![(NZ, 1), (z, 1)], 0),
        (vec![(C, 1), (z, -1)], -2048),
        (vec![(NEG, 1), (C, 1)], 1),
        (vec![(NK, 1), (k, 1)], 0),
    ]
}
fn affine(roots: &[Commitment], form: &[(usize, i64)], constant: i64) -> linear::Statement {
    linear::Statement {
        roots: form.iter().map(|(i, _)| roots[*i].clone()).collect(),
        coefficients: form.iter().map(|(_, c)| signed(*c)).collect(),
        constant: signed(constant),
    }
}
fn pr(roots: &[Commitment], a: usize, b: usize, c: usize) -> product::Roots {
    product::Roots {
        left: roots[a].clone(),
        right: roots[b].clone(),
        output: roots[c].clone(),
    }
}
fn pd(data: &[ProverData], a: usize, b: usize, c: usize) -> product::Data {
    product::Data {
        left: data[a].clone(),
        right: data[b].clone(),
        output: data[c].clone(),
    }
}
pub fn prove(
    b: &Backend,
    s: &Statement,
    d: &Data,
    table: &[u64],
    w: &Witness,
) -> Result<Proof, &'static str> {
    if table != static_table()
        || w.columns.len() != COUNT
        || w.columns.iter().any(|c| c.len() != 256)
        || w.output.len() != 256
    {
        return Err("shape or table");
    }
    let (mut rr, mut rd) = rne::commit_witness(b, &w.rne)?;
    rr.columns[0] = s.z.clone();
    rd.columns[0] = d.z.clone();
    let rne = rne::prove(b, &rr, &rd, &w.rne, 4)?;
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for column in &w.columns {
        let values: Vec<_> = column.iter().map(|&v| signed(v)).collect();
        let (r, d) = b.commit(&values, &mut b.context()).map_err(|_| "commit")?;
        roots.push(r);
        data.push(d);
    }
    let mut ranges = Vec::new();
    for &(i, min, width) in &RANGES {
        ranges.push(range::prove(
            b,
            &roots[i],
            data[i].clone(),
            &w.columns[i],
            min,
            width,
        )?);
    }
    let mut ext_roots = roots.clone();
    ext_roots.push(rr.columns[0].clone());
    ext_roots.push(rr.columns[1].clone());
    let mut ext_data = data.clone();
    ext_data.push(rd.columns[0].clone());
    ext_data.push(rd.columns[1].clone());
    let mut linears = Vec::new();
    for (form, constant) in forms() {
        let statement = affine(&ext_roots, &form, constant);
        let opening: Vec<_> = form.iter().map(|(i, _)| ext_data[*i].clone()).collect();
        linears.push(linear::prove(b, &statement, &opening)?);
    }
    let mut products = Vec::new();
    for (a, c, out) in [(B, C, POS), (NB, NEG, TAIL), (B, NK, INDEX)] {
        let x: Vec<_> = w.columns[a].iter().map(|&v| signed(v)).collect();
        let y: Vec<_> = w.columns[c].iter().map(|&v| signed(v)).collect();
        products.push(product::prove(
            b,
            &pr(&roots, a, c, out),
            &pd(&data, a, c, out),
            &x,
            &y,
        )?);
    }
    let flags: Vec<_> = w.columns[B].iter().map(|&v| signed(v)).collect();
    let values: Vec<_> = w.columns[LOOK].iter().map(|&v| signed(v)).collect();
    products.push(product::prove(
        b,
        &product::Roots {
            left: roots[B].clone(),
            right: roots[LOOK].clone(),
            output: s.output.clone(),
        },
        &product::Data {
            left: data[B].clone(),
            right: data[LOOK].clone(),
            output: d.output.clone(),
        },
        &flags,
        &values,
    )?);
    let indices: Vec<u8> = w.columns[INDEX].iter().map(|&v| v as u8).collect();
    let table_values: Vec<_> = table.iter().copied().map(Scalar::new).collect();
    let lp = lookup::prove(
        b,
        &lookup::Roots {
            index: roots[INDEX].clone(),
            value: roots[LOOK].clone(),
            table: s.table.clone(),
        },
        &lookup::Data {
            index: data[INDEX].clone(),
            value: data[LOOK].clone(),
            table: d.table.clone(),
        },
        &indices,
        &values,
        &table_values,
    )?;
    Ok(Proof {
        rne_roots: rr,
        rne,
        roots,
        ranges,
        linears,
        products,
        lookup: lp,
    })
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    if p.rne_roots.columns.len() != 9
        || p.rne_roots.columns[0] != s.z
        || p.roots.len() != COUNT
        || p.ranges.len() != RANGES.len()
        || p.linears.len() != forms().len()
        || p.products.len() != 4
    {
        return Err("shape");
    }
    rne::verify(b, &p.rne_roots, 4, &p.rne)?;
    for ((i, min, width), proof) in RANGES.into_iter().zip(&p.ranges) {
        range::verify(b, &p.roots[i], min, width, proof)?;
    }
    let mut ext = p.roots.clone();
    ext.push(p.rne_roots.columns[0].clone());
    ext.push(p.rne_roots.columns[1].clone());
    for ((form, constant), proof) in forms().into_iter().zip(&p.linears) {
        linear::verify(b, &affine(&ext, &form, constant), proof)?;
    }
    for ((a, c, out), proof) in [(B, C, POS), (NB, NEG, TAIL), (B, NK, INDEX)]
        .into_iter()
        .zip(&p.products)
    {
        product::verify(b, &pr(&p.roots, a, c, out), proof)?;
    }
    product::verify(
        b,
        &product::Roots {
            left: p.roots[B].clone(),
            right: p.roots[LOOK].clone(),
            output: s.output.clone(),
        },
        &p.products[3],
    )?;
    lookup::verify(
        b,
        &lookup::Roots {
            index: p.roots[INDEX].clone(),
            value: p.roots[LOOK].clone(),
            table: s.table.clone(),
        },
        &p.lookup,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn cutoff_uses_original_input_not_rounded_grid() {
        let table = static_table();
        let mut z = vec![0i64; 256];
        z[..6].copy_from_slice(&[-2049, -2048, -2040, -24, -8, 0]);
        let w = prepare(&z, &table).unwrap();
        assert_eq!(w.output[0], 0);
        assert_eq!(w.output[1], table[128] as i64);
        assert_eq!(w.output[2], table[128] as i64);
        assert_eq!(w.output[3], table[2] as i64);
        assert_eq!(w.output[4], table[0] as i64);
        assert_eq!(w.output[5], table[0] as i64);
        z[0] = 1;
        assert!(prepare(&z, &table).is_err());
    }
    #[test]
    fn q8_exp_component_roundtrip() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let table = static_table();
        let mut z: Vec<_> = (0..256).map(|i| -(i as i64) * 16).collect();
        z[..6].copy_from_slice(&[-2049, -2048, -2040, -24, -8, 0]);
        let start = std::time::Instant::now();
        let w = prepare(&z, &table).unwrap();
        let compute_time = start.elapsed();
        let zv: Vec<_> = z.iter().map(|&x| signed(x)).collect();
        let tv: Vec<_> = w.output.iter().map(|&x| signed(x)).collect();
        let table_values: Vec<_> = table.iter().copied().map(Scalar::new).collect();
        let start = std::time::Instant::now();
        let (zr, zd) = b.commit(&zv, &mut b.context()).unwrap();
        let (tr, td) = b.commit(&tv, &mut b.context()).unwrap();
        let (sr, sd) = b.commit(&table_values, &mut b.context()).unwrap();
        let commit_time = start.elapsed();
        let statement = Statement {
            z: zr,
            output: tr,
            table: sr,
        };
        let data = Data {
            z: zd,
            output: td,
            table: sd,
        };
        let start = std::time::Instant::now();
        let mut proof = prove(&b, &statement, &data, &table, &w).unwrap();
        let prove_time = start.elapsed();
        let start = std::time::Instant::now();
        verify(&b, &statement, &proof).unwrap();
        let verify_time = start.elapsed();
        eprintln!(
            "component compute={:?} external_commit={:?} prove={:?} verify={:?}",
            compute_time, commit_time, prove_time, verify_time
        );
        let last = proof.linears.pop().unwrap();
        assert!(verify(&b, &statement, &proof).is_err());
        proof.linears.push(last);
        let bytes = bincode::serialize(&proof).unwrap();
        eprintln!("component proof_bytes={}", bytes.len());
        let decoded: Proof = bincode::deserialize(&bytes).unwrap();
        verify(&b, &statement, &decoded).unwrap();
    }
}

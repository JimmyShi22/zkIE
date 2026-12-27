//! 256-item 27-bit rescaling, table lookup, constrained zero tail.
//! Fixed a=4,b=22; research proof, not yet a complete Model.
use crate::{
    node::data_node::affine_adapter as linear, node::data_node::lookup_adapter as lookup,
    node::data_node::product_adapter as product, node::data_node::range_adapter as range,
    node::op_node::nearest_rounding as rne,
};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
const SHIFT: u8 = 23;
const B: usize = 0;
const NB: usize = 1;
const NK: usize = 2;
const I: usize = 3;
const G: usize = 4;
const D: usize = 5;
const F: usize = 6;
const L: usize = 7;
const COUNT: usize = 8;
const RANGES: [(usize, i64, u8); 4] = [(B, 0, 1), (NK, 0, 32), (I, 0, 8), (F, 0, 32)];
fn signed(v: i64) -> Scalar {
    if v >= 0 {
        Scalar::new(v as u64)
    } else {
        Scalar::new(0) - Scalar::new(v.unsigned_abs())
    }
}
pub struct Statement {
    pub z: Commitment,
    pub t: Commitment,
    pub table: Commitment,
}
pub struct Data {
    pub z: ProverData,
    pub t: ProverData,
    pub table: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    rne_roots: rne::Roots,
    rne: rne::Proof,
    roots: Vec<Commitment>,
    ranges: Vec<range::Proof>,
    linear: Vec<linear::Proof>,
    products: Vec<product::Proof>,
    lookup: lookup::Proof,
}
pub struct Witness {
    pub rne: rne::Witness,
    columns: Vec<Vec<i64>>,
    pub output: Vec<u64>,
}
pub fn prepare(z: &[i64], table: &[u64]) -> Result<Witness, &'static str> {
    if table.len() != 256 || table.iter().any(|&v| v > (1u64 << 22)) {
        return Err("table");
    }
    let rne = rne::compute(z, SHIFT)?;
    let columns = columns(&rne.columns[1], table)?;
    let output = columns[B]
        .iter()
        .zip(&columns[L])
        .map(|(b, l)| (*b * *l) as u64)
        .collect();
    Ok(Witness {
        rne,
        columns,
        output,
    })
}
pub fn compute(z: &[i64], table: &[u64]) -> Result<Vec<u64>, &'static str> {
    Ok(prepare(z, table)?.output)
}
fn columns(k: &[i64], table: &[u64]) -> Result<Vec<Vec<i64>>, &'static str> {
    let mut cols = vec![Vec::with_capacity(256); COUNT];
    for &k in k {
        if k > 0 {
            return Err("positive index");
        }
        let flag = i64::from(k > -256);
        let not = 1 - flag;
        let neg = -k;
        let g = k + 255;
        let index = flag * g;
        let d = -256 - k;
        let f = not * d;
        let l = table[index as usize] as i64;
        for (out, v) in cols.iter_mut().zip([flag, not, neg, index, g, d, f, l]) {
            out.push(v);
        }
    }
    Ok(cols)
}
fn affine(roots: &[Commitment], form: &[(usize, i64)], constant: i64) -> linear::Statement {
    linear::Statement {
        roots: form.iter().map(|(i, _)| roots[*i].clone()).collect(),
        coefficients: form.iter().map(|(_, v)| signed(*v)).collect(),
        constant: signed(constant),
    }
}
/// Extended roots: helper columns followed by the shared K commitment.
fn forms() -> Vec<(Vec<(usize, i64)>, i64)> {
    vec![
        (vec![(B, 1), (NB, 1)], -1),
        (vec![(NK, 1), (COUNT, 1)], 0),
        (vec![(G, 1), (COUNT, -1)], -255),
        (vec![(D, 1), (COUNT, 1)], 256),
    ]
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
    z: &[i64],
    table: &[u64],
) -> Result<Proof, &'static str> {
    let witness = prepare(z, table)?;
    prove_prepared(b, s, d, table, &witness)
}
pub fn prove_prepared(
    b: &Backend,
    s: &Statement,
    d: &Data,
    table: &[u64],
    w: &Witness,
) -> Result<Proof, &'static str> {
    let (mut rr, mut rd) = rne::commit_witness(b, &w.rne)?;
    rr.columns[0] = s.z.clone();
    rd.columns[0] = d.z.clone();
    let rne = rne::prove(b, &rr, &rd, &w.rne, SHIFT)?;
    let cols = &w.columns;
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for col in cols {
        let scalars: Vec<_> = col.iter().map(|v| signed(*v)).collect();
        let (r, d) = b
            .commit(&scalars, &mut b.context())
            .map_err(|_| "helper commit")?;
        roots.push(r);
        data.push(d);
    }
    let mut ranges = Vec::new();
    for (i, min, width) in RANGES {
        ranges.push(range::prove(
            b,
            &roots[i],
            data[i].clone(),
            &cols[i],
            min,
            width,
        )?);
    }
    let mut extended_roots = roots.clone();
    extended_roots.push(rr.columns[1].clone());
    let mut extended_data = data.clone();
    extended_data.push(rd.columns[1].clone());
    let mut linear_proofs = Vec::new();
    for (form, constant) in forms() {
        let stmt = affine(&extended_roots, &form, constant);
        let ds: Vec<_> = form
            .iter()
            .map(|(i, _)| extended_data[*i].clone())
            .collect();
        linear_proofs.push(linear::prove(b, &stmt, &ds)?);
    }
    let mut products = Vec::new();
    for (a, c, out) in [(B, G, I), (NB, D, F)] {
        let av: Vec<_> = cols[a].iter().map(|v| signed(*v)).collect();
        let cv: Vec<_> = cols[c].iter().map(|v| signed(*v)).collect();
        products.push(product::prove(
            b,
            &pr(&roots, a, c, out),
            &pd(&data, a, c, out),
            &av,
            &cv,
        )?);
    }
    let bvals: Vec<_> = cols[B].iter().map(|v| signed(*v)).collect();
    let lvals: Vec<_> = cols[L].iter().map(|v| signed(*v)).collect();
    let output_roots = product::Roots {
        left: roots[B].clone(),
        right: roots[L].clone(),
        output: s.t.clone(),
    };
    let output_data = product::Data {
        left: data[B].clone(),
        right: data[L].clone(),
        output: d.t.clone(),
    };
    products.push(product::prove(
        b,
        &output_roots,
        &output_data,
        &bvals,
        &lvals,
    )?);
    let indices: Vec<u8> = cols[I].iter().map(|v| *v as u8).collect();
    let lookup_roots = lookup::Roots {
        index: roots[I].clone(),
        value: roots[L].clone(),
        table: s.table.clone(),
    };
    let lookup_data = lookup::Data {
        index: data[I].clone(),
        value: data[L].clone(),
        table: d.table.clone(),
    };
    let table_values: Vec<_> = table.iter().copied().map(Scalar::new).collect();
    let lookup = lookup::prove(
        b,
        &lookup_roots,
        &lookup_data,
        &indices,
        &lvals,
        &table_values,
    )?;
    Ok(Proof {
        rne_roots: rr,
        rne,
        roots,
        ranges,
        linear: linear_proofs,
        products,
        lookup,
    })
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    if p.rne_roots.columns.len() != 9
        || p.rne_roots.columns[0] != s.z
        || p.roots.len() != COUNT
        || p.ranges.len() != 4
        || p.linear.len() != 4
        || p.products.len() != 3
    {
        return Err("shape");
    }
    rne::verify(b, &p.rne_roots, SHIFT, &p.rne)?;
    for ((i, min, width), proof) in RANGES.into_iter().zip(&p.ranges) {
        range::verify(b, &p.roots[i], min, width, proof)?;
    }
    let mut extended = p.roots.clone();
    extended.push(p.rne_roots.columns[1].clone());
    for ((form, constant), proof) in forms().into_iter().zip(&p.linear) {
        linear::verify(b, &affine(&extended, &form, constant), proof)?;
    }
    for ((a, c, out), proof) in [(B, G, I), (NB, D, F)].into_iter().zip(&p.products) {
        product::verify(b, &pr(&p.roots, a, c, out), proof)?;
    }
    product::verify(
        b,
        &product::Roots {
            left: p.roots[B].clone(),
            right: p.roots[L].clone(),
            output: s.t.clone(),
        },
        &p.products[2],
    )?;
    lookup::verify(
        b,
        &lookup::Roots {
            index: p.roots[I].clone(),
            value: p.roots[L].clone(),
            table: s.table.clone(),
        },
        &p.lookup,
    )
}

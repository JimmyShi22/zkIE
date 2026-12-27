//! Restricted, linked 27-bit input rescaling and 4/22 EXP lookup component.
//! No row maximum, zero-tail branch, division or complete Softmax Model.
use crate::{
    node::data_node::affine_adapter as linear, node::data_node::lookup_adapter as lookup,
    node::data_node::range_adapter as range, node::op_node::nearest_rounding as rne,
};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
const SHIFT: u8 = 23;
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
pub struct Statement {
    pub input: Commitment,
    pub output: Commitment,
    pub table: Commitment,
}
pub struct Data {
    pub input: ProverData,
    pub output: ProverData,
    pub table: ProverData,
}
pub struct Proof {
    rne_roots: rne::Roots,
    rne: rne::Proof,
    k_range: range::Proof,
    index_root: Commitment,
    index_relation: linear::Proof,
    lookup: lookup::Proof,
}
/// Reject outside the explicitly proved table-covered index range.
pub fn compute(z: &[i64], table: &[u64]) -> Result<Vec<u64>, &'static str> {
    if table.len() != 256 || table.iter().any(|&v| v > (1u64 << 22)) {
        return Err("table");
    }
    let w = rne::compute(z, SHIFT)?;
    w.columns[1]
        .iter()
        .map(|&k| {
            if !(-255..=0).contains(&k) {
                return Err("index outside covered table");
            }
            Ok(table[(k + 255) as usize])
        })
        .collect()
}
fn affine(index: &Commitment, k: &Commitment) -> linear::Statement {
    linear::Statement {
        roots: vec![index.clone(), k.clone()],
        coefficients: vec![signed(1), signed(-1)],
        constant: signed(-255),
    }
}
pub fn prove(
    b: &Backend,
    s: &Statement,
    d: &Data,
    z: &[i64],
    table: &[u64],
) -> Result<Proof, &'static str> {
    let output = compute(z, table)?;
    let w = rne::compute(z, SHIFT)?;
    let (mut roots, mut data) = rne::commit_witness(b, &w)?;
    roots.columns[0] = s.input.clone();
    data.columns[0] = d.input.clone();
    let rne_proof = rne::prove(b, &roots, &data, &w, SHIFT)?;
    let k = &w.columns[1];
    let k_range = range::prove(b, &roots.columns[1], data.columns[1].clone(), k, -255, 8)?;
    let indices: Vec<u8> = k.iter().map(|v| (*v + 255) as u8).collect();
    let index_values: Vec<_> = indices.iter().map(|v| Scalar::new(*v as u64)).collect();
    let (index_root, index_data) = b
        .commit(&index_values, &mut b.context())
        .map_err(|_| "index")?;
    let relation = affine(&index_root, &roots.columns[1]);
    let index_relation =
        linear::prove(b, &relation, &[index_data.clone(), data.columns[1].clone()])?;
    let values: Vec<_> = output.into_iter().map(Scalar::new).collect();
    let table_values: Vec<_> = table.iter().copied().map(Scalar::new).collect();
    let lookup_roots = lookup::Roots {
        index: index_root.clone(),
        value: s.output.clone(),
        table: s.table.clone(),
    };
    let lookup_data = lookup::Data {
        index: index_data,
        value: d.output.clone(),
        table: d.table.clone(),
    };
    let lookup = lookup::prove(
        b,
        &lookup_roots,
        &lookup_data,
        &indices,
        &values,
        &table_values,
    )?;
    Ok(Proof {
        rne_roots: roots,
        rne: rne_proof,
        k_range,
        index_root,
        index_relation,
        lookup,
    })
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    if p.rne_roots.columns.len() != 9 || p.rne_roots.columns[0] != s.input {
        return Err("input root");
    }
    rne::verify(b, &p.rne_roots, SHIFT, &p.rne)?;
    range::verify(b, &p.rne_roots.columns[1], -255, 8, &p.k_range)?;
    linear::verify(
        b,
        &affine(&p.index_root, &p.rne_roots.columns[1]),
        &p.index_relation,
    )?;
    let roots = lookup::Roots {
        index: p.index_root.clone(),
        value: s.output.clone(),
        table: s.table.clone(),
    };
    lookup::verify(b, &roots, &p.lookup)
}

//! Component integration only: round, clamp zero tail and look up Q14.
//! Source, causal mask, row constraints and full graph remain caller duties.
use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::division::constant_floor::Rounding;
use zkie_core::protocols::{
    arithmetic::{affine, bounded_max},
    lookup::logup_tensor as lookup,
    opening::{OpeningBoundary, OpeningRole},
    projection, range,
};
use zkie_core::{OpeningProver, OpeningVerifier};
use zkie_graph::node::op_node::causal_softmax::requantize as rescale;
struct Direct;
impl OpeningBoundary for Direct {
    fn open(
        &self,
        b: &Backend,
        _: OpeningRole,
        _: &Commitment,
        d: ProverData,
        p: &Vec<Scalar>,
        c: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        b.prove_opening(d, p, c).map_err(|_| "open")
    }
    fn verify(
        &self,
        b: &Backend,
        _: OpeningRole,
        r: &Commitment,
        p: &Vec<Scalar>,
        v: &Scalar,
        o: &Opening,
        c: &mut Context,
    ) -> Result<(), &'static str> {
        b.verify_opening(r, p, v, o, c).map_err(|_| "verify")
    }
}
fn backend(n: usize) -> Backend {
    support::backend(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap()
}
#[test]
#[ignore = "requires the real Q14 EXP table"]
fn rounding_zero_tail_and_real_lookup() {
    let bytes = std::fs::read(std::env::var("ZKIE_EXP_Q14_TABLE").unwrap()).unwrap();
    let mut table: Vec<_> = bytes
        .chunks_exact(8)
        .map(|c| Scalar::new(u64::from_le_bytes(c.try_into().unwrap())))
        .collect();
    assert_eq!(table.len(), 262145);
    assert_eq!(table[0], Scalar::new(0));
    table.resize(1 << 19, Scalar::new(0));
    let s = backend(5);
    let w = backend(19);
    let unit = 1i64 << 37;
    let patterns = [
        0,
        -unit / 2,
        -3 * unit / 2,
        -(262144 * unit),
        -(262144 * unit + unit / 2),
        -(262145 * unit),
        -(1i64 << 60),
        -((1i64 << 61) + (1i64 << 55)),
    ];
    let input: Vec<_> = (0..32).map(|i| patterns[i % patterns.len()]).collect();
    let rw = rescale::compute(&input, 37, Rounding::NearestTiesPositiveInfinity).unwrap();
    let (rr, rd) = rescale::commit_witness(&s, &rw).unwrap();
    let rp = rescale::prove(
        &Direct,
        &s,
        &rr,
        &rd,
        &rw,
        37,
        Rounding::NearestTiesPositiveInfinity,
    )
    .unwrap();
    let shifted: Vec<_> = rw.quotient.iter().map(|&v| v + 262144).collect();
    let mw =
        bounded_max::compute(&shifted, &vec![0; 32], bounded_max::Config { bits: 25 }).unwrap();
    let (mr, md) = bounded_max::commit(&s, &mw).unwrap();
    let mp =
        bounded_max::prove(&Direct, &s, bounded_max::Config { bits: 25 }, &mr, &md, &mw).unwrap();
    let connect = affine::Statement {
        roots: vec![mr.columns[bounded_max::LEFT].clone(), rr.quotient.clone()],
        coefficients: vec![Scalar::new(1), Scalar::new(0) - Scalar::new(1)],
        constant: Scalar::new(0) - Scalar::new(262144),
    };
    let cp = affine::prove(
        &Direct,
        affine::Version::Variables(5),
        &s,
        &connect,
        &[md.columns[bounded_max::LEFT].clone(), rd.quotient.clone()],
    )
    .unwrap();
    let zero = affine::Statement {
        roots: vec![mr.columns[bounded_max::RIGHT].clone()],
        coefficients: vec![Scalar::new(1)],
        constant: Scalar::new(0),
    };
    let zp = affine::prove(
        &Direct,
        affine::Version::Variables(5),
        &s,
        &zero,
        &[md.columns[bounded_max::RIGHT].clone()],
    )
    .unwrap();
    let idx: Vec<usize> = mw.columns[bounded_max::OUTPUT]
        .iter()
        .map(|&x| x as usize)
        .collect();
    let small_value: Vec<_> = idx.iter().map(|&i| table[i]).collect();
    let (svr, svd) = s.commit(&small_value, &mut s.context()).unwrap();
    let mut all_indices = idx.clone();
    all_indices.resize(1 << 19, 0);
    let all_index: Vec<_> = all_indices.iter().map(|&i| Scalar::new(i as u64)).collect();
    let mut all_value = small_value.clone();
    all_value.resize(1 << 19, table[0]);
    let (ir, id) = w.commit(&all_index, &mut w.context()).unwrap();
    let (vr, vd) = w.commit(&all_value, &mut w.context()).unwrap();
    let (tr, td) = w.commit(&table, &mut w.context()).unwrap();
    let roots = lookup::Roots {
        index: ir,
        value: vr,
        table: tr,
    };
    let data = lookup::Data {
        index: id,
        value: vd,
        table: td,
    };
    let lp = lookup::prove(&Direct, &w, &roots, &data, &all_indices, &all_value, &table).unwrap();
    let il = projection::prove(
        &Direct,
        &s,
        &w,
        &roots.index,
        &mr.columns[bounded_max::OUTPUT],
        &data.index,
        &md.columns[bounded_max::OUTPUT],
        0,
        b"round-index",
    )
    .unwrap();
    let vl = projection::prove(
        &Direct,
        &s,
        &w,
        &roots.value,
        &svr,
        &data.value,
        &svd,
        0,
        b"round-value",
    )
    .unwrap();
    let low = range::prove(
        &Direct,
        &s,
        &mr.columns[bounded_max::OUTPUT],
        md.columns[bounded_max::OUTPUT].clone(),
        &mw.columns[bounded_max::OUTPUT],
        0,
        19,
    )
    .unwrap();
    let high = range::prove(
        &Direct,
        &s,
        &mr.columns[bounded_max::OUTPUT],
        md.columns[bounded_max::OUTPUT].clone(),
        &mw.columns[bounded_max::OUTPUT],
        -((1 << 18) - 1),
        19,
    )
    .unwrap();
    rescale::verify(
        &Direct,
        &s,
        &rr,
        37,
        Rounding::NearestTiesPositiveInfinity,
        &rp,
    )
    .unwrap();
    bounded_max::verify(&Direct, &s, bounded_max::Config { bits: 25 }, &mr, &mp).unwrap();
    affine::verify(&Direct, affine::Version::Variables(5), &s, &connect, &cp).unwrap();
    affine::verify(&Direct, affine::Version::Variables(5), &s, &zero, &zp).unwrap();
    lookup::verify(&Direct, &w, &roots, &lp).unwrap();
    projection::verify(
        &Direct,
        &s,
        &w,
        &roots.index,
        &mr.columns[bounded_max::OUTPUT],
        0,
        b"round-index",
        &il,
    )
    .unwrap();
    projection::verify(&Direct, &s, &w, &roots.value, &svr, 0, b"round-value", &vl).unwrap();
    range::verify(&Direct, &s, &mr.columns[bounded_max::OUTPUT], 0, 19, &low).unwrap();
    range::verify(
        &Direct,
        &s,
        &mr.columns[bounded_max::OUTPUT],
        -((1 << 18) - 1),
        19,
        &high,
    )
    .unwrap();
    assert_eq!(idx[0], 262144);
    assert_eq!(idx[1], 262144);
    assert_eq!(idx[2], 262142);
    assert_eq!(idx[3], 0);
    assert_eq!(idx[4], 0);
    assert_eq!(idx[5], 0);
    assert_eq!(small_value[3], Scalar::new(0));
    assert_eq!(small_value[5], Scalar::new(0));
}

mod support;

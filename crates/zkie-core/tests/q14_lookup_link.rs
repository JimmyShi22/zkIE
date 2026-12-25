//! Component-only integration: prove valid Q14 table lookups for one 2^16
//! tensor by embedding it in the 2^19 table domain. The surrounding model
//! still has to link source/output, masking, rounding and Claim closure.
use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::{
    lookup::logup_tensor as lookup,
    opening::{OpeningBoundary, OpeningRole},
    range, tensor_projection as projection,
};
use zkie_core::{OpeningProver, OpeningVerifier};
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
#[ignore = "requires the real Q14 EXP table and serial resources"]
fn q14_tensor_lookup_links_and_checks_valid_indices() {
    let bytes = std::fs::read(std::env::var("ZKIE_EXP_Q14_TABLE").unwrap()).unwrap();
    let mut table: Vec<_> = bytes
        .chunks_exact(8)
        .map(|c| Scalar::new(u64::from_le_bytes(c.try_into().unwrap())))
        .collect();
    let valid = table.len();
    assert_eq!(valid, 262145);
    table.resize(1 << 19, Scalar::new(0));
    let indices: Vec<usize> = (0..1 << 16).map(|i| (i * 17) % valid).collect();
    let index_integer: Vec<i64> = indices.iter().map(|&i| i as i64).collect();
    let small_index: Vec<_> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
    let small_value: Vec<_> = indices.iter().map(|&i| table[i]).collect();
    let mut big_index = small_index.clone();
    big_index.resize(1 << 19, Scalar::new(0));
    let mut big_value = small_value.clone();
    big_value.resize(1 << 19, table[0]);
    let mut big_indices = indices;
    big_indices.resize(1 << 19, 0);
    let s = backend(16);
    let w = backend(19);
    let (sir, sid) = s.commit(&small_index, &mut s.context()).unwrap();
    let (svr, svd) = s.commit(&small_value, &mut s.context()).unwrap();
    let (ir, id) = w.commit(&big_index, &mut w.context()).unwrap();
    let (vr, vd) = w.commit(&big_value, &mut w.context()).unwrap();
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
    let start = std::time::Instant::now();
    let proof =
        lookup::prove(&Direct, &w, &roots, &data, &big_indices, &big_value, &table).unwrap();
    let index_link = projection::prove(
        &Direct,
        &s,
        &w,
        &roots.index,
        &sir,
        &data.index,
        &sid,
        0,
        b"lookup-index-link",
    )
    .unwrap();
    let value_link = projection::prove(
        &Direct,
        &s,
        &w,
        &roots.value,
        &svr,
        &data.value,
        &svd,
        0,
        b"lookup-value-link",
    )
    .unwrap();
    let low = range::prove(&Direct, &s, &sir, sid.clone(), &index_integer, 0, 19).unwrap();
    let high = range::prove(
        &Direct,
        &s,
        &sir,
        sid.clone(),
        &index_integer,
        -((1 << 18) - 1),
        19,
    )
    .unwrap();
    eprintln!("q14_linked_lookup_prove={:?}", start.elapsed());
    let start = std::time::Instant::now();
    lookup::verify(&Direct, &w, &roots, &proof).unwrap();
    projection::verify(
        &Direct,
        &s,
        &w,
        &roots.index,
        &sir,
        0,
        b"lookup-index-link",
        &index_link,
    )
    .unwrap();
    projection::verify(
        &Direct,
        &s,
        &w,
        &roots.value,
        &svr,
        0,
        b"lookup-value-link",
        &value_link,
    )
    .unwrap();
    range::verify(&Direct, &s, &sir, 0, 19, &low).unwrap();
    range::verify(&Direct, &s, &sir, -((1 << 18) - 1), 19, &high).unwrap();
    eprintln!("q14_linked_lookup_verify={:?}", start.elapsed());
    assert!(projection::verify(
        &Direct,
        &s,
        &w,
        &roots.value,
        &sir,
        0,
        b"lookup-value-link",
        &value_link
    )
    .is_err());
}

mod support;

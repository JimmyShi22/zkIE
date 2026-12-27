//! Optional real Q/K tensor range fixture; no model-specific behavior in Core.
use std::time::Instant;
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        opening::{OpeningBoundary, OpeningRole},
        range,
    },
    OpeningVerifier,
};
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
        b.open(d, p, c).map_err(|_| "open")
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
#[test]
#[ignore = "requires externally supplied 12-head integer tensor"]
fn real_64k_tensor_range() {
    let bytes = std::fs::read(std::env::var("ZKIE_RANGE_VALUES").unwrap()).unwrap();
    assert_eq!(bytes.len(), 12 * 64 * 64 * 8);
    let mut values: Vec<i64> = bytes
        .chunks_exact(8)
        .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
        .collect();
    values.resize(16 * 64 * 64, 0);
    let table: Vec<_> = values.iter().copied().map(range::signed).collect();
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 16,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let t = Instant::now();
    let (root, data) = b.commit(&table, &mut b.context()).unwrap();
    eprintln!("source_commit={:?}", t.elapsed());
    let t = Instant::now();
    let p = range::prove_bound(
        &Direct,
        &b,
        &root,
        data,
        &values,
        -(1 << 27),
        28,
        b"tensor-range-fixture",
    )
    .unwrap();
    eprintln!("tensor_range_prove={:?}", t.elapsed());
    let t = Instant::now();
    range::verify_bound(
        &Direct,
        &b,
        &root,
        -(1 << 27),
        28,
        &p,
        b"tensor-range-fixture",
    )
    .unwrap();
    eprintln!("tensor_range_verify={:?}", t.elapsed());
}

mod support;

//! Masked row component integration, not complete Softmax verification.
use support::legacy_softmax_lookup::{prove_lookup, verify_lookup};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::causal_softmax::rows::{prove_rows, verify_rows};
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
#[ignore = "requires generated real EXP table"]
fn lookup_mask_and_row_sum_are_connected() {
    let dir = std::env::var("ZKIE_SOFTMAX_NUMERIC").unwrap();
    let bytes = std::fs::read(format!("{dir}/exp-q10-q20.i64le")).unwrap();
    let table: Vec<i64> = bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let t = backend(8);
    let r = backend(5);
    let w = backend(15);
    let delta: Vec<_> = (0..256)
        .map(|i| -((i % 16000) as i64) * (1i64 << 41))
        .collect();
    let (raw, lookup, lw) = prove_lookup(
        &t,
        &w,
        10,
        16,
        zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        &delta,
        &table,
        b"row-test",
    )
    .unwrap();
    let mut padded: Vec<_> = table.iter().map(|&v| Scalar::new(v as u64)).collect();
    padded.resize(1 << 15, Scalar::new(0));
    let (table_root, _) = w.commit(&padded, &mut w.context()).unwrap();
    verify_lookup(
        &t,
        &w,
        10,
        16,
        zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        &table_root,
        b"row-test",
        &lookup,
    )
    .unwrap();
    let mask: Vec<i64> = (0..256).map(|i| i64::from(i % 8 <= i / 8 % 8)).collect();
    let (masked, sums, mask_root, proof, _) = prove_rows(
        &r,
        &t,
        &raw,
        lookup.output_root(),
        &lw.output,
        &mask,
        b"row-test",
    )
    .unwrap();
    let actual_mask: Vec<_> = mask.iter().map(|&x| Scalar::new(x as u64)).collect();
    let (expected, _) = t.commit(&actual_mask, &mut t.context()).unwrap();
    assert!(mask_root == expected);
    verify_rows(&r, &t, lookup.output_root(), &expected, b"row-test", &proof).unwrap();
    assert!(verify_rows(&r, &t, lookup.output_root(), &expected, b"wrong", &proof).is_err());
    let mut corrupt = actual_mask;
    corrupt[1] = Scalar::new(1);
    let (wrong, _) = t.commit(&corrupt, &mut t.context()).unwrap();
    assert!(verify_rows(&r, &t, lookup.output_root(), &wrong, b"row-test", &proof).is_err());
    for i in 0..256 {
        assert_eq!(masked[i], raw[i] * mask[i]);
    }
    for i in 0..32 {
        assert_eq!(sums[i], masked[i * 8..i * 8 + 8].iter().sum());
    }
}

mod support;

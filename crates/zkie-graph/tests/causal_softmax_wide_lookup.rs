#![cfg(feature = "research-test-hooks")]
//! Isolated synthetic Lookup adapter test, not full Model acceptance.
use zkie_core::{
    pcs::whir::{Parameters, Scalar},
    protocols::{
        range,
        tensor::{axis_map::AxisMap, public},
    },
};
use zkie_graph::node::op_node::causal_softmax::wide_lookup as wide;
mod support;
#[test]
fn wide_lookup_binds_source_table_shape_and_precision() {
    for bits in [0, 16] {
        run_lookup(bits);
    }
}
fn run_lookup(range_chunk_bits: u8) {
    let mk = |n| {
        support::backend(Parameters {
            version: 1,
            num_variables: n,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap()
    };
    let rows = mk(5);
    let tensor = mk(6);
    let table_backend = mk(14);
    let b = 1i64 << 62;
    let extra = 1i64 << 55;
    let c = wide::Config {
        score_bound_bits: 62,
        c_extra: extra,
        range_chunk_bits,
        exp_fraction_bits: 10,
        exp_clip_magnitude: 12,
        output_bits: 15,
    };
    let row_values = (0..32)
        .map(|i| match i % 3 {
            0 => -b,
            1 => 0,
            _ => b + extra,
        })
        .collect::<Vec<_>>();
    let scores = (0..64)
        .map(|i| {
            if i % 2 == 0 {
                -b
            } else {
                row_values[i / 2].min(b)
            }
        })
        .collect::<Vec<_>>();
    let cutoff = 12usize << 10;
    let table = (0..=cutoff)
        .map(|i| ((i * 32768) / cutoff) as i64)
        .collect::<Vec<_>>();
    let mut padded = table
        .iter()
        .map(|&x| Scalar::new(x as u64))
        .collect::<Vec<_>>();
    padded.resize(1 << 14, Scalar::new(0));
    let (root, data) = table_backend
        .commit(&padded, &mut table_backend.context())
        .unwrap();
    let map = AxisMap::new(6, (1..6).collect()).unwrap();
    let (out, mut p, _w, claim) = wide::prove(
        &rows,
        &tensor,
        &table_backend,
        &map,
        c,
        &scores,
        &row_values,
        &table,
        &root,
        &data,
        b"request",
    )
    .unwrap();
    assert_eq!(
        claim,
        wide::verify(
            &rows,
            &tensor,
            &table_backend,
            &map,
            c,
            &root,
            &p,
            b"request"
        )
        .unwrap()
    );
    assert_eq!(
        claim.value,
        public::evaluate(&claim.point, |i| range::signed(scores[i])).unwrap()
    );
    let a = 1i128 << 41;
    for i in 0..64 {
        let d = i128::from(scores[i]) - i128::from(row_values[i / 2]);
        let q = (d + a / 2).div_euclid(a);
        let index = (q + cutoff as i128).max(0) as usize;
        assert_eq!(out[i], table[index]);
    }
    assert!(wide::verify(&rows, &tensor, &table_backend, &map, c, &root, &p, b"wrong").is_err());
    assert!(wide::verify(
        &rows,
        &tensor,
        &table_backend,
        &map,
        wide::Config {
            output_bits: 16,
            ..c
        },
        &root,
        &p,
        b"request"
    )
    .is_err());
    p.research_swap_flag_tail();
    assert!(wide::verify(
        &rows,
        &tensor,
        &table_backend,
        &map,
        c,
        &root,
        &p,
        b"request"
    )
    .is_err());
    p.research_swap_flag_tail();
    p.research_swap_remainder_tail();
    assert!(wide::verify(
        &rows,
        &tensor,
        &table_backend,
        &map,
        c,
        &root,
        &p,
        b"request"
    )
    .is_err());
    p.research_swap_remainder_tail();
    let (wrong_root, _) = table_backend
        .commit(&vec![Scalar::new(0); 1 << 14], &mut table_backend.context())
        .unwrap();
    assert!(wide::verify(
        &rows,
        &tensor,
        &table_backend,
        &map,
        c,
        &wrong_root,
        &p,
        b"request"
    )
    .is_err());
}

//! Selection constraints only; the row maxima and sums must also be linked.
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::causal_softmax::selection::{prove_selection, verify_selection};
fn backend() -> Backend {
    Backend::new(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap()
}
#[test]
fn selection_including_zero_offset_and_adjacent_row() {
    let b = backend();
    let maxima: Vec<i64> = (0..32)
        .map(|i| {
            if i == 0 {
                -(1i64 << 60)
            } else if i == 1 {
                1i64 << 60
            } else {
                i as i64
            }
        })
        .collect();
    let offsets: Vec<u32> = (0..32)
        .map(|i| {
            if i % 2 == 0 {
                0
            } else if i == 1 {
                1 << 18
            } else {
                i as u32
            }
        })
        .collect();
    let curr = vec![1i64 << 20; 32];
    let prev: Vec<i64> = offsets
        .iter()
        .map(|&q| if q == 0 { 0 } else { (1 << 20) + 1 })
        .collect();
    let cs: Vec<_> = curr.iter().map(|&x| Scalar::new(x as u64)).collect();
    let ps: Vec<_> = prev.iter().map(|&x| Scalar::new(x as u64)).collect();
    let (cr, cd) = b.commit(&cs, &mut b.context()).unwrap();
    let (pr, pd) = b.commit(&ps, &mut b.context()).unwrap();
    let (c, proof, _) =
        prove_selection(&b, &maxima, &offsets, &curr, &prev, &cr, &cd, &pr, &pd).unwrap();
    verify_selection(&b, &cr, &pr, &proof).unwrap();
    for i in 0..32 {
        assert_eq!(c[i], maxima[i] + i64::from(offsets[i]) * (1i64 << 37));
    }
    let mut bad = prev.clone();
    bad[1] = 1 << 20;
    assert!(prove_selection(&b, &maxima, &offsets, &curr, &bad, &cr, &cd, &pr, &pd).is_err());
    let mut bad_offsets = offsets.clone();
    bad_offsets[1] = (1 << 18) + 1;
    assert!(prove_selection(&b, &maxima, &bad_offsets, &curr, &prev, &cr, &cd, &pr, &pd).is_err());
    let mut invalid_sum = cs.clone();
    invalid_sum[0] = Scalar::new((1 << 20) + 1);
    let (invalid_root, _) = b.commit(&invalid_sum, &mut b.context()).unwrap();
    assert!(verify_selection(&b, &invalid_root, &pr, &proof).is_err());
    let mut bad_curr = curr.clone();
    bad_curr[0] += 1;
    assert!(prove_selection(&b, &maxima, &offsets, &bad_curr, &prev, &cr, &cd, &pr, &pd).is_err());
    let mut wrong = ps;
    wrong[1] = Scalar::new(1);
    let (wr, _) = b.commit(&wrong, &mut b.context()).unwrap();
    assert!(verify_selection(&b, &cr, &wr, &proof).is_err());
    assert!(
        proof.c_root().is_some() && proof.maximum_root().is_some() && proof.offset_root().is_some()
    );
}

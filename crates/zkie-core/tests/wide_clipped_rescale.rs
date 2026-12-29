#![cfg(feature = "research-test-hooks")]

use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::opening::{OpeningBoundary, OpeningRole};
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

mod support;
use zkie_core::protocols::{
    division::clipped_rescale::wide,
    range,
    tensor::{axis_map::AxisMap, bounded_signed_limb as limb, public},
};
#[test]
fn wide_integer_relation_closes_to_source_and_rejects_changes() {
    for bits in [0, 16] {
        run_relation(bits);
    }
}
fn run_relation(range_chunk_bits: u8) {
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
    let b = 1i64 << 62;
    let extra = 1i64 << 55;
    let a = 1i64 << 37;
    let cutoff = 12 * (1i64 << 14);
    let c = wide::Config {
        bound_bits: 62,
        extra,
        shift: 37,
        cutoff,
        range_chunk_bits,
    };
    let rv = (0..32)
        .map(|i| match i % 4 {
            0 => -b,
            1 => 0,
            2 => b,
            _ => b + extra,
        })
        .collect::<Vec<_>>();
    let xs = (0..64)
        .map(|i| {
            let row = rv[i / 2];
            if i % 2 == 0 {
                -b
            } else {
                row.min(b)
            }
        })
        .collect::<Vec<_>>();
    let w = wide::compute(c, &xs, &rv, |i| i / 2).unwrap();
    assert!(xs
        .iter()
        .zip((0..64).map(|i| rv[i / 2]))
        .any(|(&x, y)| i128::from(x) - i128::from(y) < i128::from(i64::MIN)));
    for n in 0..64 {
        let d = i128::from(xs[n]) - i128::from(rv[n / 2]);
        let q = (d + i128::from(a / 2)).div_euclid(i128::from(a));
        assert_eq!(i128::from(w.index[n]), (q + i128::from(cutoff)).max(0));
    }
    let rw = limb::compute(
        limb::Config {
            limb_bits: 62,
            extra,
        },
        &rv,
    )
    .unwrap();
    let (rc, rd) = rows
        .commit(
            &rv.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut rows.context(),
        )
        .unwrap();
    let (rr, rdata) = limb::commit(&rows, &rw).unwrap();
    let (roots, data) = wide::commit(&tensor, &w).unwrap();
    let map = AxisMap::new(6, (1..6).collect()).unwrap();
    let (p, claim) = wide::prove(
        &Direct, &rows, &tensor, &map, c, &rc, &rd, &rw, &rr, &rdata, &roots, &data, &w, b"request",
    )
    .unwrap();
    let verified = wide::verify_unchecked_for_research(
        &Direct, &rows, &tensor, &map, c, &rc, &rr, &roots, &p, b"request",
    )
    .unwrap();
    assert_eq!(claim, verified);
    assert_eq!(
        claim.value,
        public::evaluate(&claim.point, |i| range::signed(xs[i])).unwrap()
    );
    assert!(wide::verify_unchecked_for_research(
        &Direct, &rows, &tensor, &map, c, &rc, &rr, &roots, &p, b"wrong"
    )
    .is_err());
    assert!(wide::verify_unchecked_for_research(
        &Direct,
        &rows,
        &tensor,
        &map,
        wide::Config {
            cutoff: cutoff - 1,
            ..c
        },
        &rc,
        &rr,
        &roots,
        &p,
        b"request"
    )
    .is_err());
    let wrong = AxisMap::new(6, vec![0, 2, 3, 4, 5]).unwrap();
    assert!(wide::verify_unchecked_for_research(
        &Direct, &rows, &tensor, &wrong, c, &rc, &rr, &roots, &p, b"request"
    )
    .is_err());
    let mut invalid = w.clone();
    invalid.remainder[0] = (a - 1) as i64;
    let (br, bd) = wide::commit(&tensor, &invalid).unwrap();
    match wide::prove(
        &Direct, &rows, &tensor, &map, c, &rc, &rd, &rw, &rr, &rdata, &br, &bd, &invalid,
        b"request",
    ) {
        Ok((bp, bc)) => assert!(
            wide::verify_unchecked_for_research(
                &Direct, &rows, &tensor, &map, c, &rc, &rr, &br, &bp, b"request"
            )
            .is_err()
                || bc.value != public::evaluate(&bc.point, |i| range::signed(xs[i])).unwrap()
        ),
        Err(_) => {}
    }
    assert!(wide::compute(c, &[1], &[0], |_| 0).is_err());
}

#[test]
fn wide_index_is_bound_to_heterogeneous_lookup() {
    use zkie_core::protocols::lookup::logup_indexed as lookup;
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
    let table_backend = mk(5);
    let config = wide::Config {
        bound_bits: 20,
        extra: 1 << 12,
        shift: 10,
        cutoff: 12,
        range_chunk_bits: 0,
    };
    let row_values = (0..32)
        .map(|i| if i % 2 == 0 { 0 } else { 1 << 20 })
        .collect::<Vec<_>>();
    let scores = (0..64)
        .map(|i| {
            if i % 2 == 0 {
                -20000
            } else {
                row_values[i / 2]
            }
        })
        .collect::<Vec<_>>();
    let w = wide::compute(config, &scores, &row_values, |i| i / 2).unwrap();
    let (row_root, row_data) = rows
        .commit(
            &row_values
                .iter()
                .copied()
                .map(range::signed)
                .collect::<Vec<_>>(),
            &mut rows.context(),
        )
        .unwrap();
    let lw = limb::compute(
        limb::Config {
            limb_bits: 20,
            extra: 1 << 12,
        },
        &row_values,
    )
    .unwrap();
    let (lr, ld) = limb::commit(&rows, &lw).unwrap();
    let (roots, data) = wide::commit(&tensor, &w).unwrap();
    let map = AxisMap::new(6, (1..6).collect()).unwrap();
    let (proof, claim) = wide::prove(
        &Direct,
        &rows,
        &tensor,
        &map,
        config,
        &row_root,
        &row_data,
        &lw,
        &lr,
        &ld,
        &roots,
        &data,
        &w,
        b"lookup-request",
    )
    .unwrap();
    assert_eq!(
        claim,
        wide::verify_unchecked_for_research(
            &Direct,
            &rows,
            &tensor,
            &map,
            config,
            &row_root,
            &lr,
            &roots,
            &proof,
            b"lookup-request"
        )
        .unwrap()
    );
    assert_eq!(
        claim.value,
        public::evaluate(&claim.point, |i| range::signed(scores[i])).unwrap()
    );
    let table = (0..32)
        .map(|i| Scalar::new(if i <= 12 { i as u64 } else { 0 }))
        .collect::<Vec<_>>();
    let indices = w.index.iter().map(|&i| i as usize).collect::<Vec<_>>();
    let values = indices.iter().map(|&i| table[i]).collect::<Vec<_>>();
    let (vr, vd) = tensor.commit(&values, &mut tensor.context()).unwrap();
    let (tr, td) = table_backend
        .commit(&table, &mut table_backend.context())
        .unwrap();
    let lookup_roots = lookup::Roots {
        index: roots.index.clone(),
        value: vr,
        table: tr,
    };
    let lookup_data = lookup::Data {
        index: data.index.clone(),
        value: vd,
        table: td,
    };
    let flags = w
        .flag
        .iter()
        .copied()
        .map(range::signed)
        .collect::<Vec<_>>();
    let tag = lookup::TaggedWitness {
        statement: lookup::TaggedStatement {
            flag: &roots.flag,
            valid_length: 13,
            endpoint: 12,
        },
        flag_data: &data.flag,
        flag_values: &flags,
    };
    let lp = lookup::prove_tagged_heterogeneous(
        &Direct,
        &tensor,
        &table_backend,
        &lookup_roots,
        &lookup_data,
        &indices,
        &values,
        &table,
        b"lookup-request",
        &tag,
    )
    .unwrap();
    let receipt = lookup::verify_tagged_heterogeneous(
        &Direct,
        &tensor,
        &table_backend,
        &lookup_roots,
        &lp,
        b"lookup-request",
        &tag.statement,
    )
    .unwrap();
    assert_eq!(
        claim,
        wide::verify(
            &Direct,
            &rows,
            &tensor,
            &map,
            config,
            &row_root,
            &lr,
            &roots,
            &proof,
            b"lookup-request",
            &receipt
        )
        .unwrap()
    );
    let wrong_tensor = mk(7);
    assert!(wide::verify(
        &Direct,
        &rows,
        &wrong_tensor,
        &map,
        config,
        &row_root,
        &lr,
        &roots,
        &proof,
        b"lookup-request",
        &receipt
    )
    .is_err());
    let mut wrong = values.clone();
    wrong[0] += Scalar::new(1);
    let (wr, wd) = tensor.commit(&wrong, &mut tensor.context()).unwrap();
    let wrong_roots = lookup::Roots {
        index: roots.index.clone(),
        value: wr,
        table: lookup_roots.table.clone(),
    };
    let wrong_data = lookup::Data {
        index: data.index.clone(),
        value: wd,
        table: lookup_data.table.clone(),
    };
    assert!(lookup::prove_tagged_heterogeneous(
        &Direct,
        &tensor,
        &table_backend,
        &wrong_roots,
        &wrong_data,
        &indices,
        &wrong,
        &table,
        b"lookup-request",
        &tag
    )
    .is_err());
}

use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::lookup::logup_tensor as lookup;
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
#[test]
fn indexed_tensor_dimensions_and_wrong_entries() {
    for n in [7, 8, 9] {
        let b = support::backend(Parameters {
            version: 1,
            num_variables: n,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let len = 1usize << n;
        let table: Vec<_> = (0..len).map(|i| Scalar::new((i * i + 7) as u64)).collect();
        let indices: Vec<_> = (0..len).map(|i| (i * 17) % len).collect();
        let idx: Vec<_> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
        let vals: Vec<_> = indices.iter().map(|&i| table[i]).collect();
        let (ir, id) = b.commit(&idx, &mut b.context()).unwrap();
        let (vr, vd) = b.commit(&vals, &mut b.context()).unwrap();
        let (tr, td) = b.commit(&table, &mut b.context()).unwrap();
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
        let mut p = lookup::prove(&Direct, &b, &roots, &data, &indices, &vals, &table).unwrap();
        assert!(lookup::verify(&Direct, &b, &roots, &p).is_ok());
        p.research_shift_query_value(Scalar::new(1));
        assert!(lookup::verify(&Direct, &b, &roots, &p).is_err());
        let mut invalid = indices.clone();
        invalid[0] = len;
        assert!(lookup::prove(&Direct, &b, &roots, &data, &invalid, &vals, &table).is_err());
    }
}

#[test]
#[ignore = "requires the real Q14 EXP table and substantial serial resources"]
fn real_q14_table_roundtrip() {
    let path = std::env::var("ZKIE_EXP_Q14_TABLE").expect("table path");
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len(), 262_145 * 8);
    let mut table: Vec<_> = bytes
        .chunks_exact(8)
        .map(|chunk| Scalar::new(u64::from_le_bytes(chunk.try_into().unwrap())))
        .collect();
    let valid = table.len();
    table.resize(valid.next_power_of_two(), Scalar::new(0));
    let n = table.len().trailing_zeros() as usize;
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let indices: Vec<_> = (0..table.len()).map(|i| (i * 17) % valid).collect();
    let index: Vec<_> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
    let value: Vec<_> = indices.iter().map(|&i| table[i]).collect();
    let (ir, id) = backend.commit(&index, &mut backend.context()).unwrap();
    let (vr, vd) = backend.commit(&value, &mut backend.context()).unwrap();
    let (tr, td) = backend.commit(&table, &mut backend.context()).unwrap();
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
    let proof = lookup::prove(&Direct, &backend, &roots, &data, &indices, &value, &table).unwrap();
    eprintln!(
        "q14_generic_lookup_prove={:?} domain={} valid={}",
        start.elapsed(),
        table.len(),
        valid
    );
    let start = std::time::Instant::now();
    lookup::verify(&Direct, &backend, &roots, &proof).unwrap();
    eprintln!("q14_generic_lookup_verify={:?}", start.elapsed());
}

#[test]
fn tensor_and_legacy_domains_are_distinct() {
    use zkie_core::protocols::lookup::logup_indexed as legacy;
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let indices: Vec<_> = (0..256).collect();
    let values: Vec<_> = indices
        .iter()
        .map(|&i| Scalar::new((i * 3 + 1) as u64))
        .collect();
    let index: Vec<_> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
    let (ir, id) = backend.commit(&index, &mut backend.context()).unwrap();
    let (vr, vd) = backend.commit(&values, &mut backend.context()).unwrap();
    let (tr, td) = backend.commit(&values, &mut backend.context()).unwrap();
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
    let tensor =
        lookup::prove(&Direct, &backend, &roots, &data, &indices, &values, &values).unwrap();
    let legacy_indices: Vec<u8> = indices.iter().map(|&i| i as u8).collect();
    let old = legacy::prove(
        &Direct,
        &backend,
        &roots,
        &data,
        &legacy_indices,
        &values,
        &values,
    )
    .unwrap();
    assert!(lookup::verify(&Direct, &backend, &roots, &tensor).is_ok());
    assert!(legacy::verify(&Direct, &backend, &roots, &old).is_ok());
    assert!(legacy::verify(&Direct, &backend, &roots, &tensor).is_err());
    assert!(lookup::verify(&Direct, &backend, &roots, &old).is_err());
}

mod support;

#[test]
fn heterogeneous_query_and_table_domains() {
    use zkie_core::protocols::lookup::logup_indexed as hetero;
    for (qn, tn) in [(6, 8), (7, 7), (8, 6)] {
        let mk = |n| {
            support::backend(Parameters {
                version: 1,
                num_variables: n,
                security_bits: 32,
                pow_bits: 10,
            })
            .unwrap()
        };
        let qb = mk(qn);
        let tb = mk(tn);
        let qlen = 1usize << qn;
        let tlen = 1usize << tn;
        let table: Vec<_> = (0..tlen).map(|i| Scalar::new((3 * i + 7) as u64)).collect();
        let indices: Vec<_> = (0..qlen).map(|i| (i * 7) % (tlen / 2)).collect();
        let index: Vec<_> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
        let values: Vec<_> = indices.iter().map(|&i| table[i]).collect();
        let (ir, id) = qb.commit(&index, &mut qb.context()).unwrap();
        let (vr, vd) = qb.commit(&values, &mut qb.context()).unwrap();
        let (tr, td) = tb.commit(&table, &mut tb.context()).unwrap();
        let roots = hetero::Roots {
            index: ir,
            value: vr,
            table: tr,
        };
        let data = hetero::Data {
            index: id,
            value: vd,
            table: td,
        };
        let proof = hetero::prove_heterogeneous(
            &Direct,
            &qb,
            &tb,
            &roots,
            &data,
            &indices,
            &values,
            &table,
            b"hetero-test",
        )
        .unwrap();
        hetero::verify_heterogeneous(&Direct, &qb, &tb, &roots, &proof, b"hetero-test").unwrap();
        assert!(hetero::verify_heterogeneous(&Direct, &qb, &tb, &roots, &proof, b"wrong").is_err());
        let mut corrupted = proof;
        corrupted.research_shift_count_value(Scalar::new(1));
        assert!(hetero::verify_heterogeneous(
            &Direct,
            &qb,
            &tb,
            &roots,
            &corrupted,
            b"hetero-test"
        )
        .is_err());
        let mut wrong_pair = values.clone();
        wrong_pair[0] += Scalar::new(1);
        let (wrong_root, wrong_data) = qb.commit(&wrong_pair, &mut qb.context()).unwrap();
        let wrong_roots = hetero::Roots {
            index: roots.index.clone(),
            value: wrong_root,
            table: roots.table.clone(),
        };
        let wrong_data = hetero::Data {
            index: data.index.clone(),
            value: wrong_data,
            table: data.table.clone(),
        };
        assert!(hetero::prove_heterogeneous(
            &Direct,
            &qb,
            &tb,
            &wrong_roots,
            &wrong_data,
            &indices,
            &wrong_pair,
            &table,
            b"hetero-test"
        )
        .is_err());
        corrupted.research_shift_count_value(Scalar::new(0) - Scalar::new(1));
        let (wrong_counts_root, _) = tb
            .commit(&vec![Scalar::new(0); tlen], &mut tb.context())
            .unwrap();
        corrupted.research_replace_count_root(wrong_counts_root);
        assert!(hetero::verify_heterogeneous(
            &Direct,
            &qb,
            &tb,
            &roots,
            &corrupted,
            b"hetero-test"
        )
        .is_err());
        let mut invalid = indices.clone();
        invalid[0] = tlen;
        assert!(hetero::prove_heterogeneous(
            &Direct,
            &qb,
            &tb,
            &roots,
            &data,
            &invalid,
            &values,
            &table,
            b"hetero-test"
        )
        .is_err());
        let mut wrong = values.clone();
        wrong[0] += Scalar::new(1);
        assert!(hetero::prove_heterogeneous(
            &Direct,
            &qb,
            &tb,
            &roots,
            &data,
            &indices,
            &wrong,
            &table,
            b"hetero-test"
        )
        .is_err());
    }
}

#[test]
fn tagged_prefix_lookup_binds_endpoint_and_rejects_padding() {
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
    let query = mk(6);
    let table_backend = mk(5);
    let valid_length = 21usize;
    let endpoint = 20usize;
    let table = (0..32)
        .map(|i| Scalar::new((i * 3) as u64))
        .collect::<Vec<_>>();
    let indices = (0..64).map(|i| i % valid_length).collect::<Vec<_>>();
    let values = indices.iter().map(|&i| table[i]).collect::<Vec<_>>();
    let flags = indices
        .iter()
        .map(|&i| Scalar::new(u64::from(i == endpoint)))
        .collect::<Vec<_>>();
    let idx = indices
        .iter()
        .map(|&i| Scalar::new(i as u64))
        .collect::<Vec<_>>();
    let (ir, id) = query.commit(&idx, &mut query.context()).unwrap();
    let (vr, vd) = query.commit(&values, &mut query.context()).unwrap();
    let (fr, fd) = query.commit(&flags, &mut query.context()).unwrap();
    let (tr, td) = table_backend
        .commit(&table, &mut table_backend.context())
        .unwrap();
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
    let tag = lookup::TaggedStatement {
        flag: &fr,
        valid_length,
        endpoint,
    };
    let witness = lookup::TaggedWitness {
        statement: tag,
        flag_data: &fd,
        flag_values: &flags,
    };
    let mut p = lookup::prove_tagged_heterogeneous(
        &Direct,
        &query,
        &table_backend,
        &roots,
        &data,
        &indices,
        &values,
        &table,
        b"tagged",
        &witness,
    )
    .unwrap();
    lookup::verify_tagged_heterogeneous(
        &Direct,
        &query,
        &table_backend,
        &roots,
        &p,
        b"tagged",
        &witness.statement,
    )
    .unwrap();
    assert!(lookup::verify_tagged_heterogeneous(
        &Direct,
        &query,
        &table_backend,
        &roots,
        &p,
        b"wrong",
        &witness.statement
    )
    .is_err());
    p.research_shift_flag_value(Scalar::new(1));
    assert!(lookup::verify_tagged_heterogeneous(
        &Direct,
        &query,
        &table_backend,
        &roots,
        &p,
        b"tagged",
        &witness.statement
    )
    .is_err());
    p.research_shift_flag_value(-Scalar::new(1));
    let changed = lookup::TaggedStatement {
        flag: &fr,
        valid_length: 20,
        endpoint: 19,
    };
    assert!(lookup::verify_tagged_heterogeneous(
        &Direct,
        &query,
        &table_backend,
        &roots,
        &p,
        b"tagged",
        &changed
    )
    .is_err());
    let (wrong_flag, _) = query
        .commit(&vec![Scalar::new(0); 64], &mut query.context())
        .unwrap();
    let changed = lookup::TaggedStatement {
        flag: &wrong_flag,
        valid_length,
        endpoint,
    };
    assert!(lookup::verify_tagged_heterogeneous(
        &Direct,
        &query,
        &table_backend,
        &roots,
        &p,
        b"tagged",
        &changed
    )
    .is_err());
    let mut invalid = indices.clone();
    invalid[0] = valid_length;
    assert!(lookup::prove_tagged_heterogeneous(
        &Direct,
        &query,
        &table_backend,
        &roots,
        &data,
        &invalid,
        &values,
        &table,
        b"tagged",
        &witness
    )
    .is_err());
    let mut wrong_flags = flags.clone();
    wrong_flags[0] = Scalar::new(1);
    let (wf, wfd) = query.commit(&wrong_flags, &mut query.context()).unwrap();
    let bad = lookup::TaggedWitness {
        statement: lookup::TaggedStatement {
            flag: &wf,
            valid_length,
            endpoint,
        },
        flag_data: &wfd,
        flag_values: &wrong_flags,
    };
    assert!(lookup::prove_tagged_heterogeneous(
        &Direct,
        &query,
        &table_backend,
        &roots,
        &data,
        &indices,
        &values,
        &table,
        b"tagged",
        &bad
    )
    .is_err());
}

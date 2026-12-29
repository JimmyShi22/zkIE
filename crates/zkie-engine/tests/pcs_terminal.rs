use zkie_core::{
    pcs::whir::{Backend, Parameters, Scalar},
    OpeningVerifier, Transcript,
};
use zkie_engine::{execution::resources::ExecutionResources, pcs::PcsEngine};
#[test]
fn receipts_bind_intermediate_values_and_group_multiple_contexts() {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 7,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let table: Vec<_> = (0..128).map(|i| Scalar::new(i * i + 7)).collect();
    let (root, data) = b.commit(&table, &mut b.context()).unwrap();
    let point = vec![Scalar::new(3); 7];
    // The legacy immediate event feeds the following challenge.
    let mut old = b.context();
    b.bind_commitment(&root, &mut old).unwrap();
    let (_, old_value) = b.open(data.clone(), &point, &mut old).unwrap();
    let expected = old.challenge(b"dependent-challenge");
    let session = PcsEngine::new(b"request".to_vec()).unwrap();
    let scope = session.enter();
    let mut c = b.context();
    b.bind_commitment(&root, &mut c).unwrap();
    let (early, value) = b.open(data.clone(), &point, &mut c).unwrap();
    assert_eq!(value, old_value);
    let receipt_challenge = c.challenge(b"dependent-challenge");
    assert_ne!(expected, receipt_challenge);
    let other = vec![Scalar::new(5); 7];
    let (last, last_value) = b.open(data.clone(), &other, &mut c).unwrap();
    drop(c);
    let mut branch = b.context();
    branch.append(b"other-branch", b"1");
    b.bind_commitment(&root, &mut branch).unwrap();
    let (again, again_value) = b.open(data, &point, &mut branch).unwrap();
    drop(branch);
    drop(scope);
    let (proof, counts) = session.finish_prover().unwrap();
    assert_eq!(counts.immediate, 0);
    assert_eq!(counts.batches, 1);
    assert_eq!(counts.claims, 3);
    let verification = PcsEngine::new(b"request".to_vec()).unwrap();
    let scope = verification.enter();
    let mut c = b.context();
    b.bind_commitment(&root, &mut c).unwrap();
    b.verify_opening(&root, &point, &value, &early, &mut c)
        .unwrap();
    assert_eq!(receipt_challenge, c.challenge(b"dependent-challenge"));
    b.verify_opening(&root, &other, &last_value, &last, &mut c)
        .unwrap();
    drop(c);
    let mut branch = b.context();
    branch.append(b"other-branch", b"1");
    b.bind_commitment(&root, &mut branch).unwrap();
    b.verify_opening(&root, &point, &again_value, &again, &mut branch)
        .unwrap();
    drop(branch);
    drop(scope);
    let verified = verification.finish_verifier(&proof).unwrap();
    assert_eq!(verified.batches, 1);
    assert_eq!(verified.claims, 3);
    let omitted = PcsEngine::new(b"request".to_vec()).unwrap();
    assert!(omitted.finish_verifier(&proof).is_err());
    let wrong = PcsEngine::new(b"request".to_vec()).unwrap();
    let scope = wrong.enter();
    let mut c = b.context();
    b.bind_commitment(&root, &mut c).unwrap();
    assert!(b
        .verify_opening(&root, &point, &value, &last, &mut c)
        .is_err());
    let _ = c.challenge(b"dependent-challenge");
    drop(c);
    drop(scope);
    assert!(wrong.finish_verifier(&proof).is_err());
}

#[test]
fn ready_stacking_heterogeneous_views_and_barrier_opening() {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 7,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let tables: Vec<Vec<_>> = [32, 128]
        .into_iter()
        .map(|n| (0..n).map(|i| Scalar::new(i as u64 + 11)).collect())
        .collect();
    let session = PcsEngine::new(b"stacked-request".to_vec()).unwrap();
    let scope = session.enter();
    let ready = b.commit_ready(&tables).unwrap();
    let mut proofs = Vec::new();
    for (i, (root, data)) in ready.iter().enumerate() {
        let child = b.with_num_variables(if i == 0 { 5 } else { 7 }).unwrap();
        let point = vec![Scalar::new(3); child.num_variables()];
        let mut c = child.context();
        child.bind_commitment(root, &mut c).unwrap();
        let (early, v) = child.open(data.clone(), &point, &mut c).unwrap();
        let challenge = c.challenge(b"barrier");
        let (last, v2) = child.open(data.clone(), &point, &mut c).unwrap();
        assert_eq!(v, v2);
        drop(c);
        proofs.push((point, early, last, v, challenge));
    }
    drop(scope);
    let (batch, counts) = session.finish_prover().unwrap();
    assert_eq!(counts.batches, 1);
    assert_eq!(counts.stacked_polynomials, 2);
    let verify = PcsEngine::new(b"stacked-request".to_vec()).unwrap();
    let scope = verify.enter();
    for ((root, _), (point, early, last, v, challenge)) in ready.iter().zip(&proofs) {
        let child = b.with_num_variables(point.len()).unwrap();
        let mut c = child.context();
        child.bind_commitment(root, &mut c).unwrap();
        child.verify_opening(root, point, v, early, &mut c).unwrap();
        assert_eq!(c.challenge(b"barrier"), *challenge);
        child.verify_opening(root, point, v, last, &mut c).unwrap();
        drop(c);
    }
    drop(scope);
    assert_eq!(verify.finish_verifier(&batch).unwrap().batches, 1);
}

struct Direct;
impl zkie_core::protocols::opening::OpeningBoundary for Direct {
    fn open(
        &self,
        b: &Backend,
        _: zkie_core::protocols::opening::OpeningRole,
        _: &zkie_core::pcs::whir::Commitment,
        d: zkie_core::pcs::whir::ProverData,
        p: &Vec<Scalar>,
        c: &mut zkie_core::pcs::whir::Context,
    ) -> Result<(zkie_core::pcs::whir::Opening, Scalar), &'static str> {
        b.open(d, p, c).map_err(|_| "open")
    }
    fn verify(
        &self,
        b: &Backend,
        _: zkie_core::protocols::opening::OpeningRole,
        r: &zkie_core::pcs::whir::Commitment,
        p: &Vec<Scalar>,
        v: &Scalar,
        o: &zkie_core::pcs::whir::Opening,
        c: &mut zkie_core::pcs::whir::Context,
    ) -> Result<(), &'static str> {
        b.verify_opening(r, p, v, o, c).map_err(|_| "verify")
    }
}
#[test]
fn range_ready_group_preserves_native_child_domains() {
    use zkie_core::protocols::range;
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let values: Vec<i64> = (0..256).map(|i| i % 128 - 49).collect();
    let p = PcsEngine::new(b"range-request".to_vec()).unwrap();
    let scope = p.enter();
    let (proof, claim) =
        range::prove_virtual_bound(&Direct, &b, &values, -49, 7, b"range-request").unwrap();
    drop(scope);
    let (batches, counts) = p.finish_prover().unwrap();
    assert_eq!(counts.stacked_polynomials, 3);
    let v = PcsEngine::new(b"range-request".to_vec()).unwrap();
    let scope = v.enter();
    let checked =
        range::verify_virtual_bound(&Direct, &b, -49, 7, &proof, b"range-request").unwrap();
    assert_eq!(claim, checked);
    drop(scope);
    v.finish_verifier(&batches).unwrap();
}

#[test]
fn named_commit_reuses_only_the_same_logical_source() {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let p = PcsEngine::new(b"cache".to_vec()).unwrap();
    let scope = p.enter();
    let t = vec![vec![Scalar::new(7); 32]];
    let first = b.commit_ready_named(b"node-a/slot", &t).unwrap();
    let second = b.commit_ready_named(b"node-a/slot", &t).unwrap();
    assert!(first[0].0 == second[0].0);
    b.commit_ready_named(b"node-b/slot", &t).unwrap();
    let mut changed = t;
    changed[0][0] += Scalar::new(1);
    assert!(b.commit_ready_named(b"node-a/slot", &changed).is_err());
    drop(scope);
    let (_, counts) = p.finish_prover().unwrap();
    assert_eq!(counts.reused_commitments, 1);
    assert_eq!(counts.committed_polynomials, 2);
}
#[test]
fn live_context_cannot_finalize_or_cross_request_replay() {
    let p = PcsEngine::new(b"live".to_vec()).unwrap();
    let scope = p.enter();
    let b = Backend::new(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let c = b.context();
    assert!(p.finish_prover().is_err());
    drop(c);
    drop(scope);
    assert!(p.finish_prover().is_ok());
}

#[test]
fn serialized_receipt_binds_cross_context_message_and_requires_final_batch() {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 7,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let values: Vec<_> = (0..128).map(|i| Scalar::new(i * 9 + 1)).collect();
    let (root, data) = b.commit(&values, &mut b.context()).unwrap();
    let point = vec![Scalar::new(3); 7];
    let mut old = b.context();
    b.bind_commitment(&root, &mut old).unwrap();
    let (old_opening, value) = b.open(data.clone(), &point, &mut old).unwrap();
    let old_bytes = bincode::serialize(&old_opening).unwrap();
    let mut downstream = b.context();
    downstream.append(b"previous-proof", &old_bytes);
    let expected = downstream.challenge(b"next-relation");

    let session = PcsEngine::new(b"request".to_vec()).unwrap();
    let scope = session.enter();
    let mut ctx = b.context();
    b.bind_commitment(&root, &mut ctx).unwrap();
    let (opening, got) = b.open(data, &point, &mut ctx).unwrap();
    assert_eq!(got, value);
    drop(ctx);
    let bytes = bincode::serialize(&opening).unwrap();
    assert!(bytes != old_bytes); // explicitly versioned transcript/wire change
    let mut next = b.context();
    next.append(b"previous-proof", &bytes);
    let receipt_challenge = next.challenge(b"next-relation");
    assert_ne!(receipt_challenge, expected);
    drop(next);
    drop(scope);
    let (proof, counts) = session.finish_prover().unwrap();
    assert_eq!(proof.len(), 1);
    assert_eq!(counts.immediate, 0);
    assert_eq!(counts.claims, 1);

    let verification = PcsEngine::new(b"request".to_vec()).unwrap();
    let scope = verification.enter();
    let decoded = bincode::deserialize(&bytes).unwrap();
    let mut ctx = b.context();
    b.bind_commitment(&root, &mut ctx).unwrap();
    b.verify_opening(&root, &point, &value, &decoded, &mut ctx)
        .unwrap();
    drop(ctx);
    let mut next = b.context();
    next.append(b"previous-proof", &bytes);
    assert_eq!(next.challenge(b"next-relation"), receipt_challenge);
    drop(next);
    drop(scope);
    let counts = verification.finish_verifier(&proof).unwrap();
    assert_eq!(counts.immediate, 0);
    for mutation in 0..5 {
        let verification = PcsEngine::new(b"request".to_vec()).unwrap();
        let scope = verification.enter();
        let mut ctx = b.context();
        b.bind_commitment(&root, &mut ctx).unwrap();
        let mut wrong_point = point.clone();
        let mut wrong_value = value;
        let mut changed = bytes.clone();
        if mutation == 0 {
            wrong_point[0] += Scalar::new(1);
        }
        if mutation == 1 {
            wrong_value += Scalar::new(1);
        }
        if mutation == 2 {
            let n = changed.len();
            changed[n - 1] ^= 1;
        }
        let decoded = if mutation == 3 {
            bincode::deserialize(&old_bytes)
        } else {
            bincode::deserialize(&changed)
        };
        if decoded.is_err() {
            assert_eq!(mutation, 2);
            drop(ctx);
            drop(scope);
            assert!(verification.finish_verifier(&proof).is_err());
            continue;
        }
        let opening = decoded.unwrap();
        let local = b.verify_opening(&root, &wrong_point, &wrong_value, &opening, &mut ctx);
        drop(ctx);
        drop(scope);
        if mutation == 4 {
            assert!(local.is_ok());
            assert!(verification.finish_verifier(&[]).is_err());
        } else {
            if mutation == 3 {
                assert!(local.is_err());
            }
            assert!(verification.finish_verifier(&proof).is_err());
        }
    }
}

#[test]
fn configurable_stacking_preserves_native_domains_and_rejects_invalid_policy() {
    use zkie_core::pcs::whir::{batch::Shape, deferred::Runtime};
    use zkie_engine::pcs::PcsConfig;
    for cap in [20, 22, 23, 24, 25, 26, 27, 28, 29, 30] {
        let e = PcsEngine::with_config(
            b"config".to_vec(),
            PcsConfig {
                max_stacked_variables: cap,
            },
        )
        .unwrap();
        let shapes = vec![
            Shape {
                variables: 22,
                columns: 1
            };
            8
        ];
        let groups = e.group_ready(&shapes).unwrap();
        assert_eq!(groups.iter().sum::<usize>(), 8);
        assert!(groups
            .iter()
            .all(|&n| n == 1 || n * (1usize << 22) <= 1usize << cap));
    }
    assert!(PcsEngine::with_config(
        b"x".to_vec(),
        PcsConfig {
            max_stacked_variables: usize::MAX
        }
    )
    .is_err());
}

#[cfg(feature = "research-benchmarks")]
#[test]
fn compact_requests_preserve_barriers_and_reject_changed_obligations() {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let table: Vec<_> = (0..32).map(|i| Scalar::new(i * i + 3)).collect();
    let (root, data) = b.commit(&table, &mut b.context()).unwrap();
    let (wrong_root, _) = b
        .commit(&vec![Scalar::new(9); 32], &mut b.context())
        .unwrap();
    let points = [vec![Scalar::new(2); 5], vec![Scalar::new(3); 5]];
    let prover = PcsEngine::new(b"compact-request".to_vec()).unwrap();
    let scope = prover.enter();
    let mut c = b.context();
    b.bind_commitment(&root, &mut c).unwrap();
    let mut records = Vec::new();
    for point in &points {
        let (opening, value) = b.open(data.clone(), point, &mut c).unwrap();
        let challenge = c.challenge(b"dependent");
        let compact = bincode::serialize(&opening).unwrap();
        let legacy = opening.research_legacy_bytes().unwrap();
        assert_eq!(compact.len(), 4);
        assert!(legacy.len() > compact.len());
        records.push((value, challenge, compact, legacy));
    }
    drop(c);
    drop(scope);
    let (batch, _) = prover.finish_prover().unwrap();
    // Production rejects old wire; only the explicit archive reader accepts it.
    // Both accepted paths retain the existing functional checks below.
    for legacy in [false, true] {
        let v = PcsEngine::new(b"compact-request".to_vec()).unwrap();
        let scope = v.enter();
        let mut c = b.context();
        b.bind_commitment(&root, &mut c).unwrap();
        for (point, (value, challenge, compact, old)) in points.iter().zip(&records) {
            assert!(bincode::deserialize::<zkie_core::pcs::whir::deferred::Opening>(old).is_err());
            let o = if legacy {
                zkie_core::pcs::whir::deferred::with_legacy_opening_decoding(|| {
                    bincode::deserialize(old)
                })
                .unwrap()
            } else {
                bincode::deserialize(compact).unwrap()
            };
            assert!(bincode::deserialize::<zkie_core::pcs::whir::deferred::Opening>(old).is_err());
            b.verify_opening(&root, point, value, &o, &mut c).unwrap();
            assert_eq!(*challenge, c.challenge(b"dependent"));
        }
        drop(c);
        drop(scope);
        v.finish_verifier(&batch).unwrap();
    }
    // Wrong value, polynomial/root, omitted obligation, duplicate obligation,
    // and reordered points must not authenticate the original final batch.
    for mode in 0..5 {
        let v = PcsEngine::new(b"compact-request".to_vec()).unwrap();
        let scope = v.enter();
        let mut c = b.context();
        let selected = if mode == 1 { &wrong_root } else { &root };
        b.bind_commitment(selected, &mut c).unwrap();
        let order = match mode {
            2 => vec![0],
            3 => vec![0, 0, 1],
            4 => vec![1, 0],
            _ => vec![0, 1],
        };
        for i in order {
            let o = bincode::deserialize(&records[i].2).unwrap();
            let value = records[i].0
                + if mode == 0 {
                    Scalar::new(1)
                } else {
                    Scalar::new(0)
                };
            let _ = b.verify_opening(selected, &points[i], &value, &o, &mut c);
            let _ = c.challenge(b"dependent");
        }
        drop(c);
        drop(scope);
        assert!(v.finish_verifier(&batch).is_err(), "mode {mode}");
    }
}

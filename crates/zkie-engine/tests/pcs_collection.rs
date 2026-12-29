use zkie_core::{
    pcs::whir::{Backend, Parameters, Scalar},
    OpeningVerifier,
};
use zkie_engine::{
    execution::resources::ExecutionResources,
    pcs::{PcsConfig, PcsEngine},
};
#[test]
fn independently_registered_sources_share_a_root_and_close_all_points() {
    let mut base = Backend::new(Parameters {
        version: 1,
        num_variables: 7,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    base.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let other = base.with_num_variables(6).unwrap();
    let x: Vec<_> = (0..128).map(Scalar::new).collect();
    let y: Vec<_> = (0..64).map(|i| Scalar::new(i + 3)).collect();
    let cfg = PcsConfig {
        max_stacked_variables: 9,
    };
    let session = PcsEngine::with_config(b"collection-test".to_vec(), cfg).unwrap();
    session
        .register_polynomials(&base, b"operator-A/range", &[x.clone()])
        .unwrap();
    session
        .register_polynomials(&other, b"operator-B/lookup", &[y.clone()])
        .unwrap();
    assert!(session.registered_views(b"operator-A/range", 1).is_err());
    assert_eq!(session.seal_registered().unwrap(), 1);
    let (xr, xd) = session
        .registered_views(b"operator-A/range", 1)
        .unwrap()
        .pop()
        .unwrap();
    let (yr, yd) = session
        .registered_views(b"operator-B/lookup", 1)
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(
        base.physical_key(&xr).unwrap(),
        other.physical_key(&yr).unwrap()
    );
    let scope = session.enter();
    let again = base
        .commit_ready_named(b"operator-A/range", &[x.clone()])
        .unwrap();
    assert!(again[0].0 == xr);
    let xp = vec![Scalar::new(3); 7];
    let yp = vec![Scalar::new(5); 6];
    let mut c = base.context();
    base.bind_commitment(&xr, &mut c).unwrap();
    let (xo, xv) = base.open(xd, &xp, &mut c).unwrap();
    drop(c);
    let mut c = other.context();
    other.bind_commitment(&yr, &mut c).unwrap();
    let (yo, yv) = other.open(yd, &yp, &mut c).unwrap();
    drop(c);
    drop(scope);
    let manifest = session.manifest().unwrap();
    let (proof, counts) = session.finish_prover().unwrap();
    assert_eq!(counts.batches, 1);
    assert_eq!(counts.immediate, 0);
    assert_eq!(counts.claims, 2);
    let verifier = PcsEngine::with_config(b"collection-test".to_vec(), cfg).unwrap();
    verifier.install_manifest(&manifest).unwrap();
    let scope = verifier.enter();
    base.validate_ready(&[xr.clone()], &[7]).unwrap();
    other.validate_ready(&[yr.clone()], &[6]).unwrap();
    assert!(base.validate_ready(&[xr.clone()], &[6]).is_err());
    let mut c = base.context();
    base.bind_commitment(&xr, &mut c).unwrap();
    base.verify_opening(&xr, &xp, &xv, &xo, &mut c).unwrap();
    drop(c);
    let mut c = other.context();
    other.bind_commitment(&yr, &mut c).unwrap();
    other.verify_opening(&yr, &yp, &yv, &yo, &mut c).unwrap();
    drop(c);
    drop(scope);
    verifier.finish_verifier(&proof).unwrap();
    let conflict = PcsEngine::new(b"conflict".to_vec()).unwrap();
    conflict
        .register_polynomials(&base, b"same-role", &[x.clone()])
        .unwrap();
    let mut bad = x.clone();
    bad[0] = Scalar::new(99);
    assert!(conflict
        .register_polynomials(&base, b"same-role", &[bad])
        .is_err());
    // Equal data from different sources remains two logical slots.
    conflict
        .register_polynomials(&base, b"different-role", &[x])
        .unwrap();
    assert_eq!(conflict.seal_registered().unwrap(), 1);
    let a = conflict.registered_views(b"same-role", 1).unwrap();
    let b = conflict.registered_views(b"different-role", 1).unwrap();
    assert!(a[0].0 != b[0].0);
}

#[test]
fn unsealed_sources_and_cross_request_manifest_are_rejected() {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let p = PcsEngine::new(b"request-a".to_vec()).unwrap();
    p.register_polynomials(&b, b"instance/slot", &[vec![Scalar::new(7); 32]])
        .unwrap();
    assert!(p.finish_prover().is_err());
    p.seal_registered().unwrap();
    let manifest = p.manifest().unwrap();
    let v = PcsEngine::new(b"request-b".to_vec()).unwrap();
    assert!(v.install_manifest(&manifest).is_err());
    let mut duplicate = manifest.clone();
    duplicate.extend(manifest.clone());
    let v = PcsEngine::new(b"request-a".to_vec()).unwrap();
    assert!(v.install_manifest(&duplicate).is_err());
    let scope = v.enter();
    let c = b.context();
    assert!(v.install_manifest(&manifest).is_err());
    drop(c);
    drop(scope);
    v.install_manifest(&manifest).unwrap();
}

#[test]
fn concurrent_registration_is_deterministic_and_publication_reuses_views() {
    let mut base = Backend::new(Parameters {
        version: 1,
        num_variables: 6,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    base.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let cfg = PcsConfig {
        max_stacked_variables: 10,
    };
    let a = PcsEngine::with_config(b"published-model".to_vec(), cfg).unwrap();
    std::thread::scope(|scope| {
        for i in 0..8u8 {
            let a = a.clone();
            let b = base.clone();
            scope.spawn(move || {
                a.register_polynomials(&b, &[b'p', i], &[vec![Scalar::new(i as u64); 64]])
                    .unwrap();
            });
        }
    });
    a.seal_registered().unwrap();
    let b = PcsEngine::with_config(b"published-model".to_vec(), cfg).unwrap();
    for i in (0..8u8).rev() {
        b.register_polynomials(&base, &[b'p', i], &[vec![Scalar::new(i as u64); 64]])
            .unwrap();
    }
    b.seal_registered().unwrap();
    assert_eq!(
        bincode::serialize(&a.manifest().unwrap()).unwrap(),
        bincode::serialize(&b.manifest().unwrap()).unwrap()
    );
    let first = a.registered_views(&[b'p', 3], 1).unwrap().remove(0).0;
    let scope = zkie_core::pcs::whir::deferred::PublicationScope::enter(a.clone());
    let root = base
        .commit_published_named(&[b'p', 3], &[vec![Scalar::new(3); 64]])
        .unwrap()
        .remove(0)
        .0;
    assert!(root == first);
    assert!(base
        .commit_published_named(&[b'p', 3], &[vec![Scalar::new(4); 64]])
        .is_err());
    drop(scope);
}

#[test]
fn byte_identical_separate_roots_keep_distinct_logical_owners() {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let e = PcsEngine::with_config(
        b"identity-test".to_vec(),
        PcsConfig {
            max_stacked_variables: 8,
        },
    )
    .unwrap();
    let zero = vec![Scalar::new(0); 256];
    e.register_polynomials(&b, b"first-source", &[zero.clone()])
        .unwrap();
    e.register_polynomials(&b, b"second-source", &[zero])
        .unwrap();
    assert_eq!(e.seal_registered().unwrap(), 2);
    let (ar, ad) = e
        .registered_views(b"first-source", 1)
        .unwrap()
        .pop()
        .unwrap();
    let (br, bd) = e
        .registered_views(b"second-source", 1)
        .unwrap()
        .pop()
        .unwrap();
    assert!(ar == br); // equal encoded values can have identical physical roots
    assert_ne!(ad.source_identity(), bd.source_identity());
    assert!(ad.source_identity().is_some());
    assert_eq!(ad.source_identity(), ad.clone().source_identity());
}

#[test]
fn manifest_digest_cache_matches_encoding_and_invalidates_after_seal() {
    use sha2::{Digest, Sha256};
    use zkie_core::pcs::whir::deferred::Runtime;
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    let binding = b"digest-cache-test".to_vec();
    let e = PcsEngine::with_config(
        binding.clone(),
        PcsConfig {
            max_stacked_variables: 9,
        },
    )
    .unwrap();
    let zero = vec![Scalar::new(0); 256];
    e.register_polynomials(&b, b"source-a", &[zero.clone()])
        .unwrap();
    e.seal_registered().unwrap();
    let expected = |e: &PcsEngine| {
        Sha256::digest(
            bincode::serialize(&(b"pcs-global-manifest-v1", &binding, &e.manifest().unwrap()))
                .unwrap(),
        )
        .to_vec()
    };
    let first = e.global_binding().unwrap();
    assert_eq!(first, expected(&e));
    assert_eq!(first, e.global_binding().unwrap());
    e.register_polynomials(&b, b"source-b", &[zero]).unwrap();
    e.seal_registered().unwrap();
    let second = e.global_binding().unwrap();
    assert_ne!(first, second);
    assert_eq!(second, expected(&e));
    assert_eq!(second, e.global_binding().unwrap());
}

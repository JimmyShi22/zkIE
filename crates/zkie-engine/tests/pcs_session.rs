use std::sync::Arc;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_engine::{execution::resources::ExecutionResources, pcs::*};
fn id(s: &str) -> PolynomialId {
    PolynomialId {
        namespace: b"request-one".to_vec(),
        owner: s.into(),
        slot: "value".into(),
        part: 0,
    }
}
fn rep(n: usize) -> Representation {
    Representation {
        variables: n,
        frozen: format!("field/native/{n}/v1").into_bytes(),
    }
}
fn source(s: &str) -> Source {
    Source {
        relation: s.into(),
        ordinal: 0,
    }
}
fn base() -> Backend {
    let mut backend = Backend::new(Parameters {
        version: 1,
        num_variables: 7,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    backend.set_execution_pool(ExecutionResources::new(2).unwrap().pool());
    backend
}
fn eval(v: &[Scalar], p: &[Scalar]) -> Scalar {
    let mut v = v.to_vec();
    for &r in p {
        v = v
            .chunks_exact(2)
            .map(|s| s[0] + r * (s[1] - s[0]))
            .collect();
    }
    v[0]
}
fn run(reverse: bool) -> (Vec<GroupRoot>, Vec<Obligation>, Vec<GroupProof>, Metrics) {
    let session = Arc::new(PolynomialRegistry::new(b"request-binding".to_vec()).unwrap());
    let a: Arc<[Scalar]> = (0..32)
        .map(|x| Scalar::new(x * x + 1))
        .collect::<Vec<_>>()
        .into();
    let b: Arc<[Scalar]> = (0..128)
        .map(|x| Scalar::new(x * 3 + 2))
        .collect::<Vec<_>>()
        .into();
    std::thread::scope(|scope| {
        let session = &session;
        let a = &a;
        let b = &b;
        scope.spawn(move || session.register(id("a"), rep(5), a.clone()).unwrap());
        scope.spawn(move || session.register(id("b"), rep(7), b.clone()).unwrap());
    });
    session.register(id("a"), rep(5), a.clone()).unwrap();
    assert!(session.register(id("a"), rep(5), b.clone()).is_err());
    let root = session
        .ensure_committed("event-before-challenge", &[id("b"), id("a")], &base())
        .unwrap();
    assert!(session
        .ensure_committed("event-before-challenge", &[id("a")], &base())
        .is_err());
    assert!(session
        .ensure_committed("different-event", &[id("a")], &base())
        .is_err());
    let r = vec![Scalar::new(2); 5];
    let s = vec![Scalar::new(7); 5];
    let t = vec![Scalar::new(11); 7];
    let mut claims = vec![
        Obligation {
            polynomial: id("a"),
            source: source("left"),
            value: eval(&a, &r),
            point: r.clone(),
        },
        Obligation {
            polynomial: id("a"),
            source: source("right"),
            value: eval(&a, &s),
            point: s,
        },
        Obligation {
            polynomial: id("b"),
            source: source("right"),
            value: eval(&b, &t),
            point: t,
        },
        Obligation {
            polynomial: id("a"),
            source: source("left-again"),
            value: eval(&a, &r),
            point: r,
        },
    ];
    if reverse {
        claims.reverse();
    }
    for claim in &claims {
        session.register_claim(claim.clone()).unwrap();
    }
    let mut conflict = claims[0].clone();
    conflict.source = source("conflict");
    conflict.value += Scalar::new(1);
    assert!(session.register_claim(conflict).is_err());
    let proof = session.batch_open().unwrap();
    assert!(session.register_claim(claims[0].clone()).is_err());
    assert!(session.batch_open().is_err());
    let metrics = session.metrics().unwrap();
    (vec![root], claims, proof, metrics)
}
#[test]
fn session_branching_determinism_and_complete_coverage() {
    let (roots, claims, proof, metrics) = run(false);
    verify_batches(&base(), b"request-binding", &roots, &claims, &proof).unwrap();
    assert_eq!(metrics.logical_polynomials, 2);
    assert_eq!(metrics.physical_roots, 1);
    assert_eq!(metrics.opening_claims, 4);
    assert_eq!(metrics.physical_requests, 3);
    assert_eq!(metrics.batch_openings, 1);
    assert!(verify_batches(&base(), b"different-request", &roots, &claims, &proof).is_err());
    assert!(verify_batches(&base(), b"request-binding", &roots, &claims, &[]).is_err());
    let mut wrong = claims.clone();
    wrong[0].value += Scalar::new(1);
    assert!(verify_batches(&base(), b"request-binding", &roots, &wrong, &proof).is_err());
    let mut missing = claims.clone();
    missing.remove(1);
    assert!(verify_batches(&base(), b"request-binding", &roots, &missing, &proof).is_err());
    let (other_roots, other_claims, other_proof, _) = run(true);
    assert_eq!(
        bincode::serialize(&roots).unwrap(),
        bincode::serialize(&other_roots).unwrap()
    );
    assert_eq!(
        bincode::serialize(&proof).unwrap(),
        bincode::serialize(&other_proof).unwrap()
    );
    verify_batches(
        &base(),
        b"request-binding",
        &other_roots,
        &other_claims,
        &other_proof,
    )
    .unwrap();
}

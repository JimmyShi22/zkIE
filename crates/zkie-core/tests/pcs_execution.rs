use std::sync::Arc;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
fn execution_pool(n: usize) -> Arc<rayon::ThreadPool> {
    Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap(),
    )
}
use zkie_core::OpeningVerifier;

#[test]
fn pcs_pool_configuration_preserves_commitment_and_opening() {
    let p = Parameters {
        version: 1,
        num_variables: 12,
        security_bits: 32,
        pow_bits: 10,
    };
    let mut unconfigured = Backend::new(p).unwrap();
    assert_eq!(unconfigured.execution_threads(), 0);
    let mut retry_context = unconfigured.context();
    let input = vec![Scalar::new(0); 1 << 12];
    assert!(matches!(
        unconfigured.commit(&input, &mut retry_context),
        Err(zkie_core::pcs::whir::Error::MissingExecutionResources)
    ));
    unconfigured.set_execution_pool(execution_pool(1));
    let (retry, _) = unconfigured.commit(&input, &mut retry_context).unwrap();
    let (fresh, _) = unconfigured
        .commit(&input, &mut unconfigured.context())
        .unwrap();
    assert!(retry == fresh);
    let mut one = Backend::new(p).unwrap();
    let mut many = Backend::new(p).unwrap();
    one.set_execution_pool(execution_pool(1));
    many.set_execution_pool(execution_pool(16));
    assert_eq!(one.execution_threads(), 1);
    assert_eq!(many.with_num_variables(10).unwrap().execution_threads(), 16);
    let table: Vec<_> = (0..1u64 << 12).map(|x| Scalar::new(x * x + 7)).collect();
    let point: Vec<_> = (0..12).map(|i| Scalar::new(i + 3)).collect();
    let mut oc = one.context();
    let (oroot, od) = one.commit(&table, &mut oc).unwrap();
    let mut mc = many.context();
    let (mroot, md) = many.commit(&table, &mut mc).unwrap();
    assert!(oroot == mroot);
    let (op, ov) = one.open(od, &point, &mut oc).unwrap();
    let (mp, mv) = many.open(md, &point, &mut mc).unwrap();
    assert_eq!(ov, mv);
    // Native parallel grinding may select a different valid witness. Roots and
    // evaluations stay identical; both proofs must verify under either pool.
    for verifier in [&one, &many] {
        for proof in [&op, &mp] {
            let mut check = verifier.context();
            verifier.bind_commitment(&oroot, &mut check).unwrap();
            verifier
                .verify_opening(&oroot, &point, &ov, proof, &mut check)
                .unwrap();
        }
    }
    let mut bad = many.context();
    many.bind_commitment(&oroot, &mut bad).unwrap();
    assert!(many
        .verify_opening(&oroot, &point, &(ov + Scalar::new(1)), &op, &mut bad)
        .is_err());
}

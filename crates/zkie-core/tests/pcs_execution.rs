use zkie_core::pcs::whir::{execution_pool, Backend, Parameters, Scalar};
use zkie_core::OpeningVerifier;

#[test]
fn pcs_pool_configuration_preserves_commitment_and_opening() {
    let p = Parameters {
        version: 1,
        num_variables: 12,
        security_bits: 32,
        pow_bits: 10,
    };
    let mut one = Backend::new(p).unwrap();
    let mut many = Backend::new(p).unwrap();
    one.set_execution_pool(execution_pool(1).unwrap());
    many.set_execution_pool(execution_pool(16).unwrap());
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
    assert_eq!(
        bincode::serialize(&op).unwrap(),
        bincode::serialize(&mp).unwrap()
    );
    let mut check = many.context();
    many.bind_commitment(&oroot, &mut check).unwrap();
    many.verify_opening(&oroot, &point, &ov, &op, &mut check)
        .unwrap();
    let mut bad = many.context();
    many.bind_commitment(&oroot, &mut bad).unwrap();
    assert!(many
        .verify_opening(&oroot, &point, &(ov + Scalar::new(1)), &op, &mut bad)
        .is_err());
}

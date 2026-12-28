use zkie_core::pcs::whir::{Backend, Parameters};
#[test]
fn allocation_free_capacity_matches_constructed_backend_and_rejects_invalid_domains() {
    for variables in [5, 10, 15] {
        let p = Parameters {
            version: 1,
            num_variables: variables,
            security_bits: 90,
            pow_bits: 17,
        };
        let c = Backend::parameter_capacity(p).unwrap();
        let b = Backend::new(p).unwrap();
        assert_eq!(c.variables, b.num_variables());
        assert_eq!(c.fft_variables, variables - 4);
        assert_eq!(c.raw_field_bytes, (1usize << variables) * 8);
        assert!(c.required_pow_bits <= 17);
    }
    for variables in [0, 1, usize::MAX] {
        assert!(Backend::parameter_capacity(Parameters {
            version: 1,
            num_variables: variables,
            security_bits: 90,
            pow_bits: 17
        })
        .is_err());
    }
    assert!(Backend::parameter_capacity(Parameters {
        version: 2,
        num_variables: 10,
        security_bits: 90,
        pow_bits: 17
    })
    .is_err());
}

#[test]
fn physical_key_matches_existing_backend_encoding() {
    use std::sync::Arc;
    use zkie_core::pcs::whir::{
        batch::{BatchBackend, Shape},
        Scalar,
    };
    let p = Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 90,
        pow_bits: 17,
    };
    let binding = b"capacity-key-equivalence".to_vec();
    let mut b = Backend::new_bound(p, binding.clone()).unwrap();
    b.set_execution_pool(Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap(),
    ));
    let batch = BatchBackend::new(
        &b,
        vec![
            Shape {
                variables: 5,
                columns: 1
            };
            2
        ],
    )
    .unwrap();
    let mut ctx = batch.context(b"commit").unwrap();
    let (root, data) = batch
        .commit(
            vec![vec![Scalar::new(1); 32], vec![Scalar::new(2); 32]],
            &mut ctx,
        )
        .unwrap();
    let (view, _) = data.view(0).unwrap();
    let (old_backend, old_root) = BatchBackend::existing(&b, &view).unwrap();
    let mut physical = p;
    physical.num_variables = old_backend.num_variables();
    let expected = bincode::serialize(&(physical, &binding, &old_root)).unwrap();
    assert!(old_root == root);
    assert_eq!(b.physical_key(&view).unwrap(), expected);
    assert_eq!(b.physical_key(&view).unwrap(), expected);
}

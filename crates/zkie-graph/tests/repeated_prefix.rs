//! Graph adapter exercises compact-to-repeated-and-padded static bindings.
use std::sync::Arc;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::data_node::repeated as repeated_prefix;
fn backend(n: usize, pool: Arc<rayon::ThreadPool>) -> Backend {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(pool);
    b
}
#[test]
fn repeated_static_with_zero_padding_and_tamper() {
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap(),
    );
    let source = backend(8, pool.clone());
    let wide = backend(11, pool);
    let vals: Vec<_> = (0..256).map(|i| Scalar::new((i * 7 + 1) as u64)).collect();
    let (sr, sd) = source.commit(&vals, &mut source.context()).unwrap();
    for repeats in [0, 1, 2, 3] {
        let mut expanded = vec![Scalar::new(0); 2048];
        for i in 0..(1 << repeats) {
            expanded[i * 256..(i + 1) * 256].copy_from_slice(&vals);
        }
        let (tr, td) = wide.commit(&expanded, &mut wide.context()).unwrap();
        let proof =
            repeated_prefix::prove(&source, &wide, &sr, &tr, &sd, &td, repeats, b"repeat-test")
                .unwrap();
        repeated_prefix::verify(&source, &wide, &sr, &tr, repeats, b"repeat-test", &proof).unwrap();
        assert!(
            repeated_prefix::verify(&source, &wide, &sr, &tr, repeats, b"other", &proof).is_err()
        );
        expanded[0] += Scalar::new(1);
        let (bad, bd) = wide.commit(&expanded, &mut wide.context()).unwrap();
        assert!(repeated_prefix::prove(
            &source,
            &wide,
            &sr,
            &bad,
            &sd,
            &bd,
            repeats,
            b"repeat-test"
        )
        .is_err());
    }
}

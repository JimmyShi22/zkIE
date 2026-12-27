use super::*;
fn component() -> Component {
    let resources = zkie_engine::execution::resources::ExecutionResources::new(1).unwrap();
    let mut backend = Backend::new(zkie_core::pcs::whir::Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    backend.set_execution_pool(resources.pool());
    Component::new(
        16,
        crate::config::ln2_q12_config(),
        crate::config::precision::mlp_projection_q24(),
        vec![2; 768 * 3],
        vec![1, -1, 2],
        &vec![1; 768],
        &backend,
    )
    .unwrap()
}
#[test]
fn natural_bias_alignment_and_padding() {
    let m = component();
    let input = vec![vec![1; 768]; 16];
    let y = m.compute(&input, 1).unwrap();
    assert_eq!(&y[..3], &[768 * 2 + 4096, 768 * 2 - 4096, 768 * 2 + 8192]);
    assert!(y[3..].iter().all(|&v| v == 0));
    let raw = m.internal_output(&y, 1).unwrap();
    assert_eq!(&raw[3..6], &y[..3]);
    let mut bad = y;
    bad[3] = 1;
    assert!(m.internal_output(&bad, 1).is_err());
    assert!(m.compute(&input, 0).is_err());
    let mut outside = input.clone();
    outside[0][0] = m.op.config().input.max + 1;
    assert!(m.compute(&outside, 1).is_err());
    let mut wrong = crate::config::precision::mlp_projection_q24();
    wrong.input_fraction_bits = 11;
    assert!(Component::new(
        16,
        crate::config::ln2_q12_config(),
        wrong,
        vec![2; 768 * 3],
        vec![1, -1, 2],
        &vec![1; 768],
        &m.backend
    )
    .is_err());
    let mut wrong = crate::config::precision::mlp_projection_q24();
    wrong.bias_fraction_bits = 25;
    assert!(Component::new(
        16,
        crate::config::ln2_q12_config(),
        wrong,
        vec![2; 768 * 3],
        vec![1, -1, 2],
        &vec![1; 768],
        &m.backend
    )
    .is_err());
}

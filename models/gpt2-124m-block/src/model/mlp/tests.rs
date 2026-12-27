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

#[test]
fn second_projection_uses_same_linear_and_explicit_input_contract() {
    let first = component();
    let m = Component::from_contract(
        16,
        crate::config::precision::mlp_output_q26(),
        vec![2; 3072 * 3],
        vec![1, -1, 2],
        &vec![3; 3072],
        100,
        10,
        "mlp-output-projection",
        &first.backend,
    )
    .unwrap();
    let y = m.compute(&vec![vec![3; 3072]; 16], 1).unwrap();
    assert_eq!(
        &y[..3],
        &[3072 * 6 + 16384, 3072 * 6 - 16384, 3072 * 6 + 32768]
    );
    assert!(y[3..].iter().all(|&v| v == 0));
    assert_eq!(&m.internal_output(&y, 1).unwrap()[3..6], &y[..3]);
    assert_eq!(m.op.bounds().right_shift, 0);
    assert!(Component::from_contract(
        16,
        crate::config::precision::mlp_output_q26(),
        vec![2; 3072 * 3],
        vec![1, -1, 2],
        &vec![3; 3072],
        i64::MAX,
        10,
        "mlp-output-projection",
        &first.backend
    )
    .is_err());
}
#[test]
fn normalization_bound_follows_sqrt_and_floor_relations() {
    let c = crate::config::ln2_q12_config();
    assert_eq!(crate::config::output_limit(c), 1881728);
    // Deterministic edge vectors, including asymmetric signed-floor means.
    for input in [
        vec![-262144; 768],
        vec![262143; 768],
        (0..768)
            .map(|i| if i == 0 { -262144 } else { 262143 })
            .collect(),
        (0..768)
            .map(|i| if i % 2 == 0 { -262144 } else { 262143 })
            .collect(),
    ] {
        let a = input
            .iter()
            .map(|&x| x as i128)
            .sum::<i128>()
            .div_euclid(768);
        let q = input
            .iter()
            .map(|&x| (x as i128 - a).pow(2) as u128)
            .sum::<u128>()
            + c.epsilon;
        let (mut lo, mut hi) = (0u128, 1u128 << 32);
        while lo + 1 < hi {
            let m = (lo + hi) / 2;
            if m * m <= q {
                lo = m
            } else {
                hi = m
            }
        }
        let r = lo;
        let b = c.target / (r + 1).max(c.l_min);
        for x in input {
            let prod = (x as i128 - a) * b as i128;
            assert!(prod.abs() < c.target as i128);
            let z = prod.div_euclid(1i128 << c.k);
            assert!(z.abs() <= 113512);
            for gamma in [-65536i128, 65536] {
                let y = (z * gamma).div_euclid(4096) + 65536;
                assert!(y.abs() <= crate::config::output_limit(c) as i128);
            }
        }
    }
}

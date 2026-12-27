use super::*;
use crate::config::ln2_q12_config;
fn read(path: &std::path::Path) -> Vec<i64> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
#[test]
#[ignore = "requires GPT-2 fixtures"]
fn real_residual_to_ln2_component_matches_integer_reference() {
    let dir = std::path::PathBuf::from(std::env::var("ZKIE_LN2_NUMERIC").unwrap());
    let residual = read(std::path::Path::new(
        &std::env::var("ZKIE_REFERENCE60").unwrap(),
    ));
    let resources = crate::config::execution::ExecutionConfig { pcs_threads: 16 }
        .resources()
        .unwrap();
    let m = Component::new(
        read(&dir.join("gamma-q12.i64le")),
        read(&dir.join("beta-q12.i64le")),
        64,
        51,
        ln2_q12_config(),
        zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        32,
        10,
        &resources,
    )
    .unwrap();
    assert_eq!(m.rescale.shift, 39);
    assert_eq!(m.precision().input_bits, 19);
    let c = m.commit().unwrap();
    let (out, w) = m.compute(&residual, 60, &c).unwrap();
    assert_eq!(out, read(&dir.join("output-q12.i64le")));
    assert_eq!(w.input.0.len(), 64);
    assert_eq!(w.output.0.len(), 64);
    assert_eq!(
        w.conversions
            .iter()
            .map(|c| c.remainder().len())
            .sum::<usize>(),
        64 * 768
    );
    assert!(w
        .conversions
        .iter()
        .flat_map(|c| c.remainder().iter())
        .all(|r| *r >= 0 && *r < (1i64 << 39)));
    let mut bad = residual.clone();
    bad[0] = 1i64 << 57;
    assert!(m.compute(&bad, 60, &c).is_err());
    bad = residual;
    bad[60 * 768] = 1;
    assert!(m.compute(&bad, 60, &c).is_err());
}
#[test]
#[ignore = "requires GPT-2 fixtures; component proof only"]
fn real_ln2_component_proof_matches_integer_reference() {
    use zkie_core::pcs::whir::{Parameters, Scalar};
    use zkie_core::protocols::tensor::public::evaluate;
    let dir = std::path::PathBuf::from(std::env::var("ZKIE_LN2_NUMERIC").unwrap());
    let residual = read(std::path::Path::new(
        &std::env::var("ZKIE_REFERENCE60").unwrap(),
    ));
    let gamma = read(&dir.join("gamma-q12.i64le"));
    let beta = read(&dir.join("beta-q12.i64le"));
    let resources = crate::config::execution::ExecutionConfig { pcs_threads: 16 }
        .resources()
        .unwrap();
    let m = Component::new(
        gamma.clone(),
        beta.clone(),
        64,
        51,
        ln2_q12_config(),
        zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        32,
        10,
        &resources,
    )
    .unwrap();
    let c = m.commit().unwrap();
    let (out, w) = m.compute(&residual, 60, &c).unwrap();
    assert_eq!(out, read(&dir.join("output-q12.i64le")));
    let claims: Vec<Vec<zkie_graph::Claim<Vec<Scalar>, Scalar>>> = (0..3)
        .map(|chunk| {
            let table: Vec<_> = w
                .output
                .0
                .iter()
                .flat_map(|row| row[chunk * 256..(chunk + 1) * 256].iter().copied())
                .map(zkie_core::protocols::range::signed)
                .collect();
            let point: Vec<_> = (0..14)
                .map(|i| Scalar::new((i + 2 + chunk) as u64))
                .collect();
            let value = evaluate(&point, |i| table[i]).unwrap();
            vec![zkie_graph::Claim { point, value }]
        })
        .collect();
    let proof = m
        .inner
        .prove_output_witness(&w.input, &c, &w.inner, &claims)
        .unwrap();
    let params = Parameters {
        version: 1,
        num_variables: 14,
        security_bits: 32,
        pow_bits: 10,
    };
    let mut verifier = layer_norm::LayerNormComponent::verifier(
        gamma,
        beta,
        params,
        ln2_q12_config(),
        64,
        c.dag_id(),
    )
    .unwrap();
    verifier.set_execution_resources(&resources);
    verifier.enable_virtual_inputs().unwrap();
    verifier
        .verify_output_claims(&w.input, &c.public(), &proof, &claims)
        .unwrap();
    let mut wrong = claims;
    wrong[0][0].value += Scalar::new(1);
    assert!(verifier
        .verify_output_claims(&w.input, &c.public(), &proof, &wrong)
        .is_err());
}
#[test]
#[ignore = "requires GPT-2 fixtures; intermediate linked component proof only"]
fn ln2_floor_linked_component_produces_residual_claim() {
    use zkie_core::pcs::whir::{Parameters, Scalar};
    let dir = std::path::PathBuf::from(std::env::var("ZKIE_LN2_NUMERIC").unwrap());
    let residual = read(std::path::Path::new(
        &std::env::var("ZKIE_REFERENCE60").unwrap(),
    ));
    let gamma = read(&dir.join("gamma-q12.i64le"));
    let beta = read(&dir.join("beta-q12.i64le"));
    let resources = crate::config::execution::ExecutionConfig { pcs_threads: 16 }
        .resources()
        .unwrap();
    let m = Component::new(
        gamma.clone(),
        beta.clone(),
        64,
        51,
        ln2_q12_config(),
        zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        32,
        10,
        &resources,
    )
    .unwrap();
    let c = m.commit().unwrap();
    let (out, w) = m.compute(&residual, 60, &c).unwrap();
    let (mut proof, claim) = m
        .prove_linked(
            &c,
            &residual,
            &out,
            60,
            &w,
            b"step428-test-request",
            zkie_graph::NodeId(0),
        )
        .unwrap();
    let params = Parameters {
        version: 1,
        num_variables: 14,
        security_bits: 32,
        pow_bits: 10,
    };
    let mut verifier = Component::new(
        gamma.clone(),
        beta.clone(),
        64,
        51,
        ln2_q12_config(),
        zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        32,
        10,
        &resources,
    )
    .unwrap();
    verifier.inner = layer_norm::LayerNormComponent::verifier(
        gamma,
        beta,
        params,
        ln2_q12_config(),
        64,
        c.dag_id(),
    )
    .unwrap();
    verifier.inner.set_execution_resources(&resources);
    verifier.inner.enable_virtual_inputs().unwrap();
    let checked = verifier
        .verify_linked(
            &c.public(),
            &out,
            60,
            &proof,
            b"step428-test-request",
            zkie_graph::NodeId(0),
        )
        .unwrap();
    assert_eq!(checked.point, claim.point);
    assert_eq!(checked.value, claim.value);
    let actual = zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| {
        let row = i / 1024;
        let col = i % 1024;
        if col < 768 {
            zkie_core::protocols::range::signed(residual[row * 768 + col])
        } else {
            Scalar::new(0)
        }
    })
    .unwrap();
    assert_eq!(actual, claim.value);
    assert!(verifier
        .verify_linked(
            &c.public(),
            &out,
            60,
            &proof,
            b"other-request",
            zkie_graph::NodeId(0)
        )
        .is_err());
    let mut bad = out.clone();
    bad[0] += 1;
    assert!(verifier
        .verify_linked(
            &c.public(),
            &bad,
            60,
            &proof,
            b"step428-test-request",
            zkie_graph::NodeId(0)
        )
        .is_err());
    proof.conversions.pop();
    assert!(verifier
        .verify_linked(
            &c.public(),
            &out,
            60,
            &proof,
            b"step428-test-request",
            zkie_graph::NodeId(0)
        )
        .is_err());
}
#[test]
fn ln2_extreme_range_component_proof_and_rejection() {
    let resources = crate::config::execution::ExecutionConfig { pcs_threads: 1 }
        .resources()
        .unwrap();
    let gamma = vec![4096; 768];
    let beta = vec![0; 768];
    let m = Component::new(
        gamma.clone(),
        beta.clone(),
        16,
        51,
        ln2_q12_config(),
        zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        32,
        10,
        &resources,
    )
    .unwrap();
    let c = m.commit().unwrap();
    let scale = 1i64 << m.rescale.shift;
    let half = scale / 2;
    let qmin = m.rescale.quotient_min;
    let qmax = qmin + (1i64 << m.rescale.quotient_bits) - 1;
    // The even negative endpoint admits a half tie; the odd positive endpoint
    // must stay one integer below its half tie to avoid rounding out of range.
    let residual: Vec<i64> = (0..16 * 768)
        .map(|i| {
            if i % 2 == 0 {
                qmin * scale - half
            } else {
                qmax * scale + half - 1
            }
        })
        .collect();
    let (out, w) = m.compute(&residual, 16, &c).unwrap();
    let (proof, source) = m
        .prove_linked(
            &c,
            &residual,
            &out,
            16,
            &w,
            b"ln2-extreme",
            zkie_graph::NodeId(0),
        )
        .unwrap();
    let mut v = Component::new(
        gamma.clone(),
        beta.clone(),
        16,
        51,
        ln2_q12_config(),
        zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        32,
        10,
        &resources,
    )
    .unwrap();
    v.approve(gamma, beta, 32, 10, &resources, c.dag_id())
        .unwrap();
    let checked = v
        .verify_linked(
            &c.public(),
            &out,
            16,
            &proof,
            b"ln2-extreme",
            zkie_graph::NodeId(0),
        )
        .unwrap();
    assert_eq!(source.point, checked.point);
    assert_eq!(source.value, checked.value);
    let mut bad = residual;
    bad[0] = qmax * scale + half;
    assert!(m.compute(&bad, 16, &c).is_err());
    bad[0] = qmin * scale - half - 1;
    assert!(m.compute(&bad, 16, &c).is_err());
    // Historical floor-positive endpoint is now correctly rejected by RNE.
    bad[0] = (qmax + 1) * scale - 1;
    assert!(m.compute(&bad, 16, &c).is_err());
}

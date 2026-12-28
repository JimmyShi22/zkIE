use super::*;
use zkie_core::protocols::tensor::public::evaluate;

#[test]
fn virtual_public_input_model_path_binds_request_and_closes_claims() {
    let params = Parameters {
        version: 1,
        num_variables: 9,
        security_bits: 32,
        pow_bits: 10,
    };
    let mut model = LayerNormComponent::new(
        vec![4096; 768],
        vec![0; 768],
        params,
        crate::config::q12_config(),
        2,
    )
    .unwrap();
    model.enable_virtual_inputs().unwrap();
    let c = model.commit_static().unwrap();
    let input = Input(vec![
        vec![0; 768],
        (0..768).map(|i| (i % 17) as i64 - 8).collect(),
    ]);
    let (out, witness) = model.compute_component(&input, &c).unwrap();
    let point = vec![Scalar::new(3); model.backend.num_variables()];
    let claims: OutputClaims = (0..model.layout.chunks)
        .map(|chunk| {
            let table: Vec<_> = (0..model.layout.lanes)
                .map(|i| scalar(out.0[i / 256][chunk * 256 + i % 256]))
                .collect();
            vec![zkie_graph::Claim {
                point: point.clone(),
                value: evaluate(&point, |i| table[i]).unwrap(),
            }]
        })
        .collect();
    let proof = model
        .prove_output_witness(&input, &c, &witness, &claims)
        .unwrap();
    let mut verifier = LayerNormComponent::verifier(
        vec![4096; 768],
        vec![0; 768],
        params,
        crate::config::q12_config(),
        2,
        c.dag,
    )
    .unwrap();
    verifier.enable_virtual_inputs().unwrap();
    verifier
        .verify_output_claims(&input, &c.public(), &proof, &claims)
        .unwrap();
    let mut changed = input.clone();
    changed.0[0][0] += 1;
    assert!(verifier
        .verify_output_claims(&changed, &c.public(), &proof, &claims)
        .is_err());
    let mut wrong = claims.clone();
    wrong[0][0].value += Scalar::new(1);
    assert!(verifier
        .verify_output_claims(&input, &c.public(), &proof, &wrong)
        .is_err());
}

#[test]
fn deferred_layer_norm_claims_close_against_public_input() {
    let params = Parameters {
        version: 1,
        num_variables: 9,
        security_bits: 32,
        pow_bits: 10,
    };
    let mut model = LayerNormComponent::new(
        vec![4096; 768],
        vec![0; 768],
        params,
        crate::config::q12_config(),
        2,
    )
    .unwrap();
    model.virtual_inputs = true;
    let commitments = model.commit_static().unwrap();
    let input = Input(vec![
        vec![0; 768],
        (0..768).map(|i| (i % 17) as i64 - 8).collect(),
    ]);
    let (output, witness) = model.compute_component(&input, &commitments).unwrap();
    let mut dynamic_roots = BTreeMap::new();
    let mut dynamic_data = BTreeMap::new();
    let dynamic = model.dynamic_values(&input, &witness);
    for name in ["a", "b"] {
        let backend = model.terminal_backend(name).unwrap();
        let values = model.padded_terminal(name, &dynamic[name]).unwrap();
        let (root, data) = backend
            .commit(&vals(&values), &mut backend.context())
            .unwrap();
        dynamic_roots.insert(name.to_string(), root);
        dynamic_data.insert(name.to_string(), data);
    }
    let point = vec![Scalar::new(3); model.backend.num_variables()];
    let mut claims = Vec::new();
    for chunk in 0..model.layout.chunks {
        let table: Vec<_> = (0..model.layout.lanes)
            .map(|i| scalar(output.0[i / 256][chunk * 256 + i % 256]))
            .collect();
        let value = evaluate(&point, |i| table[i]).unwrap();
        claims.push(vec![zkie_graph::Claim {
            point: point.clone(),
            value,
        }]);
    }
    let op = graph::op_with_input_mode(model.layout, model.config, true).unwrap();
    let (proof, pending, _) = op
        .prove_virtual_inputs(
            &model.backend,
            &commitments.specs,
            &dynamic_roots,
            &commitments.roots,
            &dynamic_data,
            commitments.data.as_ref().unwrap(),
            &witness.tables,
            &claims,
            b"public-input-test",
            |kind, p, s, phase| model.drive(kind, p, s, phase),
        )
        .unwrap();
    let (checked, _) = op
        .verify_virtual_inputs(
            &model.backend,
            &commitments.specs,
            &dynamic_roots,
            &commitments.roots,
            &claims,
            b"public-input-test",
            &proof,
            |kind, p, s, phase| model.drive(kind, p, s, phase),
        )
        .unwrap();
    assert_eq!(pending.len(), 3);
    for (chunk, group) in checked.iter().enumerate() {
        assert_eq!(group.len(), pending[chunk].len());
        let x = &dynamic[&format!("x{chunk}")];
        for claim in group {
            assert_eq!(
                claim.value,
                evaluate(&claim.point, |i| scalar(x[i])).unwrap()
            );
        }
    }
    assert!(op
        .verify_virtual_inputs(
            &model.backend,
            &commitments.specs,
            &dynamic_roots,
            &commitments.roots,
            &claims,
            b"wrong-request",
            &proof,
            |kind, p, s, phase| model.drive(kind, p, s, phase),
        )
        .is_err());
}

#[test]
fn native_row_public_input_closes_all_relations() {
    for tokens in [64usize, 512] {
        let params = Parameters {
            version: 1,
            num_variables: (tokens * 256).trailing_zeros() as usize,
            security_bits: 32,
            pow_bits: 10,
        };
        let mut model = LayerNormComponent::new(
            vec![4096; 768],
            vec![0; 768],
            params,
            crate::config::q12_config(),
            tokens,
        )
        .unwrap();
        model.enable_virtual_inputs().unwrap();
        let c = model.commit_static().unwrap();
        let input = Input(
            (0..tokens)
                .map(|t| (0..768).map(|i| ((i + t) % 17) as i64 - 8).collect())
                .collect(),
        );
        let (out, witness) = model.compute_component(&input, &c).unwrap();
        let point = vec![Scalar::new(3); model.backend.num_variables()];
        let claims: OutputClaims = (0..model.layout.chunks)
            .map(|chunk| {
                let table: Vec<_> = (0..model.layout.lanes)
                    .map(|i| scalar(out.0[i / 256][chunk * 256 + i % 256]))
                    .collect();
                vec![zkie_graph::Claim {
                    point: point.clone(),
                    value: evaluate(&point, |i| table[i]).unwrap(),
                }]
            })
            .collect();
        let proof = model
            .prove_output_witness(&input, &c, &witness, &claims)
            .unwrap();
        let mut verifier = LayerNormComponent::verifier(
            vec![4096; 768],
            vec![0; 768],
            params,
            crate::config::q12_config(),
            tokens,
            c.dag,
        )
        .unwrap();
        verifier.enable_virtual_inputs().unwrap();
        verifier
            .verify_output_claims(&input, &c.public(), &proof, &claims)
            .unwrap();
        let mut changed = input.clone();
        changed.0[0][0] += 1;
        assert!(verifier
            .verify_output_claims(&changed, &c.public(), &proof, &claims)
            .is_err());
        let mut wrong = claims.clone();
        wrong[0][0].value += Scalar::new(1);
        assert!(verifier
            .verify_output_claims(&input, &c.public(), &proof, &wrong)
            .is_err());
    }
}

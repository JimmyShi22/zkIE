use super::*;

#[cfg(feature = "research-test-hooks")]
fn check_pcs_parameters(p: &zkie_gpt2_124m_block::config::parameters::ModelParameters) {
    let audit = zkie_core::pcs::whir::research_parameter_audit();
    assert!(!audit.is_empty());
    assert!(audit
        .iter()
        .all(|a| a.version == 1 && a.security_bits == p.security && a.pow_bits == p.pow));
    eprintln!("pcs_parameter_audit={audit:?}");
}

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn real_independent_bucket_model() {
    let memory = |label: &str| {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            let lines: Vec<_> = status
                .lines()
                .filter(|l| l.starts_with("VmRSS:") || l.starts_with("VmHWM:"))
                .collect();
            eprintln!("memory_stage={label} {lines:?}");
        }
    };
    use std::time::Instant;
    use zkie_gpt2_124m_block::model::block::{Gpt2Block, Statement};
    let (p, input) = published_fixture();
    eprintln!(
        "pcs_instance_parameters security={} pow={} threads={}",
        p.security,
        p.pow,
        p.resources.threads()
    );
    let length = input.0.len();
    let bucket = [16usize, 64, 512]
        .into_iter()
        .find(|&t| t >= length)
        .unwrap();
    let init = Instant::now();
    let m = Gpt2Block::new(&p, input.0.len()).unwrap();
    eprintln!("selected_model_init={:?}", init.elapsed());
    assert_eq!(m.bucket(), bucket);
    assert_eq!(m.initialized_buckets(), [bucket]);
    #[cfg(feature = "research-test-hooks")]
    eprintln!("mlp_output_contract={:?}", m.research_mlp_output_contract());
    #[cfg(feature = "research-test-hooks")]
    eprintln!("residual_contract_t64={:?}", m.research_residual_contract());
    assert_eq!(
        m.actual_domains(),
        (
            16 * bucket * bucket,
            p.table.len().next_power_of_two(),
            p.table.len().next_power_of_two()
        )
    );
    eprintln!(
        "initialized_buckets={:?} query_table_multiplicity={:?}",
        m.initialized_buckets(),
        m.actual_domains()
    );
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let t = Instant::now();
    let c = m.commit().unwrap();
    eprintln!(
        "independent_bucket_commit={:?} bucket={} metrics={:?}",
        t.elapsed(),
        c.bucket(),
        zkie_core::metrics::snapshot()
    );
    eprintln!("commit_domains={:?}", zkie_core::metrics::domain_snapshot());
    eprintln!("commit_scopes={:?}", zkie_core::metrics::scoped_snapshot());
    memory("after_commit");
    std::fs::write(
        std::env::var("ZKIE_PUBLISHED_COMMITMENT").unwrap(),
        c.to_public_bytes().unwrap(),
    )
    .unwrap();
    std::fs::write(std::env::var("ZKIE_PUBLISHED_ID").unwrap(), c.identity().0).unwrap();
    zkie_core::metrics::reset();
    let t = Instant::now();
    let ctx = m.inference(&input, &c).unwrap();
    eprintln!("independent_bucket_inference={:?}", t.elapsed());
    #[cfg(feature = "research-test-hooks")]
    {
        let (_, w) = ctx
            .for_request(&m.request_key(&input, &c).unwrap())
            .unwrap();
        assert_eq!(
            w.research_gelu_output(input.0.len()),
            read(Path::new(&std::env::var("ZKIE_GELU_REFERENCE").unwrap()))
        );
        eprintln!("gelu_independent_reference_equal={}", bucket * 3072);
        if let Ok(dir) = std::env::var("ZKIE_STAGE_REFERENCE") {
            for (name, values) in w.research_stages(input.0.len()) {
                let mut reference = read(&Path::new(&dir).join(format!("{name}.i64le")));
                if name == "score" {
                    // Raw scores against padding keys are not consumed. The
                    // archived T64 oracle contains captured rows 60..64 there,
                    // while the request pads its input with zero. Compare all
                    // active L*L scores; canonicalize only declared padding.
                    for h in 0..12 {
                        for row in 0..bucket {
                            if row >= length {
                                reference
                                    [(h * bucket + row) * bucket..(h * bucket + row + 1) * bucket]
                                    .fill(0);
                            } else {
                                reference[(h * bucket + row) * bucket + length
                                    ..(h * bucket + row + 1) * bucket]
                                    .fill(0);
                            }
                        }
                    }
                }
                assert_eq!(values.len(), reference.len(), "stage {name} shape");
                if let Some(index) = values.iter().zip(&reference).position(|(a, b)| a != b) {
                    panic!(
                        "stage {name} first mismatch at {index}: actual={} expected={}",
                        values[index], reference[index]
                    );
                }
                eprintln!("stage_reference_equal={name} elements={}", values.len());
            }
        }
    }

    eprintln!("inference_metrics={:?}", zkie_core::metrics::snapshot());
    eprintln!(
        "inference_scopes={:?}",
        zkie_core::metrics::scoped_snapshot()
    );
    let mut other = input.clone();
    other.0.truncate(16);
    assert!(m.request_key(&other, &c).is_err());
    let mut shorter = input.clone();
    shorter.0.truncate(length - 1);
    assert!(m.prove(&shorter, &c, Some(&ctx)).is_err());
    zkie_core::metrics::reset();
    let t = Instant::now();
    zkie_engine::execution::claims::diagnostics::start();
    #[cfg(feature = "research-test-hooks")]
    if let Ok(cap) = std::env::var("ZKIE_GLOBAL_STACKING_ONLY") {
        let (output, witness) = ctx
            .for_request(&m.request_key(&input, &c).unwrap())
            .unwrap();
        m.research_global_stacking(&input, output, witness, &c, cap.parse().unwrap())
            .unwrap();
        return;
    }
    let (out, proof) = m.prove(&input, &c, Some(&ctx)).unwrap();
    eprintln!(
        "engine_claims_prove={:?}",
        zkie_engine::execution::claims::diagnostics::finish()
    );
    eprintln!(
        "independent_bucket_prove={:?} metrics={:?}",
        t.elapsed(),
        zkie_core::metrics::snapshot()
    );
    eprintln!("prove_domains={:?}", zkie_core::metrics::domain_snapshot());
    eprintln!("prove_scopes={:?}", zkie_core::metrics::scoped_snapshot());
    memory("after_prove");
    assert_eq!(
        out.0,
        read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()))
    );
    let bytes = proof.to_bytes().unwrap();
    #[cfg(feature = "research-test-hooks")]
    {
        let sizes = proof.research_serialization_sizes(false).unwrap();
        assert_eq!(sizes.total(), bytes.len() as u64);
        eprintln!("serialization_categories={sizes:?}");
    }
    std::fs::write(std::env::var("ZKIE_PUBLISHED_PROOF").unwrap(), &bytes).unwrap();
    let registry = zkie_engine::execution::publication::ApprovedBuckets::new(
        zkie_gpt2_124m_block::config::buckets::bucket_set().unwrap(),
        &[(bucket, c.identity())],
    )
    .unwrap();
    let t = Instant::now();
    zkie_core::metrics::reset();
    let v = Gpt2Block::verifier_for_request(&p, &c.public(), &registry, length).unwrap();
    eprintln!(
        "verifier_init={:?} metrics={:?}",
        t.elapsed(),
        zkie_core::metrics::snapshot()
    );
    assert!(Gpt2Block::verifier_for_request(&p, &c.public(), &registry, 16).is_err());
    let statement = Statement {
        input: input.clone(),
        output: out.clone(),
    };
    let t = Instant::now();
    zkie_core::metrics::reset();
    v.verify(&statement, &c.public(), &proof).unwrap();
    eprintln!(
        "independent_bucket_verify={:?} proof_bytes={} metrics={:?}",
        t.elapsed(),
        bytes.len(),
        zkie_core::metrics::snapshot()
    );
    eprintln!("verify_domains={:?}", zkie_core::metrics::domain_snapshot());
    eprintln!("verify_scopes={:?}", zkie_core::metrics::scoped_snapshot());
    eprintln!("node_timings={:?} dag={:?}", m.timings(), c.dag_id());
    eprintln!("verifier_node_timings={:?}", v.timings());
    memory("after_verify_before_controls");
    if let Ok(path) = std::env::var("ZKIE_PREVIOUS_BLOCK_PROOF") {
        match zkie_gpt2_124m_block::model::block::Proof::from_bytes(&std::fs::read(path).unwrap()) {
            Ok(old) => assert!(v.verify(&statement, &c.public(), &old).is_err()),
            Err(_) => (), // Explicit protocol-format version mismatch is rejection.
        }
        eprintln!("previous_round_proof_binding=rejected");
    }

    let contract = m.io_contract();
    let active = &out.0[..length * 768];
    eprintln!("block_io_contract={contract:?} static_entails_next_input={} observed_min={} observed_max={} sample_fits_next_input={}",
        contract.guarantees_same_input_range(), active.iter().min().unwrap(), active.iter().max().unwrap(),
        active.iter().all(|&x| x >= contract.input_min && x <= contract.input_max));
    let mut changed_input = input.clone();
    changed_input.0[0][0] += 1;
    assert!(v
        .verify(
            &Statement {
                input: changed_input,
                output: out.clone()
            },
            &c.public(),
            &proof
        )
        .is_err());
    let mut changed_output = out.clone();
    changed_output.0[0] += 1;
    assert!(v
        .verify(
            &Statement {
                input: input.clone(),
                output: changed_output
            },
            &c.public(),
            &proof
        )
        .is_err());
    #[cfg(feature = "research-test-hooks")]
    {
        let mut bad_scale =
            Gpt2Block::verifier_for_request(&p, &c.public(), &registry, length).unwrap();
        let mut bad_ln2_scale =
            Gpt2Block::verifier_for_request(&p, &c.public(), &registry, length).unwrap();
        bad_ln2_scale.research_wrong_ln2_scale();
        assert!(bad_ln2_scale
            .verify(&statement, &c.public(), &proof)
            .is_err());
        let mut omitted_input_verifier =
            Gpt2Block::verifier_for_request(&p, &c.public(), &registry, length).unwrap();
        omitted_input_verifier.research_omit_residual_input();
        assert!(omitted_input_verifier
            .verify(&statement, &c.public(), &proof)
            .is_err());
        bad_scale.research_wrong_residual_scale();
        assert!(bad_scale.verify(&statement, &c.public(), &proof).is_err());
        eprintln!(
            "residual_wrong_input_omitted_x_missing_projection_and_applicable_scale_or_reciprocal_config=rejected"
        );
    }
    let mut shorter_statement = Statement {
        input: shorter,
        output: out.clone(),
    };
    assert!(v.verify(&shorter_statement, &c.public(), &proof).is_err());
    shorter_statement.input = input.clone();
    shorter_statement.output.0[1] = 1;
    assert!(v.verify(&shorter_statement, &c.public(), &proof).is_err());
    assert!(out.0[length * 768..].iter().all(|&x| x == 0));
    let mut padded = out;
    padded.0[length * 768] = 1;
    assert!(v
        .verify(
            &Statement {
                input,
                output: padded
            },
            &c.public(),
            &proof
        )
        .is_err());
    #[cfg(feature = "research-test-hooks")]
    {
        use zkie_gpt2_124m_block::model::block::Proof;
        let mut controls: Vec<fn(&mut Proof)> = vec![
            Proof::research_wrong_residual2_skip,
            Proof::research_omit_residual2_branch,
            Proof::research_wrong_residual2_merge,
            Proof::research_omit_mlp_output,
            Proof::research_omit_mlp_output_relation,
            Proof::research_omit_gelu_merge,
            Proof::research_wrong_gelu_index,
            Proof::research_wrong_gelu_rounding,
            Proof::research_omit_gelu,
            Proof::research_omit_gelu_chunk,
            Proof::research_omit_mlp,
            Proof::research_omit_mlp_relation,
            Proof::research_omit_ln2,
            Proof::research_wrong_bucket,
            Proof::research_wrong_publication,
            Proof::research_wrong_c,
            Proof::research_wrong_mask,
            Proof::research_wrong_exp,
            Proof::research_omit_score,
            Proof::research_wrong_score_opening,
            Proof::research_wrong_value_view,
            Proof::research_omit_score_range,
            Proof::research_wrong_score_claim,
            Proof::research_wrong_range_claim,
            Proof::research_wrong_lookup_index,
            Proof::research_omit_normalization,
            Proof::research_omit_projection,
            Proof::research_wrong_projection_floor,
            Proof::research_omit_projection_view,
            Proof::research_omit_projection_linear,
            Proof::research_omit_attention,
            Proof::research_omit_value_range,
            Proof::research_wrong_p_merge,
            Proof::research_omit_p_merge,
            Proof::research_omit_p_reduction,
        ];
        controls.extend([
            Proof::research_omit_ln2_floor,
            Proof::research_wrong_ln2_merge,
            Proof::research_wrong_ln2_remainder,
            Proof::research_wrong_ln2_input_root,
            Proof::research_wrong_ln2_a,
            Proof::research_wrong_ln2_b,
        ]);
        eprintln!("proof_mutation_controls={}", controls.len());
        for (control_index, mutate) in controls.into_iter().enumerate() {
            eprintln!("proof_control_index={control_index}");
            let mut bad = Proof::from_bytes(&bytes).unwrap();
            mutate(&mut bad);
            assert!(v.verify(&statement, &c.public(), &bad).is_err());
        }
        use zkie_core::protocols::division::constant_floor::Rounding;
        for which in 0..6 {
            let mut bad = p.clone();
            match which {
                0 => bad.ln1_precision.requantization = Rounding::NearestTiesPositiveInfinity,
                1 => bad.ln2_precision.requantization = Rounding::NearestTiesPositiveInfinity,
                2 => bad.shared_rescale_rounding = Rounding::Floor,
                3 => bad.output_rescale_rounding = Rounding::Floor,
                4 => bad.softmax_rounding = Rounding::Floor,
                _ => bad.gelu_precision.rounding = Rounding::Floor,
            }
            assert!(
                Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err(),
                "rounding instance {which}"
            );
        }
        eprintln!("instance_rounding_binding_controls=6 rejected");
        let mut wrong_range_strategy = p.clone();
        wrong_range_strategy.softmax_range_chunk_bits = 0;
        assert!(Gpt2Block::verifier(&wrong_range_strategy, &c.public(), c.identity()).is_err());
        eprintln!("chunk_range_configuration_binding=rejected");
        for choice in 0..5 {
            let mut wrong = p.clone();
            let bits = zkie_core::protocols::range::strategy::Strategy::Bits;
            match choice {
                0 => wrong.gelu_precision.range_strategy = bits,
                1 => wrong.operand_range_strategy = bits,
                2 => wrong.output_range_strategy = bits,
                3 => wrong.ln1_precision.range_strategy = bits,
                _ => wrong.ln2_precision.range_strategy = bits,
            };
            assert!(Gpt2Block::verifier(&wrong, &c.public(), c.identity()).is_err());
        }
        eprintln!("general_range_instance_binding=5 rejected");

        let mut other_layer = p.clone();
        other_layer.layer_index = 1;
        assert!(Gpt2Block::verifier(&other_layer, &c.public(), c.identity()).is_err());
        eprintln!("layer_publication_binding=rejected");
        let mut bad = p.clone();
        bad.gelu_precision.output_fraction_bits = 16;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.gelu_table[1] += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_output_weights[0] += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_output_bias[0] += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_output_precision.bias_fraction_bits += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_output_precision.input_fraction_bits += 1;
        assert!(Gpt2Block::new(&bad, length).is_err());
        let mut bad = p.clone();
        bad.mlp_weights[0] += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_bias[0] += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_precision.bias_fraction_bits += 1;
        assert!(Gpt2Block::verifier(&bad, &c.public(), c.identity()).is_err());
        let mut bad = p.clone();
        bad.mlp_precision.output_fraction_bits += 1;
        assert!(Gpt2Block::new(&bad, length).is_err());
        let mut bad_ln2_gamma = p.clone();
        bad_ln2_gamma.ln2_gamma[0] += 1;
        assert!(Gpt2Block::verifier(&bad_ln2_gamma, &c.public(), c.identity()).is_err());
        let mut bad_ln2_beta = p.clone();
        bad_ln2_beta.ln2_beta[0] += 1;
        assert!(Gpt2Block::verifier(&bad_ln2_beta, &c.public(), c.identity()).is_err());
        let mut bad_ln2_config = p.clone();
        bad_ln2_config.ln2_precision.input_bits += 1;
        // Normalization-derived bound is independent of input width; the
        // changed instance is nevertheless incompatible with the publication.
        assert!(Gpt2Block::verifier(&bad_ln2_config, &c.public(), c.identity()).is_err());
        let mut invalid_ln2_config = p.clone();
        invalid_ln2_config.ln2_precision.input_bits = 1;
        assert!(Gpt2Block::new(&invalid_ln2_config, statement.input.0.len()).is_err());
        let mut bad_table = p.clone();
        let middle = bad_table.table.len() / 2;
        bad_table.table[middle] += 1;
        assert!(Gpt2Block::new(&bad_table, statement.input.0.len()).is_err());
        assert!(Gpt2Block::verifier(&bad_table, &c.public(), c.identity()).is_err());
        let mut wrong_clip = p.clone();
        wrong_clip.exp_clip_magnitude = if p.exp_clip_magnitude == 12 { 16 } else { 12 };
        assert!(Gpt2Block::new(&wrong_clip, statement.input.0.len()).is_err());
        assert!(Gpt2Block::verifier(&wrong_clip, &c.public(), c.identity()).is_err());
        eprintln!("exp_clip_instance_binding=rejected");
        let mut bad_probability_bits = p.clone();
        bad_probability_bits.probability_bits = if p.probability_bits == 15 { 14 } else { 15 };
        assert!(Gpt2Block::verifier(&bad_probability_bits, &c.public(), c.identity()).is_err());
        if let (Ok(peer_bits), Ok(peer_table), Ok(peer_numeric)) = (
            std::env::var("ZKIE_CROSS_BITS"),
            std::env::var("ZKIE_CROSS_TABLE"),
            std::env::var("ZKIE_CROSS_NUMERIC"),
        ) {
            use sha2::{Digest, Sha256};
            let mut peer = p.clone();
            peer.probability_bits = peer_bits.parse().unwrap();
            peer.output_precision =
                zkie_gpt2_124m_block::config::precision::output_projection_natural(
                    peer.probability_bits,
                )
                .unwrap();
            peer.output_bias = read(&Path::new(&peer_numeric).join("bias.i64le"));
            peer.table = read(Path::new(&peer_table));
            let mut h = Sha256::new();
            for value in &peer.table {
                h.update(value.to_le_bytes());
            }
            peer.table_digest = h.finalize().into();
            let peer_model = Gpt2Block::new(&peer, statement.input.0.len()).unwrap();
            let peer_c = peer_model.commit().unwrap();
            assert_ne!(peer_c.dag_id(), c.dag_id());
            let peer_v = Gpt2Block::verifier(&peer, &peer_c.public(), peer_c.identity()).unwrap();
            assert!(peer_v.verify(&statement, &peer_c.public(), &proof).is_err());
            eprintln!("cross_probability_config_proof=rejected");
        }
        let mut bad_precision = p.clone();
        bad_precision.output_precision.rescale_shift = 4;
        assert!(Gpt2Block::new(&bad_precision, statement.input.0.len()).is_err());
        assert!(Gpt2Block::verifier(&bad_precision, &c.public(), c.identity()).is_err());
        if let Ok(peer_dir) = std::env::var("ZKIE_PROJECTION_PEER") {
            let mut peer = p.clone();
            let q7 = p.output_precision.rescale_shift != 0;
            peer.output_precision = if q7 {
                zkie_gpt2_124m_block::config::precision::output_projection_q51_q7()
            } else {
                zkie_gpt2_124m_block::config::precision::output_projection_q51()
            };
            peer.output_weights = read(&Path::new(&peer_dir).join(if q7 {
                "weight-q7.i64le"
            } else {
                "weight-q12.i64le"
            }));
            assert!(Gpt2Block::verifier(&peer, &c.public(), c.identity()).is_err());
            eprintln!("cross_precision_and_weights_verifier=rejected");
        }
        let mut bad_params = p.clone();
        bad_params.output_weights[0] += 1;
        assert!(Gpt2Block::verifier(&bad_params, &c.public(), c.identity()).is_err());
        let mut bad_params = p.clone();
        bad_params.output_bias[0] += 1;
        assert!(Gpt2Block::verifier(&bad_params, &c.public(), c.identity()).is_err());
        let mut bad_c = c.public();
        bad_c.research_wrong_identity();
        assert!(v.verify(&statement, &bad_c, &proof).is_err());
        eprintln!(
            "selected_ln2_controls_wrong_weights_config_and_existing_negative_controls=rejected"
        );
    }
    for (security, pow) in [(p.security + 1, p.pow), (p.security, p.pow + 1)] {
        let mut incompatible = p.clone();
        incompatible.security = security;
        incompatible.pow = pow;
        assert!(Gpt2Block::verifier(&incompatible, &c.public(), c.identity()).is_err());
    }
    eprintln!("pcs_parameter_binding_controls=2 rejected");
    #[cfg(feature = "research-test-hooks")]
    check_pcs_parameters(&p);
    memory("after_negative_controls");
    eprintln!(
        "reference_equal={} wrong_length_output_padding_cross_context=rejected",
        bucket * 768
    );
}


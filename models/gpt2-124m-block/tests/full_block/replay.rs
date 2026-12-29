use super::*;

#[test]
#[ignore = "requires saved independent bucket proof and captured GPT-2 fixture"]
fn independent_bucket_saved_proof_verifier() {
    use zkie_engine::execution::publication::BucketCommitment;
    use zkie_gpt2_124m_block::model::{
        block::{Gpt2Block, Proof},
        block::{Output, Statement},
    };
    let (p, input) = published_fixture();
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let m = Gpt2Block::new(&p, input.0.len()).unwrap();
    let id: [u8; 32] = std::fs::read(std::env::var("ZKIE_PUBLISHED_ID").unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let c = m
        .read_public_commitments(
            &std::fs::read(std::env::var("ZKIE_PUBLISHED_COMMITMENT").unwrap()).unwrap(),
            BucketCommitment(id),
        )
        .unwrap();
    let registry = zkie_engine::execution::publication::ApprovedBuckets::new(
        zkie_gpt2_124m_block::config::buckets::bucket_set().unwrap(),
        &[(m.bucket(), BucketCommitment(id))],
    )
    .unwrap();
    assert_eq!(
        zkie_core::metrics::snapshot()
            .iter()
            .find(|v| v.0 == "pcs_commit")
            .unwrap()
            .1,
        0
    );
    eprintln!("saved_publication_loaded_without_recommit=true");
    let v = Gpt2Block::verifier_for_request(&p, &c, &registry, input.0.len()).unwrap();
    let static_commits = zkie_core::metrics::snapshot()
        .iter()
        .find(|v| v.0 == "pcs_commit")
        .unwrap()
        .1;
    // Diagnostic only: native Linear chunk counts depend on the selected bucket.
    // Static roots are authenticated by the actual verifier, not by a T64 count.
    eprintln!("projection_and_mlp_static_authentication_commitments={static_commits}");
    let saved_bytes = std::fs::read(std::env::var("ZKIE_PUBLISHED_PROOF").unwrap()).unwrap();
    #[cfg(feature = "research-test-hooks")]
    if std::env::var("ZKIE_AUDIT_LEGACY").as_deref() == Ok("1") {
        assert!(Proof::from_bytes(&saved_bytes).is_err());
        let legacy = Proof::research_from_legacy_bytes(&saved_bytes).unwrap();
        let sizes = legacy.research_serialization_sizes(true).unwrap();
        assert_eq!(sizes.total(), saved_bytes.len() as u64);
        eprintln!(
            "legacy_serialization_categories={sizes:?} proof_bytes={}",
            saved_bytes.len()
        );
        return;
    }
    let proof = Proof::from_bytes(&saved_bytes).unwrap();
    let output = Output(read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap())));
    v.verify(
        &Statement {
            input: input.clone(),
            output: output.clone(),
        },
        &c.public(),
        &proof,
    )
    .unwrap();
    #[cfg(feature = "research-test-hooks")]
    check_pcs_parameters(&p);
    #[cfg(feature = "research-test-hooks")]
    if std::env::var("ZKIE_REPLAY_CONTROLS").as_deref() == Ok("1") {
        let statement = Statement {
            input: input.clone(),
            output: output.clone(),
        };
        let bytes = saved_bytes.clone();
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
    }
    eprintln!("independent_bucket_saved_proof_verified");
}


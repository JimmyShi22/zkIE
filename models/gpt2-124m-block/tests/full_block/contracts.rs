use super::*;

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn projection_precision_budget_changes_dag() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, input) = published_fixture();
    let model = Gpt2Block::new(&p, input.0.len()).unwrap();
    let c = model.commit().unwrap();
    let mut other = p.clone();
    other.output_precision.quality_budget_numerator += 1;
    let next = Gpt2Block::new(&other, input.0.len())
        .unwrap()
        .commit()
        .unwrap();
    assert_ne!(next.dag_id(), c.dag_id());
    assert!(Gpt2Block::verifier(&other, &c.public(), c.identity()).is_err());
}

#[test]
#[ignore = "requires captured GPT-2 fixture; 512 is inference only"]
fn independent_bucket_basic_16_and_512() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, original) = published_fixture();
    let reference = read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()));
    for (length, bucket, domains) in [
        (
            16usize,
            16usize,
            (
                4096usize,
                p.table.len().next_power_of_two(),
                p.table.len().next_power_of_two(),
            ),
        ),
        (
            65usize,
            512usize,
            (
                4194304usize,
                p.table.len().next_power_of_two(),
                p.table.len().next_power_of_two(),
            ),
        ),
    ] {
        let mut input = original.clone();
        input.0.resize(length, vec![0; 768]);
        if bucket == 512 && p.probability_bits == 10 {
            assert!(matches!(Gpt2Block::new(&p, length), Err("invalid budget")));
            eprintln!("bucket=512 q10_rejected=invalid budget");
            continue;
        }
        let model = Gpt2Block::new(&p, length).unwrap();
        assert_eq!(model.initialized_buckets(), [bucket]);
        #[cfg(feature = "research-test-hooks")]
        eprintln!(
            "mlp_output_contract_t{bucket}={:?}",
            model.research_mlp_output_contract()
        );
        #[cfg(feature = "research-test-hooks")]
        eprintln!(
            "residual_contract_t{bucket}={:?}",
            model.research_residual_contract()
        );
        assert_eq!(model.actual_domains(), domains);
        zkie_core::metrics::reset();
        let c = model.commit().unwrap();
        assert_eq!(c.bucket(), bucket);
        let ctx = model.inference(&input, &c).unwrap();
        let output = &ctx
            .for_request(&model.request_key(&input, &c).unwrap())
            .unwrap()
            .0
             .0;
        for i in 0..bucket {
            for d in 0..768 {
                let v = output[i * 768 + d];
                if i < length.min(60) {
                    assert_eq!(v, reference[i * 768 + d]);
                }
                if i >= length {
                    assert_eq!(v, 0);
                }
            }
        }
        eprintln!("bucket={bucket} length={length} domains={domains:?} initialized={:?} commit_and_inference=ok 512_proof_not_run", model.initialized_buckets());
    }
}

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn block_16_component_pipeline_roundtrip() {
    use zkie_engine::execution::publication::ApprovedBuckets;
    use zkie_gpt2_124m_block::model::block::{Gpt2Block, Statement};
    let (parameters, mut input) = published_fixture();
    input.0.truncate(16);
    let model = Gpt2Block::new(&parameters, 16).unwrap();
    let commitments = model.commit().unwrap();
    let execution = model.inference(&input, &commitments).unwrap();
    zkie_engine::execution::claims::diagnostics::start();
    let (output, proof) = model.prove(&input, &commitments, Some(&execution)).unwrap();
    eprintln!(
        "engine_claims_prove={:?}",
        zkie_engine::execution::claims::diagnostics::finish()
    );
    let registry = ApprovedBuckets::new(
        zkie_gpt2_124m_block::config::buckets::bucket_set().unwrap(),
        &[(16, commitments.identity())],
    )
    .unwrap();
    let verifier = Gpt2Block::verifier_for_request(
        &parameters,
        &commitments.public(),
        &registry,
        input.0.len(),
    )
    .unwrap();
    verifier
        .verify(&Statement { input, output }, &commitments.public(), &proof)
        .unwrap();
}

#[test]
#[ignore = "requires real table and projection weights at an unsafe natural precision"]
fn unsafe_natural_precision_is_rejected() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, input) = published_fixture();
    assert!(p.probability_bits >= 16 && p.probability_bits < 20);
    match Gpt2Block::new(&p, input.0.len()) {
        Ok(_) => panic!("unsafe natural projection accepted"),
        Err(error) => eprintln!("unsafe_natural_precision_rejected={error}"),
    }
}

#[test]
#[ignore = "requires the real Q10 table and captured weights"]
fn q10_512_bucket_tolerance_is_rejected() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, _) = published_fixture();
    assert_eq!(p.probability_bits, 10);
    match Gpt2Block::new(&p, 65) {
        Ok(_) => panic!("unsafe normalization tolerance accepted"),
        Err(error) => eprintln!("q10_512_rejected={error}"),
    }
}

#[test]
#[ignore = "requires captured GPT-2 fixture"]
fn mlp_output_compute_reference() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, input) = published_fixture();
    let m = Gpt2Block::new(&p, input.0.len()).unwrap();
    let c = m.commit().unwrap();
    let ctx = m.inference(&input, &c).unwrap();
    assert_eq!(
        ctx.for_request(&m.request_key(&input, &c).unwrap())
            .unwrap()
            .0
             .0,
        read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()))
    );
}

#[test]
#[ignore = "requires preserved Step 4.2.12 proof bytes"]
fn archived_rne_block_proof_is_rejected() {
    let bytes = std::fs::read(std::env::var("ZKIE_OLD_RNE_BLOCK_PROOF").unwrap()).unwrap();
    assert!(zkie_gpt2_124m_block::model::block::Proof::from_bytes(&bytes).is_err());
}

#[test]
#[ignore = "requires captured GPT-2 fixture; no full proof"]
fn score_range_instance_binding_and_reference() {
    use zkie_gpt2_124m_block::model::block::Gpt2Block;
    let (p, input) = published_fixture();
    let model = Gpt2Block::new(&p, input.0.len()).unwrap();
    let c = model.commit().unwrap();
    let ctx = model.inference(&input, &c).unwrap();
    let output = &ctx
        .for_request(&model.request_key(&input, &c).unwrap())
        .unwrap()
        .0
         .0;
    assert_eq!(
        *output,
        read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()))
    );
    let mut changed = p.clone();
    changed.score_operand_bits = if p.score_operand_bits == 29 { 28 } else { 29 };
    let other = Gpt2Block::new(&changed, input.0.len()).unwrap();
    let c2 = other.commit().unwrap();
    assert_ne!(c.dag_id(), c2.dag_id());
    assert!(Gpt2Block::verifier(&changed, &c.public(), c.identity()).is_err());
    let mut margin_changed = p.clone();
    margin_changed.softmax_c_extra -= 1;
    let margin_model = Gpt2Block::new(&margin_changed, input.0.len()).unwrap();
    let margin_commitment = margin_model.commit().unwrap();
    assert_ne!(c.dag_id(), margin_commitment.dag_id());
    assert!(Gpt2Block::verifier(&margin_changed, &c.public(), c.identity()).is_err());
    changed.score_operand_bits = 30;
    assert!(Gpt2Block::new(&changed, input.0.len()).is_err());
    eprintln!(
        "configured_score_range_reference_equal={}; configured_width={}",
        output.len(),
        p.score_operand_bits
    );
}

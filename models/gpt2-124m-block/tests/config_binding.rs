mod common;
use common::stage_model::Gpt2LayerNorm;
use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_gpt2_124m_block::{
    config::{q12_config, q8_config},
    model::{block::Input, component_test_support::layer_norm::Statement},
};
#[test]
fn q8_and_q12_instances_reject_cross_configuration_proof() {
    let p = Parameters {
        version: 1,
        num_variables: 9,
        security_bits: 32,
        pow_bits: 10,
    };
    let gamma = vec![256; 768];
    let beta = vec![0; 768];
    let input = Input(vec![vec![0; 768]; 2]);
    let q8 = Gpt2LayerNorm::new(gamma.clone(), beta.clone(), p, q8_config(), 2).unwrap();
    let q12 = Gpt2LayerNorm::new(gamma.clone(), beta.clone(), p, q12_config(), 2).unwrap();
    let c8 = q8.commit().unwrap();
    let c12 = q12.commit().unwrap();
    assert_ne!(c8.dag_id(), c12.dag_id());
    let context = q12.inference(&input, &c12).unwrap();
    let (output, proof) = q12.prove(&input, &c12, Some(&context)).unwrap();
    let v12 = Gpt2LayerNorm::verifier(
        gamma.clone(),
        beta.clone(),
        p,
        q12_config(),
        2,
        c12.dag_id(),
    )
    .unwrap();
    v12.verify(
        &Statement {
            input: input.clone(),
            output: output.clone(),
        },
        &c12.public(),
        &proof,
    )
    .unwrap();
    let v8 = Gpt2LayerNorm::verifier(gamma, beta, p, q8_config(), 2, c8.dag_id()).unwrap();
    assert!(v8
        .verify(&Statement { input, output }, &c8.public(), &proof)
        .is_err());
}

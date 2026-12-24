use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_gpt2_block::{
    config::BlockConfig,
    model::{Block, Input},
    numeric::run,
};

#[test]
fn supported_configuration_uses_common_model_and_rejects_unsupported_shapes() {
    let params = Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    };
    let config = BlockConfig::default();
    let model = Block::new_with_config(7, params, config).unwrap();
    assert_eq!(model.config(), config);
    let mut invalid = config;
    invalid.hidden = 8;
    assert!(Block::new_with_config(7, params, invalid).is_err());
    let mut invalid = config;
    invalid.nodes.ln2.output_fraction_bits = 9;
    assert!(Block::new_with_config(7, params, invalid).is_err());
    let mut invalid = config;
    invalid.nodes.q.weight_fraction_bits = 7;
    assert!(Block::new_with_config(7, params, invalid).is_err());
    let mut invalid = config;
    invalid.nodes.softmax.minimum_nonzero_input = -2049;
    assert!(Block::new_with_config(7, params, invalid).is_err());
    let trace = run(7).unwrap();
    let input = Input(
        trace
            .input
            .iter()
            .map(|r| r.iter().map(|&x| x as i64).collect())
            .collect(),
    );
    let c = model.commit().unwrap();
    let fractions: std::collections::BTreeSet<_> = c
        .node_configs()
        .nodes()
        .iter()
        .filter(|n| n.relation == "mul-cubic-v1")
        .filter_map(|n| n.parameters.iter().find(|(name, _)| name == "output"))
        .filter_map(|(_, value)| {
            if let zkie_graph::node::config::Parameter::Fixed { fraction_bits, .. } = value {
                Some(*fraction_bits)
            } else {
                None
            }
        })
        .collect();
    assert!(
        fractions.len() >= 2,
        "same-type graph nodes retain independent effective precision"
    );
    let expected_id = [
        0x4f, 0x0a, 0x21, 0x13, 0xd4, 0xc8, 0x6f, 0x60, 0x12, 0xf0, 0x97, 0xa9, 0x4b, 0x7c, 0xe1,
        0xb6, 0x89, 0x0a, 0xfe, 0xab, 0x87, 0xed, 0x63, 0x47, 0x66, 0x88, 0xf1, 0xa3, 0x1a, 0x82,
        0xd2, 0xe1,
    ];
    assert_ne!(
        c.dag_id().0,
        expected_id,
        "per-node numeric contracts must change the approved graph identity"
    );
    eprintln!(
        "block_dag_id={}",
        c.dag_id()
            .0
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    let context = model.inference(&input, &c).unwrap();
    let (out, _) = context
        .for_request(&model.request_key(&input, &c).unwrap())
        .unwrap();
    let expected = &trace.stages.iter().find(|s| s.0 == "output").unwrap().1;
    for r in 0..3 {
        for f in 0..4 {
            assert_eq!(out.0[(r << 4) | f], expected[r][f] as i64);
        }
    }
}

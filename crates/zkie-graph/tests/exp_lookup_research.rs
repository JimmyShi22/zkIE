//! Complete static 256-entry EXP-table membership component, not Softmax.
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::data_node::lookup_adapter::{self as logup, Data, Roots};
#[test]
fn certified_research_exp_table_lookup() {
    let raw = include_bytes!("../../../research/v13-step3/results/table-a4-b22.u64le");
    assert_eq!(raw.len(), 256 * 8);
    let table: Vec<_> = raw
        .chunks_exact(8)
        .map(|c| Scalar::new(u64::from_le_bytes(c.try_into().unwrap())))
        .collect();
    let indices: Vec<_> = (0..256).map(|i| ((i * 17) % 256) as u8).collect();
    let index: Vec<_> = indices.iter().map(|i| Scalar::new(*i as u64)).collect();
    let values: Vec<_> = indices.iter().map(|i| table[*i as usize]).collect();
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let (ir, id) = b.commit(&index, &mut b.context()).unwrap();
    let (vr, vd) = b.commit(&values, &mut b.context()).unwrap();
    let (tr, td) = b.commit(&table, &mut b.context()).unwrap();
    let roots = Roots {
        index: ir,
        value: vr,
        table: tr,
    };
    let data = Data {
        index: id,
        value: vd,
        table: td,
    };
    let proof = logup::prove(&b, &roots, &data, &indices, &values, &table).unwrap();
    assert!(logup::verify(&b, &roots, &proof).is_ok());
}

mod support;

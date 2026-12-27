//! GPT-2 Block definition and independent execution commitment binding.
use super::{causal_softmax as soft, output_projection};
use crate::config::{buckets::TOKEN_BUCKETS, parameters::ModelParameters};
use sha2::{Digest, Sha256};
use zkie_engine::execution::publication::{
    BucketCommitment, ModelDefinitionId, StaticRecord, StaticSetId,
};

pub(super) fn definition(p: &ModelParameters) -> ModelDefinitionId {
    let mut h = Sha256::new();
    h.update(b"gpt2-block0-ln2-independent-buckets-v3");
    h.update(b"smallest-bucket;valid-prefix;causal-mask-v1");
    for &t in TOKEN_BUCKETS {
        h.update((t as u64).to_le_bytes());
    }
    h.update((p.security as u64).to_le_bytes());
    h.update((p.pow as u64).to_le_bytes());
    h.update([p.exp_bits, p.probability_bits]);
    h.update(p.table_digest);
    let precision = p.output_precision;
    h.update([
        precision.context_fraction_bits,
        precision.rescale_shift,
        precision.weight_fraction_bits,
        precision.output_fraction_bits,
        precision.numerator_bits,
        precision.quotient_bits,
    ]);
    h.update(precision.quality_budget_numerator.to_le_bytes());
    h.update(precision.quality_budget_denominator.to_le_bytes());
    for v in &p.ln2_gamma {
        h.update(v.to_le_bytes());
    }
    for v in &p.ln2_beta {
        h.update(v.to_le_bytes());
    }
    let c = p.ln1_precision;
    h.update(b"ln1-instance-precision-v1");
    for v in [c.fx, c.fg, c.fb, c.fy, c.k] {
        h.update(v.to_le_bytes());
    }
    h.update([c.input_bits, c.sqrt_bits]);
    for v in [c.epsilon, c.target, c.l_min] {
        h.update(v.to_le_bytes());
    }
    let c = p.ln2_precision;
    for v in [c.fx, c.fg, c.fb, c.fy, c.k] {
        h.update(v.to_le_bytes());
    }
    h.update([c.input_bits, c.sqrt_bits]);
    for v in [c.epsilon, c.target, c.l_min] {
        h.update(v.to_le_bytes());
    }
    for x in &p.output_weights {
        h.update(x.to_le_bytes());
    }
    for x in &p.output_bias {
        h.update(x.to_le_bytes());
    }
    if let Some(config) = p.reciprocal_ln1 {
        h.update(b"reciprocal-ln1-model-v1");
        match zkie_graph::node::op_node::layer_norm::reciprocal_instance::Frozen::new(config) {
            Ok(f) => h.update(f.canonical_spec()),
            Err(_) => h.update(b"invalid-reciprocal-ln1-config"),
        }
    }
    if let Some(config) = p.reciprocal_ln2 {
        h.update(b"reciprocal-ln2-model-v1");
        match zkie_graph::node::op_node::layer_norm::reciprocal_instance::Frozen::new(config) {
            Ok(f) => h.update(f.canonical_spec()),
            Err(_) => h.update(b"invalid-reciprocal-config"),
        }
    }
    if let Some(config) = p.fused_ln2 {
        h.update(b"fused-ln2-model-v1");
        h.update(bincode::serialize(&config).expect("fused config serialization"));
    }
    ModelDefinitionId(h.finalize().into())
}
pub(super) fn identity(
    p: &ModelParameters,
    bucket: usize,
    c: &soft::Commitments,
    projection: &output_projection::Commitments,
    ln2: &super::layer_norm::Commitments,
    dag: zkie_graph::numeric::contract::ProofDagId,
) -> Result<BucketCommitment, &'static str> {
    let record = StaticRecord {
        name: "bucket-static-commitments".into(),
        encoding: b"gpt2-prefix-static-v1".to_vec(),
        pcs_parameters: format!("security={};pow={}", p.security, p.pow).into_bytes(),
        commitment: c.commitment_material()?,
    };
    let output_record = StaticRecord {
        name: "output-projection-static".into(),
        encoding: b"gpt2-projection-i64-configured-v3".to_vec(),
        pcs_parameters: format!("security={};pow={}", p.security, p.pow).into_bytes(),
        commitment: bincode::serialize(&(&projection.weights, &projection.bias))
            .map_err(|_| "projection static encoding")?,
    };
    let ln2_record = StaticRecord {
        name: "ln2-static".into(),
        encoding: b"gpt2-ln2-q12-v1".to_vec(),
        pcs_parameters: format!("security={};pow={}", p.security, p.pow).into_bytes(),
        commitment: ln2.encode_public()?,
    };
    BucketCommitment::derive(
        definition(p),
        bucket,
        dag,
        StaticSetId::from_records(&[record, output_record, ln2_record])?,
    )
}

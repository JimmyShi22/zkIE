//! GPT-2 Block definition and independent execution commitment binding.
use super::{causal_softmax as soft, output_projection};
use crate::config::{buckets::TOKEN_BUCKETS, parameters::ModelParameters};
use sha2::{Digest, Sha256};
use zkie_engine::execution::publication::{
    BucketCommitment, ModelDefinitionId, StaticRecord, StaticSetId,
};

pub(super) fn definition(p: &ModelParameters) -> ModelDefinitionId {
    let mut h = Sha256::new();
    h.update(b"gpt2-block-pcs-logup-gkr-independent-buckets-v19");
    h.update(bincode::serialize(&p.resources.pcs_config()).expect("PCS grouping config"));
    h.update(b"smallest-bucket;valid-prefix;causal-mask-v1");
    h.update((p.layer_index as u64).to_le_bytes());
    h.update([p.score_operand_bits]);
    h.update(p.softmax_c_extra.to_le_bytes());
    h.update([p.softmax_range_chunk_bits]);
    h.update([
        p.operand_range_strategy as u8,
        p.output_range_strategy as u8,
        p.ln1_precision.range_strategy as u8,
        p.ln2_precision.range_strategy as u8,
    ]);
    for &t in TOKEN_BUCKETS {
        h.update((t as u64).to_le_bytes());
    }
    h.update((p.security as u64).to_le_bytes());
    h.update((p.pow as u64).to_le_bytes());
    h.update([p.exp_bits, p.probability_bits, p.exp_clip_magnitude]);
    h.update(p.table_digest);
    h.update(
        bincode::serialize(&(
            p.softmax_rounding,
            p.shared_rescale_rounding,
            p.output_rescale_rounding,
        ))
        .expect("instance rounding"),
    );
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
    h.update(bincode::serialize(&c.requantization).expect("LN1 rounding"));
    h.update(b"ln1-instance-precision-v1");
    for v in [c.fx, c.fg, c.fb, c.fy, c.k] {
        h.update(v.to_le_bytes());
    }
    h.update([c.input_bits, c.sqrt_bits]);
    for v in [c.epsilon, c.target, c.l_min] {
        h.update(v.to_le_bytes());
    }
    let c = p.ln2_precision;
    h.update(bincode::serialize(&c.requantization).expect("LN2 rounding"));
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
    h.update(bincode::serialize(&p.mlp_precision).expect("fixed precision encoding"));
    for v in p.mlp_weights.iter().chain(&p.mlp_bias) {
        h.update(v.to_le_bytes());
    }
    h.update(bincode::serialize(&p.mlp_output_precision).expect("linear config"));
    for v in p.mlp_output_weights.iter().chain(&p.mlp_output_bias) {
        h.update(v.to_le_bytes());
    }
    h.update(bincode::serialize(&p.gelu_precision).expect("GELU config encoding"));
    ModelDefinitionId(h.finalize().into())
}
pub(super) fn identity(
    p: &ModelParameters,
    bucket: usize,
    c: &soft::Commitments,
    projection: &output_projection::Commitments,
    ln2: &super::layer_norm::Commitments,
    mlp: &super::linear::Commitments,
    gelu: &super::gelu::Commitments,
    mlp_output: &super::linear::Commitments,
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
    let mlp_record = StaticRecord {
        name: "mlp-fc-static".into(),
        encoding: b"linear-native-i64-v1".to_vec(),
        pcs_parameters: format!("security={};pow={}", p.security, p.pow).into_bytes(),
        commitment: bincode::serialize(&(&mlp.weights, &mlp.bias))
            .map_err(|_| "MLP roots encoding")?,
    };
    let gelu_record = StaticRecord {
        name: "gelu-table".into(),
        encoding: b"gelu-new-signed-i64-rne-v1".to_vec(),
        pcs_parameters: format!("security={};pow={}", p.security, p.pow).into_bytes(),
        commitment: bincode::serialize(&gelu.root).map_err(|_| "GELU root encoding")?,
    };
    let mlp_output_record = StaticRecord {
        name: "mlp-output-static".into(),
        encoding: b"linear-native-i64-v1".to_vec(),
        pcs_parameters: format!("security={};pow={}", p.security, p.pow).into_bytes(),
        commitment: bincode::serialize(&(&mlp_output.weights, &mlp_output.bias))
            .map_err(|_| "MLP output roots")?,
    };
    BucketCommitment::derive(
        definition(p),
        bucket,
        dag,
        StaticSetId::from_records(&[
            record,
            output_record,
            ln2_record,
            mlp_record,
            gelu_record,
            mlp_output_record,
        ])?,
    )
}

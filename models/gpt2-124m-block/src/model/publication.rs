//! GPT-2 Block definition and independent execution commitment binding.
use super::causal_softmax as soft;
use crate::config::{buckets::TOKEN_BUCKETS, parameters::ModelParameters};
use sha2::{Digest, Sha256};
use zkie_engine::execution::publication::{
    BucketCommitment, ModelDefinitionId, StaticRecord, StaticSetId,
};

pub(super) fn definition(p: &ModelParameters) -> ModelDefinitionId {
    let mut h = Sha256::new();
    h.update(b"gpt2-block0-attention-value-independent-buckets-v2");
    h.update(b"smallest-bucket;valid-prefix;causal-mask-v1");
    for &t in TOKEN_BUCKETS {
        h.update((t as u64).to_le_bytes());
    }
    h.update((p.security as u64).to_le_bytes());
    h.update((p.pow as u64).to_le_bytes());
    h.update([p.exp_bits]);
    h.update(p.table_digest);
    ModelDefinitionId(h.finalize().into())
}
pub(super) fn identity(
    p: &ModelParameters,
    bucket: usize,
    c: &soft::Commitments,
    dag: zkie_graph::numeric::contract::ProofDagId,
) -> Result<BucketCommitment, &'static str> {
    let record = StaticRecord {
        name: "bucket-static-commitments".into(),
        encoding: b"gpt2-prefix-static-v1".to_vec(),
        pcs_parameters: format!("security={};pow={}", p.security, p.pow).into_bytes(),
        commitment: c.commitment_material()?,
    };
    BucketCommitment::derive(
        definition(p),
        bucket,
        dag,
        StaticSetId::from_records(&[record])?,
    )
}

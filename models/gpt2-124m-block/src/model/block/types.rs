//! Block-owned public input, output, statement, witness and wire types.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input(pub Vec<Vec<i64>>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output(pub Vec<i64>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
/// Published integer interface, distinct from observed sample magnitudes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoContract {
    pub tokens: usize,
    pub features: usize,
    pub input_fraction_bits: u8,
    pub output_fraction_bits: u8,
    pub input_min: i64,
    pub input_max: i64,
    pub output_min: i64,
    pub output_max: i64,
}
impl IoContract {
    pub fn guarantees_same_input_range(&self) -> bool {
        self.output_fraction_bits == self.input_fraction_bits
            && self.output_min >= self.input_min
            && self.output_max <= self.input_max
    }
}
pub struct Commitments {
    pub(super) bucket: usize,
    pub(super) graph: soft::Commitments,
    pub(super) projection: projection::Commitments,
    pub(super) ln2: crate::model::layer_norm::Commitments,
    pub(super) mlp: crate::model::linear::Commitments,
    pub(super) gelu: crate::model::gelu::Commitments,
    pub(super) mlp_output: crate::model::linear::Commitments,
    pub(super) gelu_node: zkie_graph::NodeId,
    pub(super) shared_node: zkie_graph::NodeId,
    pub(super) rounded_node: zkie_graph::NodeId,
    pub(super) residual_node: zkie_graph::NodeId,
    pub(super) dag: zkie_graph::numeric::contract::ProofDagId,
    pub(super) identity: BucketCommitment,
}
pub struct Witness {
    pub(super) inner: soft::Witness,
    pub(super) probabilities: Vec<i64>,
    pub(super) values: Vec<i64>,
    pub(super) context: Vec<i64>,
    pub(super) projected: Vec<i64>,
    pub(super) residual_output: Vec<i64>,
    pub(super) ln2: crate::model::ln2::Witness,
    pub(super) gelu: crate::model::gelu::Witness,
    pub(super) gelu_raw: Vec<Vec<i64>>,
    pub(super) block_output: crate::model::block_output::Witness,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    #[serde(with = "zkie_engine::pcs::manifest_archive")]
    pub(super) pcs_manifest: Vec<zkie_engine::pcs::ManifestGroup>,
    pub(super) pcs_batches: Vec<zkie_engine::pcs::BatchProof>,
    pub(super) bucket: usize,
    pub(super) length: usize,
    pub(super) identity: [u8; 32],
    pub(super) inner: soft::Proof,
    pub(super) attention: Option<value_proof::Proof>,
    pub(super) projection: Option<projection::Proof>,
    pub(super) ln2: Option<crate::model::ln2::Proof>,
    pub(super) mlp: Option<crate::model::mlp::Proof>,
    pub(super) gelu: Option<crate::model::gelu::Proof>,
    pub(super) mlp_output: Option<crate::model::mlp::Proof>,
    pub(super) block_output: Option<crate::model::block_output::Proof>,
}

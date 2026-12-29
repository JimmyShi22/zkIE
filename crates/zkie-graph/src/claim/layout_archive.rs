//! Transport adapter for opaque Graph proof blobs inside a layout archive.
//! In-memory blobs retain their canonical encoding; only the outer archive uses IDs.
use super::serialization::Proof;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use zkie_core::pcs::whir::layout;

pub fn serialize<S: Serializer>(graphs: &[Vec<u8>], s: S) -> Result<S::Ok, S::Error> {
    if !layout::active() {
        return graphs.serialize(s);
    }
    let compact = graphs
        .iter()
        .map(|bytes| {
            let proof = layout::canonical(|| Proof::from_bytes(bytes))?;
            proof.archive_bytes()
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(serde::ser::Error::custom)?;
    compact.serialize(s)
}
pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec<u8>>, D::Error> {
    let graphs = Vec::<Vec<u8>>::deserialize(d)?;
    if !layout::active() {
        return Ok(graphs);
    }
    graphs
        .into_iter()
        .map(|bytes| {
            let proof = Proof::from_archive_bytes(&bytes)?;
            layout::canonical(|| proof.to_bytes())
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(serde::de::Error::custom)
}

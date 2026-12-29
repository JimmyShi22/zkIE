//! Current v39 proof archive entry; historical readers are research-only.
use super::*;

impl Proof {
    // v39 changes only archive manifest metadata; canonical serde remains unchanged.
    pub(super) const WIRE_PREFIX: &'static [u8] = b"zkie-independent-proof-v39-manifest-dictionary";
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut bytes = Self::WIRE_PREFIX.to_vec();
        bytes.extend(zkie_core::pcs::whir::commitment_archive::scoped(|| {
            zkie_engine::pcs::manifest_archive::scoped(|| {
                zkie_core::pcs::whir::layout::encode(self)
            })
        })?);
        Ok(bytes)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let payload = bytes
            .strip_prefix(Self::WIRE_PREFIX)
            .ok_or("bucket proof version")?;
        zkie_core::pcs::whir::deferred::with_current_opening_decoding(|| {
            zkie_core::pcs::whir::commitment_archive::scoped(|| {
                zkie_engine::pcs::manifest_archive::scoped(|| {
                    zkie_core::pcs::whir::layout::decode(payload)
                })
            })
        })
    }
}

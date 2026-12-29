//! Deterministic physical grouping policy, separate from numerical precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PcsConfig {
    pub max_stacked_variables: usize,
}
impl Default for PcsConfig {
    fn default() -> Self {
        Self {
            max_stacked_variables: 20,
        }
    }
}
impl PcsConfig {
    pub fn validate(self) -> Result<Self, &'static str> {
        let elements = u32::try_from(self.max_stacked_variables)
            .ok()
            .and_then(|bits| 1usize.checked_shl(bits));
        let bytes = elements
            .and_then(|n| n.checked_mul(std::mem::size_of::<zkie_core::pcs::whir::Scalar>()));
        if self.max_stacked_variables < zkie_core::pcs::whir::Backend::minimum_num_variables()
            || !bytes.is_some_and(|n| n <= isize::MAX as usize)
        {
            return Err("PCS stacking limit exceeds addressable execution range");
        }
        // Each actual physical group still constructs and validates its own WHIR
        // parameters/FFT domain. A large policy cap does not force padding to it.
        // Machine memory admission is an execution-resource responsibility.
        Ok(self)
    }
}

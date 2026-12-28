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
        if !(5..=26).contains(&self.max_stacked_variables) {
            return Err("PCS stacking limit outside supported execution range");
        }
        Ok(self)
    }
}

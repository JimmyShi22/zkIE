//! Execution choices are independent of node precision and proof identity.
use zkie_engine::execution::resources::ExecutionResources;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionConfig {
    pub pcs_threads: usize,
}
impl Default for ExecutionConfig {
    fn default() -> Self {
        Self { pcs_threads: 16 }
    }
}
impl ExecutionConfig {
    pub fn resources(self) -> Result<ExecutionResources, &'static str> {
        ExecutionResources::new(self.pcs_threads)
    }
}

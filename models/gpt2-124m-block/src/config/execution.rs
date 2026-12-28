//! Execution choices are independent of node precision and proof identity.
use zkie_engine::execution::resources::ExecutionResources;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionConfig {
    pub pcs_threads: usize,
}
impl Default for ExecutionConfig {
    fn default() -> Self {
        Self { pcs_threads: 64 }
    }
}
impl ExecutionConfig {
    pub fn resources_with_pcs(
        self,
        config: zkie_engine::pcs::PcsConfig,
    ) -> Result<ExecutionResources, &'static str> {
        self.resources()?.with_pcs_config(config)
    }
    pub fn resources(self) -> Result<ExecutionResources, &'static str> {
        ExecutionResources::new(self.pcs_threads)
    }
}

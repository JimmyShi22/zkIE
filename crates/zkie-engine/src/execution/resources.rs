//! Generic execution resource lifecycle, independent of numeric precision.
use std::sync::Arc;
type ExecutionPool = Arc<rayon::ThreadPool>;

#[derive(Clone)]
pub struct ExecutionResources {
    pool: ExecutionPool,
    pcs: crate::pcs::PcsConfig,
}
impl ExecutionResources {
    pub fn new(threads: usize) -> Result<Self, &'static str> {
        if threads == 0 {
            return Err("thread count must be positive");
        }
        Ok(Self {
            pcs: crate::pcs::PcsConfig::default(),
            pool: Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|_| "thread pool")?,
            ),
        })
    }
    pub fn with_pcs_config(mut self, config: crate::pcs::PcsConfig) -> Result<Self, &'static str> {
        self.pcs = config.validate()?;
        Ok(self)
    }
    pub fn pcs_config(&self) -> crate::pcs::PcsConfig {
        self.pcs
    }
    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }
    pub fn pool(&self) -> ExecutionPool {
        self.pool.clone()
    }
}

/// Shared serial resources for legacy standalone entry points. Applications can
/// explicitly replace these with the execution configuration for their run.
pub fn serial_backend(
    mut backend: zkie_core::pcs::whir::Backend,
) -> Result<zkie_core::pcs::whir::Backend, &'static str> {
    static RESOURCES: std::sync::OnceLock<Result<ExecutionResources, &'static str>> =
        std::sync::OnceLock::new();
    let resources = RESOURCES
        .get_or_init(|| ExecutionResources::new(1))
        .as_ref()
        .map_err(|e| *e)?;
    backend.set_execution_pool(resources.pool());
    Ok(backend)
}

//! Generic execution resource lifecycle, independent of numeric precision.
use std::sync::Arc;
type ExecutionPool = Arc<rayon::ThreadPool>;

#[derive(Clone)]
pub struct ExecutionResources {
    pool: ExecutionPool,
}
impl ExecutionResources {
    pub fn new(threads: usize) -> Result<Self, &'static str> {
        if threads == 0 {
            return Err("thread count must be positive");
        }
        Ok(Self {
            pool: Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|_| "thread pool")?,
            ),
        })
    }
    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }
    pub fn pool(&self) -> ExecutionPool {
        self.pool.clone()
    }
}

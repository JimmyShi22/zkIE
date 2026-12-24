//! Node execution timing.
/// Generic per-node wall-clock observation. The execution strategy controls
/// whether observations are recorded; timings do not change graph semantics.
#[derive(Clone, Debug)]
pub struct NodeTiming {
    pub phase: &'static str,
    pub node: u64,
    pub nanos: u128,
}

/// Measure one caller-owned operation without interpreting its result.
pub fn measure_node<T>(
    phase: &'static str,
    node: u64,
    operation: impl FnOnce() -> T,
) -> (T, NodeTiming) {
    let started = std::time::Instant::now();
    let result = operation();
    (
        result,
        NodeTiming {
            phase,
            node,
            nanos: started.elapsed().as_nanos(),
        },
    )
}

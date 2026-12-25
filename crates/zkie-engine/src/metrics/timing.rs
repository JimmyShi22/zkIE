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

/// Snapshot inclusive PCS commit, prover-opening and verifier-opening metrics.
pub fn pcs_counters() -> [(u64, u64); 3] {
    let snapshot = zkie_core::metrics::snapshot();
    let mut out = [(0, 0); 3];
    for (i, name) in ["pcs_commit", "pcs_open", "pcs_verify_open"]
        .iter()
        .enumerate()
    {
        if let Some((_, count, nanos)) = snapshot.iter().find(|(key, _, _)| key == name) {
            out[i] = (*count, *nanos);
        }
    }
    out
}
/// Counter deltas are meaningful when the measured phases do not overlap.
pub fn pcs_delta(before: [(u64, u64); 3], after: [(u64, u64); 3]) -> [(u64, u64); 3] {
    std::array::from_fn(|i| {
        (
            after[i].0.saturating_sub(before[i].0),
            after[i].1.saturating_sub(before[i].1),
        )
    })
}

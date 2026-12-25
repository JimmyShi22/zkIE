//! Optional process-local inclusive protocol measurements.
//! Counts and durations overlap when protocols call other protocols.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
const N: usize = 35;
static ENABLED: AtomicBool = AtomicBool::new(false);
static COUNT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static NANOS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
#[derive(Clone, Copy)]
pub enum Event {
    Commit,
    Open,
    VerifyOpen,
    RangeProve,
    RangeVerify,
    AffineProve,
    AffineVerify,
    ProductProve,
    ProductVerify,
    MergeProve,
    MergeVerify,
    FloorProve,
    FloorVerify,
    DivisorProve,
    DivisorVerify,
    MulProve,
    MulVerify,
    LinearSumcheckProve,
    LinearSumcheckVerify,
    ProductSumcheckProve,
    ProductSumcheckVerify,
    RangeBitMergeProve,
    RangeBitMergeVerify,
    EqualityBasis,
    RangeTensor,
    RangeWeights,
    RangeReconstruction,
    RangeBoolean,
    LookupQueryCommit,
    LookupTableCommit,
    LookupMultiplicityCommit,
    LookupQueryOpen,
    LookupTableOpen,
    LookupQueryVerifyOpen,
    LookupTableVerifyOpen,
}
const NAMES: [&str; N] = [
    "pcs_commit",
    "pcs_open",
    "pcs_verify_open",
    "range_prove",
    "range_verify",
    "affine_prove",
    "affine_verify",
    "product_prove",
    "product_verify",
    "merge_prove",
    "merge_verify",
    "floor_prove",
    "floor_verify",
    "constant_divisor_prove",
    "constant_divisor_verify",
    "mul_reduction_prove",
    "mul_reduction_verify",
    "linear_sumcheck_prove",
    "linear_sumcheck_verify",
    "product_sumcheck_prove",
    "product_sumcheck_verify",
    "range_bit_merge_prove",
    "range_bit_merge_verify",
    "equality_basis",
    "range_tensor",
    "range_weights",
    "range_reconstruction",
    "range_boolean",
    "lookup_query_inverse_commit",
    "lookup_table_inverse_commit",
    "lookup_multiplicity_commit",
    "lookup_query_open",
    "lookup_table_open",
    "lookup_query_verify_open",
    "lookup_table_verify_open",
];
pub struct Guard {
    event: Event,
    start: Option<Instant>,
}
impl Guard {
    pub fn new(event: Event) -> Self {
        Self {
            event,
            start: ENABLED.load(Ordering::Relaxed).then(Instant::now),
        }
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(t) = self.start {
            let i = self.event as usize;
            COUNT[i].fetch_add(1, Ordering::Relaxed);
            NANOS[i].fetch_add(
                t.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
        }
    }
}
pub fn enable(on: bool) {
    ENABLED.store(on, Ordering::Relaxed)
}
pub fn reset() {
    for x in &COUNT {
        x.store(0, Ordering::Relaxed)
    }
    for x in &NANOS {
        x.store(0, Ordering::Relaxed)
    }
}
pub fn snapshot() -> Vec<(&'static str, u64, u64)> {
    (0..N)
        .map(|i| {
            (
                NAMES[i],
                COUNT[i].load(Ordering::Relaxed),
                NANOS[i].load(Ordering::Relaxed),
            )
        })
        .collect()
}

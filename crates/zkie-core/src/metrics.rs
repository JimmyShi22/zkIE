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
    for array in [
        &DOMAIN_COMMIT_COUNT,
        &DOMAIN_COMMIT_NANOS,
        &DOMAIN_OPEN_COUNT,
        &DOMAIN_OPEN_NANOS,
        &DOMAIN_VERIFY_COUNT,
        &DOMAIN_VERIFY_NANOS,
    ] {
        for x in array {
            x.store(0, Ordering::Relaxed);
        }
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

const DOMAINS: usize = 64;
static DOMAIN_COMMIT_COUNT: [AtomicU64; DOMAINS] = [const { AtomicU64::new(0) }; DOMAINS];
static DOMAIN_COMMIT_NANOS: [AtomicU64; DOMAINS] = [const { AtomicU64::new(0) }; DOMAINS];
static DOMAIN_OPEN_COUNT: [AtomicU64; DOMAINS] = [const { AtomicU64::new(0) }; DOMAINS];
static DOMAIN_OPEN_NANOS: [AtomicU64; DOMAINS] = [const { AtomicU64::new(0) }; DOMAINS];
static DOMAIN_VERIFY_COUNT: [AtomicU64; DOMAINS] = [const { AtomicU64::new(0) }; DOMAINS];
static DOMAIN_VERIFY_NANOS: [AtomicU64; DOMAINS] = [const { AtomicU64::new(0) }; DOMAINS];

#[derive(Clone, Copy)]
pub enum DomainEvent {
    Commit,
    Open,
    VerifyOpen,
}
pub struct DomainGuard {
    event: DomainEvent,
    variables: usize,
    start: Option<Instant>,
}
impl DomainGuard {
    pub fn new(event: DomainEvent, variables: usize) -> Self {
        Self {
            event,
            variables,
            start: ENABLED.load(Ordering::Relaxed).then(Instant::now),
        }
    }
}
impl Drop for DomainGuard {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            if self.variables >= DOMAINS {
                return;
            }
            let (count, nanos) = match self.event {
                DomainEvent::Commit => (&DOMAIN_COMMIT_COUNT, &DOMAIN_COMMIT_NANOS),
                DomainEvent::Open => (&DOMAIN_OPEN_COUNT, &DOMAIN_OPEN_NANOS),
                DomainEvent::VerifyOpen => (&DOMAIN_VERIFY_COUNT, &DOMAIN_VERIFY_NANOS),
            };
            count[self.variables].fetch_add(1, Ordering::Relaxed);
            nanos[self.variables].fetch_add(
                start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
        }
    }
}
/// Nonzero PCS observations by MLE variable count: commits, opens and
/// verification openings, each with inclusive count and nanoseconds.
pub fn domain_snapshot() -> Vec<(usize, u64, u64, u64, u64, u64, u64)> {
    (0..DOMAINS)
        .filter_map(|i| {
            let cc = DOMAIN_COMMIT_COUNT[i].load(Ordering::Relaxed);
            let oc = DOMAIN_OPEN_COUNT[i].load(Ordering::Relaxed);
            let vc = DOMAIN_VERIFY_COUNT[i].load(Ordering::Relaxed);
            (cc + oc + vc > 0).then(|| {
                (
                    i,
                    cc,
                    DOMAIN_COMMIT_NANOS[i].load(Ordering::Relaxed),
                    oc,
                    DOMAIN_OPEN_NANOS[i].load(Ordering::Relaxed),
                    vc,
                    DOMAIN_VERIFY_NANOS[i].load(Ordering::Relaxed),
                )
            })
        })
        .collect()
}

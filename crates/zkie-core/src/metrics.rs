//! Optional process-local inclusive protocol measurements.
//! Counts and durations overlap when protocols call other protocols.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;
thread_local! { static SCOPE: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) }; }
static SCOPED: LazyLock<Mutex<BTreeMap<(String, usize), (u64, u64)>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));
/// Optional, nested attribution for process-local metrics; no proof semantics.
pub struct Scope {
    active: bool,
}
impl Scope {
    pub fn new(name: &'static str) -> Self {
        let active = ENABLED.load(Ordering::Relaxed);
        if active {
            SCOPE.with(|s| s.borrow_mut().push(name));
        }
        Self { active }
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        if self.active {
            SCOPE.with(|s| {
                s.borrow_mut().pop();
            });
        }
    }
}
pub fn scope_path() -> String {
    SCOPE.with(|s| {
        let s = s.borrow();
        if s.is_empty() {
            "unscoped".to_owned()
        } else {
            s.join("/")
        }
    })
}
fn event_scope(event: Event) -> Option<&'static str> {
    match event {
        Event::RangeProve | Event::RangeVerify => Some("range"),
        Event::AffineProve | Event::AffineVerify => Some("affine"),
        Event::ProductProve | Event::ProductVerify => Some("product"),
        Event::MergeProve | Event::MergeVerify => Some("merge"),
        Event::FloorProve | Event::FloorVerify => Some("floor"),
        Event::DivisorProve | Event::DivisorVerify => Some("constant-divisor"),
        Event::LookupQueryCommit | Event::LookupQueryOpen | Event::LookupQueryVerifyOpen => {
            Some("query")
        }
        Event::LookupTableCommit | Event::LookupTableOpen | Event::LookupTableVerifyOpen => {
            Some("table")
        }
        Event::LookupMultiplicityCommit => Some("multiplicity"),
        _ => None,
    }
}
/// Each event occurs in exactly one deepest scope; parent timings remain inclusive.
pub fn scoped_snapshot() -> Vec<(String, &'static str, u64, u64)> {
    SCOPED
        .lock()
        .expect("metrics scope")
        .iter()
        .map(|((scope, i), (count, nanos))| (scope.clone(), NAMES[*i], *count, *nanos))
        .collect()
}

const N: usize = 45;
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
    RelationProve,
    RelationVerify,
    ProverDataClone,
    EvaluationCopy,
    FractionTreeProve,
    FractionTreeVerify,
    FractionLayerProve,
    FractionLayerVerify,
    PowGrind,
    PowGrindNonzero,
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
    "relation_prove",
    "relation_verify",
    "pcs_prover_data_clone",
    "pcs_evaluation_copy",
    "fraction_tree_prove",
    "fraction_tree_verify",
    "fraction_layer_sumcheck_prove",
    "fraction_layer_sumcheck_verify",
    "pow_grind",
    "pow_grind_nonzero",
];
pub struct Guard {
    event: Event,
    start: Option<Instant>,
    path: Option<String>,
    _scope: Option<Scope>,
}
impl Guard {
    pub fn new(event: Event) -> Self {
        let enabled = ENABLED.load(Ordering::Relaxed);
        let scope = event_scope(event).map(Scope::new);
        Self {
            event,
            start: enabled.then(Instant::now),
            path: enabled.then(scope_path),
            _scope: scope,
        }
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(t) = self.start {
            let i = self.event as usize;
            COUNT[i].fetch_add(1, Ordering::Relaxed);
            let nanos = t.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            NANOS[i].fetch_add(nanos, Ordering::Relaxed);
            if let Some(path) = &self.path {
                let mut scoped = SCOPED.lock().expect("metrics scope");
                let entry = scoped.entry((path.clone(), i)).or_insert((0, 0));
                entry.0 += 1;
                entry.1 = entry.1.saturating_add(nanos);
            }
        }
    }
}
pub fn enable(on: bool) {
    ENABLED.store(on, Ordering::Relaxed)
}
pub fn reset() {
    SCOPED.lock().expect("metrics scope").clear();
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

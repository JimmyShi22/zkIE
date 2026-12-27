//! Opt-in test/measurement counters; no claim mutation or production policy.
use super::C;
use std::cell::RefCell;
#[derive(Default, Clone, Debug)]
pub struct Counts {
    pub groups: usize,
    pub claims: usize,
    pub duplicate_points: usize,
    pub conflicting_values: usize,
}
thread_local! {static COUNTS:RefCell<Option<Counts>>=const {RefCell::new(None)};}
pub fn start() {
    COUNTS.with(|c| *c.borrow_mut() = Some(Counts::default()));
}
pub fn finish() -> Counts {
    COUNTS.with(|c| c.borrow_mut().take().unwrap_or_default())
}
pub(super) fn record(claims: &[C]) {
    COUNTS.with(|c| {
        if let Some(n) = c.borrow_mut().as_mut() {
            n.groups += 1;
            n.claims += claims.len();
            for (i, x) in claims.iter().enumerate() {
                if let Some(y) = claims[..i].iter().find(|y| y.point == x.point) {
                    n.duplicate_points += 1;
                    if y.value != x.value {
                        n.conflicting_values += 1;
                    }
                }
            }
        }
    });
}

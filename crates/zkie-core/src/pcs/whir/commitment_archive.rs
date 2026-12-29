//! Explicit transport scope for exact Manifest View references. No logical
//! polynomial registration or verification decision is made by this codec.
use super::{batch, Commitment, RawCommitment};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cell::RefCell;
thread_local! { static VIEWS: RefCell<Option<Vec<Vec<Commitment>>>> = const { RefCell::new(None) }; }
struct Restore(Option<Vec<Vec<Commitment>>>);
impl Drop for Restore {
    fn drop(&mut self) {
        VIEWS.with(|v| {
            v.replace(self.0.take());
        });
    }
}
pub fn scoped<R>(f: impl FnOnce() -> R) -> R {
    let _restore = Restore(VIEWS.with(|v| v.replace(Some(Vec::new()))));
    f()
}
pub fn canonical<R>(f: impl FnOnce() -> R) -> R {
    let _restore = Restore(VIEWS.with(|v| v.replace(None)));
    f()
}
pub fn register(roots: &[batch::Root]) -> Result<(), &'static str> {
    if !VIEWS.with(|v| v.borrow().is_some()) {
        return Ok(());
    }
    let groups = roots
        .iter()
        .map(|r| {
            (0..r.shapes().len())
                .map(|i| r.view(i).map_err(|_| "manifest view reference"))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    VIEWS.with(|v| {
        v.replace(Some(groups));
    });
    Ok(())
}
#[derive(Serialize, Deserialize)]
enum Wire {
    Full(RawCommitment, Option<batch::View>),
    View { group: u32, table: u32 },
}
impl Serialize for Commitment {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let found = VIEWS.with(|v| {
            v.borrow().as_ref().map(|groups| {
                groups
                    .iter()
                    .enumerate()
                    .find_map(|(g, t)| t.iter().position(|v| v == self).map(|i| (g, i)))
            })
        });
        #[cfg(feature = "research-test-hooks")]
        COUNTS.with(|v| {
            if let Some(c) = v.borrow_mut().as_mut() {
                match &found {
                    Some(Some(_)) => c.view_references += 1,
                    Some(None) => c.full_commitments += 1,
                    None => {}
                }
            }
        });
        match found {
            None => (&self.0, &self.1).serialize(s),
            Some(Some((g, i))) => Wire::View {
                group: u32::try_from(g).map_err(serde::ser::Error::custom)?,
                table: u32::try_from(i).map_err(serde::ser::Error::custom)?,
            }
            .serialize(s),
            Some(None) => Wire::Full(self.0.clone(), self.1.clone()).serialize(s),
        }
    }
}
impl<'de> Deserialize<'de> for Commitment {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        if !VIEWS.with(|v| v.borrow().is_some()) {
            let (root, view) = <(RawCommitment, Option<batch::View>)>::deserialize(d)?;
            return Ok(Self(root, view));
        }
        match Wire::deserialize(d)? {
            Wire::Full(root, view) => Ok(Self(root, view)),
            Wire::View { group, table } => VIEWS
                .with(|v| {
                    v.borrow()
                        .as_ref()
                        .and_then(|groups| groups.get(group as usize))
                        .and_then(|t| t.get(table as usize))
                        .cloned()
                })
                .ok_or_else(|| serde::de::Error::custom("invalid manifest commitment reference")),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_or_forward_view_is_rejected() {
        let bytes = bincode::serialize(&Wire::View { group: 0, table: 0 }).unwrap();
        scoped(|| assert!(bincode::deserialize::<Commitment>(&bytes).is_err()));
        assert!(VIEWS.with(|v| v.borrow().is_none()));
    }
}

#[cfg(feature = "research-test-hooks")]
#[derive(Default, serde::Serialize)]
pub struct Counts {
    pub full_commitments: u64,
    pub view_references: u64,
}
#[cfg(feature = "research-test-hooks")]
thread_local! {static COUNTS: RefCell<Option<Counts>> = const {RefCell::new(None)};}
#[cfg(feature = "research-test-hooks")]
pub fn research_counts<R>(f: impl FnOnce() -> R) -> (R, Counts) {
    struct RestoreCounts(Option<Counts>);
    impl Drop for RestoreCounts {
        fn drop(&mut self) {
            COUNTS.with(|v| {
                v.replace(self.0.take());
            });
        }
    }
    let _restore = RestoreCounts(COUNTS.with(|v| v.replace(Some(Counts::default()))));
    let result = f();
    let counts = COUNTS.with(|v| v.replace(None).unwrap());
    (result, counts)
}

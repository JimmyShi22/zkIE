//! Immutable layout ownership and explicitly scoped proof-archive references.
//! Outside an archive scope the encoding is exactly the historical Vec<Shape>.
use super::batch::Shape;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{cell::RefCell, ops::Deref, sync::Arc};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedLayout(Arc<Vec<Shape>>);
impl From<Vec<Shape>> for SharedLayout {
    fn from(value: Vec<Shape>) -> Self {
        Self(Arc::new(value))
    }
}
impl Deref for SharedLayout {
    type Target = Vec<Shape>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl<'a> IntoIterator for &'a SharedLayout {
    type Item = &'a Shape;
    type IntoIter = std::slice::Iter<'a, Shape>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
#[derive(Default, Clone)]
struct State {
    layouts: Vec<SharedLayout>,
    reading: bool,
    used: Vec<bool>,
}
thread_local! { static ARCHIVE: RefCell<Option<State>> = const { RefCell::new(None) }; }
struct Restore(Option<State>);
impl Drop for Restore {
    fn drop(&mut self) {
        ARCHIVE.with(|s| {
            s.replace(self.0.take());
        });
    }
}
/// Canonical encoding is also used for transcript messages and physical keys.
pub fn canonical<R>(f: impl FnOnce() -> R) -> R {
    let _restore = Restore(ARCHIVE.with(|s| s.replace(None)));
    super::commitment_archive::canonical(f)
}
pub fn active() -> bool {
    ARCHIVE.with(|s| s.borrow().is_some())
}
impl Serialize for SharedLayout {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let index = ARCHIVE
            .with(|s| {
                let mut state = s.borrow_mut();
                let Some(state) = state.as_mut() else {
                    return Ok(None);
                };
                let index = match state.layouts.iter().position(|v| v == self) {
                    Some(i) => i,
                    None if !state.reading => {
                        state.layouts.push(self.clone());
                        state.layouts.len() - 1
                    }
                    None => return Err("layout absent from archive"),
                };
                u32::try_from(index)
                    .map(Some)
                    .map_err(|_| "layout index overflow")
            })
            .map_err(serde::ser::Error::custom)?;
        match index {
            Some(i) => i.serialize(serializer),
            None => self.0.as_ref().serialize(serializer),
        }
    }
}
impl<'de> Deserialize<'de> for SharedLayout {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if !active() {
            return Vec::<Shape>::deserialize(deserializer).map(Self::from);
        }
        let index = u32::deserialize(deserializer)? as usize;
        ARCHIVE
            .with(|s| {
                let mut state = s.borrow_mut();
                let state = state.as_mut().ok_or("missing layout dictionary")?;
                let value = state
                    .layouts
                    .get(index)
                    .ok_or("invalid layout reference")?
                    .clone();
                if !state.reading {
                    return Err("layout decode in encoding scope");
                }
                state.used[index] = true;
                Ok(value)
            })
            .map_err(serde::de::Error::custom)
    }
}
/// One pass only: serde size-preflight would mutate dictionary traversal twice.
pub fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, &'static str> {
    if active() {
        return Err("nested layout archive");
    }
    let (body, layouts) = collect(|| {
        let mut body = Vec::new();
        bincode::serialize_into(&mut body, value).map_err(|_| "layout body encoding")?;
        Ok(body)
    })?;
    bincode::serialize(&(layouts, body)).map_err(|_| "layout archive encoding")
}
/// Scoped traversal shared by serialization and exact wire-byte accounting.
pub fn collect<R>(
    f: impl FnOnce() -> Result<R, &'static str>,
) -> Result<(R, Vec<Vec<Shape>>), &'static str> {
    if active() {
        return Err("nested layout archive");
    }
    let _restore = Restore(ARCHIVE.with(|s| s.replace(Some(State::default()))));
    let result = f()?;
    let layouts = ARCHIVE.with(|s| {
        s.borrow()
            .as_ref()
            .unwrap()
            .layouts
            .iter()
            .map(|v| v.to_vec())
            .collect()
    });
    Ok((result, layouts))
}
/// Inspect nested archive bytes without changing the surrounding traversal.
pub fn read_current<R>(f: impl FnOnce() -> R) -> R {
    let mut state = ARCHIVE.with(|s| s.borrow().clone()).expect("archive scope");
    state.reading = true;
    state.used = vec![false; state.layouts.len()];
    let _restore = Restore(ARCHIVE.with(|s| s.replace(Some(state))));
    f()
}
pub fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, &'static str> {
    use bincode::Options;
    if active() {
        return Err("nested layout archive");
    }
    let (layouts, body): (Vec<Vec<Shape>>, Vec<u8>) = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(8 * 1024 * 1024 * 1024)
        .reject_trailing_bytes()
        .deserialize(bytes)
        .map_err(|_| "layout archive decoding")?;
    let mut shared = Vec::new();
    for layout in layouts {
        super::batch::variables(&layout).map_err(|_| "invalid archive layout")?;
        let layout = SharedLayout::from(layout);
        if shared.contains(&layout) {
            return Err("duplicate archive layout");
        }
        shared.push(layout);
    }
    let used = vec![false; shared.len()];
    let _restore = Restore(ARCHIVE.with(|s| {
        s.replace(Some(State {
            layouts: shared,
            reading: true,
            used,
        }))
    }));
    let value = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(8 * 1024 * 1024 * 1024)
        .reject_trailing_bytes()
        .deserialize(&body)
        .map_err(|_| "layout body decoding")?;
    if ARCHIVE.with(|s| s.borrow().as_ref().unwrap().used.iter().any(|v| !v)) {
        return Err("unused archive layout");
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn layout() -> SharedLayout {
        vec![
            Shape {
                variables: 10,
                columns: 1
            };
            8
        ]
        .into()
    }
    #[test]
    fn canonical_bytes_and_shared_ownership() {
        let a = layout();
        let b = a.clone();
        assert!(Arc::ptr_eq(&a.0, &b.0));
        assert_eq!(
            bincode::serialize(&a).unwrap(),
            bincode::serialize(a.0.as_ref()).unwrap()
        );
        let old = bincode::serialize(&a).unwrap();
        let decoded: SharedLayout = bincode::deserialize(&old).unwrap();
        assert_eq!(a, decoded);
    }
    #[test]
    fn dictionary_roundtrip_and_scope_restore() {
        let values = vec![layout(); 10];
        let old = bincode::serialize(&values).unwrap();
        let bytes = encode(&values).unwrap();
        let decoded: Vec<SharedLayout> = decode(&bytes).unwrap();
        assert_eq!(values, decoded);
        assert!(Arc::ptr_eq(&decoded[0].0, &decoded[9].0));
        assert!(bytes.len() < old.len());
        assert_eq!(bincode::serialize(&decoded).unwrap(), old);
        assert!(decode::<Vec<SharedLayout>>(&old).is_err());
        assert!(!active());
    }
    #[test]
    fn invalid_reference_duplicate_unused_and_trailing_rejected() {
        let shapes = layout().to_vec();
        for (table, ids) in [
            (vec![shapes.clone()], vec![1u32]),
            (vec![shapes.clone(), shapes.clone()], vec![0u32, 1]),
            (vec![shapes.clone()], Vec::new()),
            (vec![Vec::new()], vec![0u32]),
        ] {
            let bad = bincode::serialize(&(table, bincode::serialize(&ids).unwrap())).unwrap();
            assert!(decode::<Vec<SharedLayout>>(&bad).is_err());
            assert!(!active());
        }
        let mut bytes = encode(&vec![layout()]).unwrap();
        bytes.push(0);
        assert!(decode::<Vec<SharedLayout>>(&bytes).is_err());
    }
}

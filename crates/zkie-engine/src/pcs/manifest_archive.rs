//! Transport-only manifest dictionary. Canonical serde (including transcript
//! messages) remains unchanged outside an explicit archive scope.
use super::{GroupRoot, ManifestGroup, PolynomialId, Representation};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::cell::Cell;
use zkie_core::pcs::whir::batch::{Root, Shape};

thread_local! { static ACTIVE: Cell<bool> = const { Cell::new(false) }; }
struct Restore(bool);
impl Drop for Restore {
    fn drop(&mut self) {
        ACTIVE.with(|v| v.set(self.0));
    }
}
pub fn scoped<R>(f: impl FnOnce() -> R) -> R {
    let _restore = Restore(ACTIVE.with(|v| v.replace(true)));
    f()
}
pub fn canonical<R>(f: impl FnOnce() -> R) -> R {
    let _restore = Restore(ACTIVE.with(|v| v.replace(false)));
    f()
}

#[derive(Serialize, Deserialize)]
struct Wire {
    blobs: Vec<Blob>,
    groups: Vec<Group>,
}
// Lossless shared-prefix coding applies only to byte strings in this dictionary.
#[derive(Serialize, Deserialize)]
struct Blob {
    base: u32,
    prefix: u32,
    suffix: Vec<u8>,
}
fn compress(blobs: &[Vec<u8>]) -> Result<Vec<Blob>, &'static str> {
    blobs
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let (base, prefix) = blobs[..i]
                .iter()
                .enumerate()
                .map(|(j, p)| (j, p.iter().zip(b).take_while(|(a, b)| a == b).count()))
                .max_by_key(|&(j, n)| (n, std::cmp::Reverse(j)))
                .unwrap_or((0, 0));
            Ok(Blob {
                base: if prefix == 0 {
                    0
                } else {
                    u32::try_from(base).map_err(|_| "manifest prefix base")?
                },
                prefix: u32::try_from(prefix).map_err(|_| "manifest prefix size")?,
                suffix: b[prefix..].to_vec(),
            })
        })
        .collect()
}
fn expand(blobs: Vec<Blob>) -> Result<Vec<Vec<u8>>, &'static str> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut total = 0usize;
    for b in blobs {
        let prefix = if b.prefix == 0 {
            if b.base != 0 {
                return Err("noncanonical empty manifest prefix");
            }
            &[][..]
        } else {
            out.get(b.base as usize)
                .ok_or("invalid manifest prefix reference")?
                .get(..b.prefix as usize)
                .ok_or("invalid manifest prefix length")?
        };
        let len = prefix
            .len()
            .checked_add(b.suffix.len())
            .ok_or("manifest expansion size")?;
        total = total.checked_add(len).ok_or("manifest expansion size")?;
        if total > 8 * 1024 * 1024 * 1024usize {
            return Err("manifest expansion limit");
        }
        let mut value = Vec::with_capacity(len);
        value.extend_from_slice(prefix);
        value.extend(b.suffix);
        out.push(value);
    }
    Ok(out)
}
#[derive(Serialize, Deserialize)]
struct Group {
    backend: u32,
    event: Event,
    members: Vec<Member>,
    root: Root,
}
#[derive(Serialize, Deserialize)]
enum Event {
    Derived,
    Explicit(u32),
}
#[derive(Serialize, Deserialize)]
struct Member {
    namespace: u32,
    owner: Owner,
    slot: u32,
    part: u32,
    representation: Repr,
}
#[derive(Serialize, Deserialize)]
enum Owner {
    Digest([u8; 32]),
    Text(u32),
}
#[derive(Serialize, Deserialize)]
enum Repr {
    /// The original tuple encoding is restored exactly, including its lengths.
    Native {
        source: u32,
        backend: u32,
    },
    Opaque {
        variables: usize,
        frozen: u32,
    },
}
#[derive(Default)]
struct Pool(Vec<Vec<u8>>);
impl Pool {
    fn put(&mut self, b: &[u8]) -> Result<u32, &'static str> {
        let i = match self.0.iter().position(|v| v == b) {
            Some(i) => i,
            None => {
                self.0.push(b.to_vec());
                self.0.len() - 1
            }
        };
        u32::try_from(i).map_err(|_| "manifest dictionary capacity")
    }
}
fn event(key: &[u8], ids: &[PolynomialId]) -> Result<String, &'static str> {
    Ok(format!(
        "global-ready/{:x}",
        Sha256::digest(bincode::serialize(&(key, ids)).map_err(|_| "manifest event encoding")?)
    ))
}
fn digest(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64
        || !s
            .bytes()
            .all(|v| v.is_ascii_digit() || (b'a'..=b'f').contains(&v))
    {
        return None;
    }
    let mut out = [0; 32];
    for (i, v) in out.iter_mut().enumerate() {
        *v = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}
impl Wire {
    fn pack(groups: &[ManifestGroup]) -> Result<Self, &'static str> {
        use bincode::Options;
        let mut pool = Pool::default();
        let mut result = Vec::new();
        for g in groups {
            let ids: Vec<_> = g.group.members.iter().map(|v| v.0.clone()).collect();
            let e = if g.group.event == event(&g.backend_key, &ids)? {
                Event::Derived
            } else {
                Event::Explicit(pool.put(g.group.event.as_bytes())?)
            };
            let backend = pool.put(&g.backend_key)?;
            let mut members = Vec::new();
            for (index, (id, r)) in g.group.members.iter().enumerate() {
                let parsed: Result<(Vec<u8>, Vec<u8>, Shape), _> = bincode::DefaultOptions::new()
                    .with_fixint_encoding()
                    .reject_trailing_bytes()
                    .deserialize(&r.frozen);
                let representation = match parsed {
                    Ok((source, key, shape))
                        if g.group.root.shapes().get(index) == Some(&shape)
                            && r.variables == shape.variables
                            && bincode::serialize(&(&source, &key, &shape)).ok().as_deref()
                                == Some(r.frozen.as_slice()) =>
                    {
                        Repr::Native {
                            source: pool.put(&source)?,
                            backend: pool.put(&key)?,
                        }
                    }
                    _ => Repr::Opaque {
                        variables: r.variables,
                        frozen: pool.put(&r.frozen)?,
                    },
                };
                let owner = match digest(&id.owner) {
                    Some(d) => Owner::Digest(d),
                    None => Owner::Text(pool.put(id.owner.as_bytes())?),
                };
                members.push(Member {
                    namespace: pool.put(&id.namespace)?,
                    owner,
                    slot: pool.put(id.slot.as_bytes())?,
                    part: id.part,
                    representation,
                });
            }
            result.push(Group {
                backend,
                event: e,
                members,
                root: g.group.root.clone(),
            });
        }
        Ok(Self {
            blobs: compress(&pool.0)?,
            groups: result,
        })
    }
    fn unpack(self) -> Result<Vec<ManifestGroup>, &'static str> {
        let blobs = expand(self.blobs)?;
        let mut unique = std::collections::BTreeSet::new();
        for b in &blobs {
            if !unique.insert(b) {
                return Err("duplicate manifest dictionary entry");
            }
        }
        let mut used = vec![false; blobs.len()];
        let mut get = |i: u32| -> Result<&[u8], &'static str> {
            let i = i as usize;
            let b = blobs.get(i).ok_or("invalid manifest reference")?;
            used[i] = true;
            Ok(b)
        };
        let mut out = Vec::new();
        for g in self.groups {
            let key = get(g.backend)?.to_vec();
            let mut members = Vec::new();
            for (index, m) in g.members.into_iter().enumerate() {
                let owner = match m.owner {
                    Owner::Digest(d) => d.iter().map(|b| format!("{b:02x}")).collect(),
                    Owner::Text(i) => std::str::from_utf8(get(i)?)
                        .map_err(|_| "manifest owner UTF8")?
                        .to_owned(),
                };
                let id = PolynomialId {
                    namespace: get(m.namespace)?.to_vec(),
                    owner,
                    slot: std::str::from_utf8(get(m.slot)?)
                        .map_err(|_| "manifest slot UTF8")?
                        .to_owned(),
                    part: m.part,
                };
                let r = match m.representation {
                    Repr::Native { source, backend } => {
                        let shape = g
                            .root
                            .shapes()
                            .get(index)
                            .ok_or("manifest native shape reference")?;
                        Representation {
                            variables: shape.variables,
                            frozen: bincode::serialize(&(get(source)?, get(backend)?, shape))
                                .map_err(|_| "manifest representation encoding")?,
                        }
                    }
                    Repr::Opaque { variables, frozen } => Representation {
                        variables,
                        frozen: get(frozen)?.to_vec(),
                    },
                };
                members.push((id, r));
            }
            let e = match g.event {
                Event::Derived => event(
                    &key,
                    &members.iter().map(|v| v.0.clone()).collect::<Vec<_>>(),
                )?,
                Event::Explicit(i) => std::str::from_utf8(get(i)?)
                    .map_err(|_| "manifest event UTF8")?
                    .to_owned(),
            };
            out.push(ManifestGroup {
                backend_key: key,
                group: GroupRoot {
                    event: e,
                    members,
                    root: g.root,
                },
            });
        }
        if used.contains(&false) {
            return Err("unused manifest dictionary entry");
        }
        Ok(out)
    }
}
pub fn serialize<S: Serializer>(groups: &[ManifestGroup], s: S) -> Result<S::Ok, S::Error> {
    if !ACTIVE.with(Cell::get) {
        return groups.serialize(s);
    }
    let result = Wire::pack(groups)
        .map_err(serde::ser::Error::custom)?
        .serialize(s)?;
    zkie_core::pcs::whir::commitment_archive::register(
        &groups
            .iter()
            .map(|g| g.group.root.clone())
            .collect::<Vec<_>>(),
    )
    .map_err(serde::ser::Error::custom)?;
    Ok(result)
}
pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<ManifestGroup>, D::Error> {
    if !ACTIVE.with(Cell::get) {
        return Vec::deserialize(d);
    }
    let groups = Wire::deserialize(d)?
        .unpack()
        .map_err(serde::de::Error::custom)?;
    zkie_core::pcs::whir::commitment_archive::register(
        &groups
            .iter()
            .map(|g| g.group.root.clone())
            .collect::<Vec<_>>(),
    )
    .map_err(serde::de::Error::custom)?;
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn owner_encoding_preserves_exact_text() {
        assert_eq!(digest(&"ab".repeat(32)), Some([0xab; 32]));
        for s in [
            "AB".repeat(32),
            "g0".repeat(32),
            "a".repeat(63),
            "é".repeat(32),
        ] {
            assert!(digest(&s).is_none());
        }
    }
    #[test]
    fn dictionary_rejects_unused_and_duplicate() {
        assert!(Wire {
            blobs: compress(&[vec![1]]).unwrap(),
            groups: vec![]
        }
        .unpack()
        .is_err());
        assert!(Wire {
            blobs: compress(&[vec![1], vec![1]]).unwrap(),
            groups: vec![]
        }
        .unpack()
        .is_err());
        assert!(Wire {
            blobs: vec![],
            groups: vec![]
        }
        .unpack()
        .unwrap()
        .is_empty());
    }
    #[test]
    fn archive_scope_restores_after_unwind() {
        assert!(!ACTIVE.with(Cell::get));
        let _ = std::panic::catch_unwind(|| {
            scoped(|| {
                canonical(|| assert!(!ACTIVE.with(Cell::get)));
                panic!("test")
            })
        });
        assert!(!ACTIVE.with(Cell::get));
    }
}

/// Apply the same field adapter during independent wire-size accounting.
pub struct Encoded<'a>(pub &'a [ManifestGroup]);
impl Serialize for Encoded<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        serialize(self.0, s)
    }
}

#[cfg(feature = "research-benchmarks")]
pub fn research_field_sizes(
    groups: &[ManifestGroup],
) -> Result<std::collections::BTreeMap<&'static str, u64>, &'static str> {
    let w = Wire::pack(groups)?;
    let mut fields = std::collections::BTreeMap::new();
    fields.insert("dictionary_length", 8);
    fields.insert("dictionary_prefix_and_lengths", w.blobs.len() as u64 * 16);
    fields.insert(
        "dictionary_suffix_bytes",
        w.blobs.iter().map(|b| b.suffix.len() as u64).sum(),
    );
    fields.insert("groups_length", 8);
    for g in &w.groups {
        for (name, n) in [
            ("backend_references", 4),
            ("events", bincode::serialized_size(&g.event).unwrap()),
            ("members_length", 8),
            (
                "roots",
                zkie_core::serialization_audit::measure(&g.root, None)
                    .unwrap()
                    .total(),
            ),
        ] {
            *fields.entry(name).or_default() += n;
        }
        for m in &g.members {
            for (name, n) in [
                ("namespace_references", 4),
                ("owners", bincode::serialized_size(&m.owner).unwrap()),
                ("slot_references", 4),
                ("parts", 4),
                (
                    "representations",
                    bincode::serialized_size(&m.representation).unwrap(),
                ),
            ] {
                *fields.entry(name).or_default() += n;
            }
        }
    }
    if fields.values().sum::<u64>()
        != zkie_core::serialization_audit::measure(&w, None)
            .map_err(|_| "manifest accounting")?
            .total()
    {
        return Err("manifest field accounting");
    }
    Ok(fields)
}

#[cfg(test)]
mod codec_tests {
    use super::*;
    use zkie_core::pcs::whir::{batch::BatchBackend, Backend, Parameters, Scalar};
    pub(super) fn fixture() -> Vec<ManifestGroup> {
        let mut base = Backend::new(Parameters {
            version: 1,
            num_variables: 7,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        base.set_execution_pool(
            crate::execution::resources::ExecutionResources::new(1)
                .unwrap()
                .pool(),
        );
        let shape = Shape {
            variables: 7,
            columns: 1,
        };
        let backend = BatchBackend::new(&base, vec![shape.clone()]).unwrap();
        let (root, _) = backend
            .commit(
                vec![vec![Scalar::new(1); 128]],
                &mut backend.context(b"codec-only").unwrap(),
            )
            .unwrap();
        let key = base.configuration_key().unwrap();
        let id = PolynomialId {
            namespace: b"request binding".to_vec(),
            owner: "ab".repeat(32),
            slot: "bound-protocol-witness".into(),
            part: 0,
        };
        let r = Representation {
            variables: 7,
            frozen: bincode::serialize(&(b"source".as_slice(), &key, &shape)).unwrap(),
        };
        vec![ManifestGroup {
            backend_key: key.clone(),
            group: GroupRoot {
                event: event(&key, &[id.clone()]).unwrap(),
                members: vec![(id, r)],
                root,
            },
        }]
    }
    #[test]
    fn metadata_roundtrip_preserves_canonical_bytes_and_fallbacks() {
        let original = fixture();
        for mut groups in [original.clone(), original] {
            let canonical = bincode::serialize(&groups).unwrap();
            let w = Wire::pack(&groups).unwrap();
            let decoded = w.unpack().unwrap();
            assert_eq!(bincode::serialize(&decoded).unwrap(), canonical);
            groups[0].group.event = "custom event".into();
            groups[0].group.members[0].0.owner = "UPPER/or non-digest owner".into();
            groups[0].group.members[0].1.frozen = vec![1, 2, 3];
            let canonical = bincode::serialize(&groups).unwrap();
            let restored = Wire::pack(&groups).unwrap().unpack().unwrap();
            assert_eq!(bincode::serialize(&restored).unwrap(), canonical);
        }
    }
    #[test]
    fn malformed_references_and_shape_mapping_are_rejected() {
        let groups = fixture();
        let mut w = Wire::pack(&groups).unwrap();
        w.groups[0].members[0].namespace = u32::MAX;
        assert!(w.unpack().is_err());
        let mut w = Wire::pack(&groups).unwrap();
        w.groups[0].backend = u32::MAX;
        assert!(w.unpack().is_err());
        let mut w = Wire::pack(&groups).unwrap();
        w.groups[0].members[0].representation = Repr::Native {
            source: u32::MAX,
            backend: 0,
        };
        assert!(w.unpack().is_err());
        let mut w = Wire::pack(&groups).unwrap();
        let m = Wire::pack(&groups)
            .unwrap()
            .groups
            .remove(0)
            .members
            .remove(0);
        w.groups[0].members.push(m);
        assert!(w.unpack().is_err());
        let mut w = Wire::pack(&groups).unwrap();
        w.blobs[0].prefix = 1;
        assert!(w.unpack().is_err());
        let mut w = Wire::pack(&groups).unwrap();
        w.blobs[0].base = 1;
        assert!(w.unpack().is_err());
    }
    #[test]
    fn prefix_dictionary_is_lossless_and_rejects_forward_or_long_references() {
        let values = vec![
            b"shared-prefix/one".to_vec(),
            b"shared-prefix/two".to_vec(),
            vec![],
            vec![0, 255],
        ];
        assert_eq!(expand(compress(&values).unwrap()).unwrap(), values);
        assert!(expand(vec![Blob {
            base: 0,
            prefix: 1,
            suffix: vec![]
        }])
        .is_err());
        assert!(expand(vec![
            Blob {
                base: 0,
                prefix: 0,
                suffix: vec![1]
            },
            Blob {
                base: 0,
                prefix: 2,
                suffix: vec![]
            }
        ])
        .is_err());
    }
}

#[cfg(test)]
mod view_codec_tests {
    use super::*;
    #[derive(Serialize, Deserialize)]
    struct Envelope {
        #[serde(with = "super")]
        manifest: Vec<ManifestGroup>,
        views: Vec<zkie_core::pcs::whir::Commitment>,
    }
    #[test]
    fn exact_views_roundtrip_with_checked_archive_references() {
        let groups = super::codec_tests::fixture();
        let view = groups[0].group.root.view(0).unwrap();
        let proof = Envelope {
            manifest: groups,
            views: vec![view; 8],
        };
        let canonical = bincode::serialize(&proof).unwrap();
        let bytes = zkie_core::pcs::whir::commitment_archive::scoped(|| {
            scoped(|| zkie_core::pcs::whir::layout::encode(&proof))
        })
        .unwrap();
        let restored: Envelope = zkie_core::pcs::whir::commitment_archive::scoped(|| {
            scoped(|| zkie_core::pcs::whir::layout::decode(&bytes))
        })
        .unwrap();
        assert_eq!(bincode::serialize(&restored).unwrap(), canonical);
        let (layouts, mut body): (Vec<Vec<Shape>>, Vec<u8>) = bincode::deserialize(&bytes).unwrap();
        let n = body.len();
        body[n - 4..].copy_from_slice(&u32::MAX.to_le_bytes());
        let bad = bincode::serialize(&(layouts, body)).unwrap();
        assert!(
            zkie_core::pcs::whir::commitment_archive::scoped(|| scoped(|| {
                zkie_core::pcs::whir::layout::decode::<Envelope>(&bad)
            }))
            .is_err()
        );
        assert_eq!(bincode::serialize(&proof).unwrap(), canonical);
    }
}

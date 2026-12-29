//! Explicit forward-witness registration and deterministic cross-source sealing.
//! Callers use canonical instance/role identities, never a hash of tensor bytes.
use super::runtime::PcsEngine;
use super::{PolynomialId, Representation};
use sha2::{Digest, Sha256};
use std::sync::atomic::Ordering;
use zkie_core::pcs::whir::{
    batch,
    deferred::{Runtime, Scope},
    Backend, Commitment, ProverData, Scalar,
};
/// Public pre-challenge commitment catalogue. Logical identities are distinct
/// even for byte-identical tables; every native view remains separately bound.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct ManifestGroup {
    pub backend_key: Vec<u8>,
    pub group: super::GroupRoot,
}
impl PcsEngine {
    pub(super) fn source_ids(
        &self,
        source: &[u8],
        count: usize,
    ) -> Result<Vec<PolynomialId>, &'static str> {
        if source.is_empty() {
            return Err("empty PCS logical source");
        }
        let owner: String = Sha256::digest(source)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        (0..count)
            .map(|part| {
                Ok(PolynomialId {
                    namespace: self.binding.clone(),
                    owner: owner.clone(),
                    slot: "bound-protocol-witness".into(),
                    part: u32::try_from(part).map_err(|_| "PCS part")?,
                })
            })
            .collect()
    }
    /// Register all currently available columns without a physical commitment.
    /// Related challenge boundaries must call seal_registered before sampling.
    pub fn register_polynomials(
        &self,
        base: &Backend,
        source: &[u8],
        tables: &[Vec<Scalar>],
    ) -> Result<(), &'static str> {
        let gate = self
            .collection_gate
            .read()
            .map_err(|_| "PCS collection gate")?;
        if *gate {
            return Err("PCS collection sealing");
        }
        if self.closed.load(Ordering::Acquire) || self.failed.load(Ordering::Acquire) {
            return Err("PCS collection closed");
        }
        let ids = self.source_ids(source, tables.len())?;
        let key = base
            .with_num_variables(Backend::minimum_num_variables())
            .map_err(|_| "PCS backend")?
            .configuration_key()
            .map_err(|_| "PCS backend key")?;
        for (id, table) in ids.into_iter().zip(tables) {
            if !table.len().is_power_of_two() {
                return Err("PCS tensor shape");
            }
            let shape = batch::Shape {
                variables: table.len().trailing_zeros() as usize,
                columns: 1,
            };
            shape.elements().map_err(|_| "PCS shape")?;
            let frozen = bincode::serialize(&(
                source,
                base.configuration_key().map_err(|_| "PCS key")?,
                &shape,
            ))
            .map_err(|_| "PCS encoding")?;
            self.registry.register_slice(
                id.clone(),
                Representation {
                    variables: shape.variables,
                    frozen,
                },
                table,
            )?;
            if self.registry.view(&id)?.is_none() {
                let mut pending = self.prepared.lock().map_err(|_| "PCS collection lock")?;
                if let Some((old, _, old_shape)) = pending.get(&id) {
                    if old != &key || *old_shape != shape {
                        return Err("PCS collection conflict");
                    }
                } else {
                    pending.insert(id, (key.clone(), base.clone(), shape));
                }
            }
        }
        Ok(())
    }
    /// Seal compatible sources together. Expensive backend work runs outside the
    /// catalogue metadata lock. No global round is imposed on later witnesses.
    pub fn seal_registered(&self) -> Result<usize, &'static str> {
        let mut gate = self
            .collection_gate
            .write()
            .map_err(|_| "PCS collection gate")?;
        if *gate || self.active.load(Ordering::Acquire) != 0 || self.failed.load(Ordering::Acquire)
        {
            return Err("PCS collection deadline");
        }
        *gate = true;
        drop(gate);
        let result = (|| {
            let pending =
                std::mem::take(&mut *self.prepared.lock().map_err(|_| "PCS collection lock")?);
            let mut by_backend = std::collections::BTreeMap::<Vec<u8>, Vec<_>>::new();
            for (id, (key, backend, shape)) in pending {
                by_backend
                    .entry(key)
                    .or_default()
                    .push((id, backend, shape));
            }
            let mut roots = 0;
            for (key, mut entries) in by_backend {
                entries.sort_by(|a, b| b.2.variables.cmp(&a.2.variables).then(a.0.cmp(&b.0)));
                let sizes: Vec<_> = entries.iter().map(|e| e.2.clone()).collect();
                let groups = self.group_ready(&sizes).map_err(|_| "PCS grouping")?;
                let mut cursor = 0;
                for count in groups {
                    let set = &entries[cursor..cursor + count];
                    let mut ids: Vec<_> = set.iter().map(|e| e.0.clone()).collect();
                    ids.sort();
                    let event = format!(
                        "global-ready/{:x}",
                        Sha256::digest(
                            bincode::serialize(&(&key, &ids)).map_err(|_| "PCS plan encoding")?
                        )
                    );
                    {
                        let _scope = Scope::suspend();
                        let group = self.registry.ensure_committed(&event, &ids, &set[0].1)?;
                        self.manifest.lock().map_err(|_| "PCS manifest lock")?.push(
                            ManifestGroup {
                                backend_key: key.clone(),
                                group,
                            },
                        );
                    }
                    self.stacked_groups.fetch_add(1, Ordering::Relaxed);
                    self.stacked_polynomials.fetch_add(count, Ordering::Relaxed);
                    roots += 1;
                    cursor += count;
                }
            }
            self.manifest
                .lock()
                .map_err(|_| "PCS manifest lock")?
                .sort_by(|a, b| {
                    a.backend_key
                        .cmp(&b.backend_key)
                        .then(a.group.event.cmp(&b.group.event))
                });
            if roots > 0 {
                *self
                    .manifest_digest
                    .lock()
                    .map_err(|_| "PCS manifest digest lock")? = None;
                self.seal_rounds.fetch_add(1, Ordering::Relaxed);
            }
            Ok(roots)
        })();
        *self
            .collection_gate
            .write()
            .map_err(|_| "PCS collection gate")? = false;
        if result.is_err() {
            self.failed.store(true, Ordering::Release);
        }
        result
    }
    pub fn manifest(&self) -> Result<Vec<ManifestGroup>, &'static str> {
        Ok(self
            .manifest
            .lock()
            .map_err(|_| "PCS manifest lock")?
            .clone())
    }
    /// Install the public layout before creating any relation contexts. Native
    /// claim dimensions and source relations are still independently verified.
    pub fn install_manifest(&self, groups: &[ManifestGroup]) -> Result<(), &'static str> {
        if self.active.load(Ordering::Acquire) != 0 || self.closed.load(Ordering::Acquire) {
            return Err("PCS manifest deadline");
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut previous = None;
        for entry in groups {
            let order = (&entry.backend_key, &entry.group.event);
            if previous.is_some_and(|p| p >= order) {
                return Err("PCS manifest order");
            }
            previous = Some(order);
            if entry.group.members.is_empty()
                || entry.group.members.len() != entry.group.root.shapes().len()
            {
                return Err("PCS manifest shape");
            }
            let ids: Vec<_> = entry.group.members.iter().map(|m| m.0.clone()).collect();
            let event = format!(
                "global-ready/{:x}",
                Sha256::digest(
                    bincode::serialize(&(&entry.backend_key, &ids)).map_err(|_| "PCS encoding")?
                )
            );
            if event != entry.group.event {
                return Err("PCS manifest identity");
            }
            for ((id, rep), shape) in entry.group.members.iter().zip(entry.group.root.shapes()) {
                if id.namespace != self.binding
                    || !seen.insert(id.clone())
                    || rep.variables != shape.variables
                    || shape.columns != 1
                    || rep.frozen.is_empty()
                {
                    return Err("PCS manifest member");
                }
            }
            if self
                .group_ready(&entry.group.root.shapes())
                .map_err(|_| "PCS grouping")?
                != vec![entry.group.members.len()]
            {
                return Err("PCS manifest capacity");
            }
        }
        let mut target = self.manifest.lock().map_err(|_| "PCS manifest lock")?;
        if !target.is_empty() {
            return Err("PCS manifest already installed");
        }
        *target = groups.to_vec();
        *self
            .manifest_digest
            .lock()
            .map_err(|_| "PCS manifest digest lock")? = None;
        Ok(())
    }
    pub(super) fn manifest_binding(&self) -> Result<Vec<u8>, &'static str> {
        let groups = self.manifest.lock().map_err(|_| "PCS manifest lock")?;
        if groups.is_empty() {
            return Ok(Vec::new());
        }
        // The catalogue is immutable between seals. Reuse its exact digest,
        // rather than serializing every polynomial descriptor per Context.
        let mut cache = self
            .manifest_digest
            .lock()
            .map_err(|_| "PCS manifest digest lock")?;
        if let Some(digest) = &*cache {
            return Ok(digest.clone());
        }
        let digest = Sha256::digest(
            bincode::serialize(&(b"pcs-global-manifest-v1", &self.binding, &*groups))
                .map_err(|_| "PCS encoding")?,
        )
        .to_vec();
        *cache = Some(digest.clone());
        Ok(digest)
    }
    pub(super) fn validate_global_ready(
        &self,
        base: &Backend,
        roots: &[Commitment],
        vars: &[usize],
    ) -> Result<bool, &'static str> {
        if roots.len() != vars.len() {
            return Err("PCS ready shape");
        }
        let key = base
            .with_num_variables(Backend::minimum_num_variables())
            .map_err(|_| "PCS backend")?
            .configuration_key()
            .map_err(|_| "PCS backend key")?;
        let groups = self.manifest.lock().map_err(|_| "PCS manifest lock")?;
        let mut count = 0;
        for (root, &n) in roots.iter().zip(vars) {
            for entry in groups.iter().filter(|e| e.backend_key == key) {
                if let Some((_, shape)) = entry
                    .group
                    .root
                    .shapes()
                    .iter()
                    .enumerate()
                    .find(|(i, shape)| *i == root.table_index() && shape.variables == n)
                {
                    let view = entry
                        .group
                        .root
                        .view(root.table_index())
                        .map_err(|_| "PCS manifest view")?;
                    if &view == root {
                        let _ = shape;
                        count += 1;
                        break;
                    }
                }
            }
        }
        if count == 0 {
            return Ok(false);
        }
        if count != roots.len() {
            return Err("mixed global/local ready set");
        }
        Ok(true)
    }
    pub fn registered_view(
        &self,
        id: &PolynomialId,
    ) -> Result<(Commitment, ProverData), &'static str> {
        self.registry.view(id)?.ok_or("PCS witness not sealed")
    }
    pub fn registered_views(
        &self,
        source: &[u8],
        count: usize,
    ) -> Result<Vec<(Commitment, ProverData)>, &'static str> {
        self.source_ids(source, count)?
            .iter()
            .map(|id| self.registry.view(id)?.ok_or("PCS witness not sealed"))
            .collect()
    }
}

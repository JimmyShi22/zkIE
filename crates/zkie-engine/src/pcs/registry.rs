//! Request-scoped registration, deterministic sealing and batch obligations.
//! Numerical relations and their binding deadlines remain caller-owned.
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
use zkie_core::pcs::whir::{
    batch::{self, BatchBackend, Request, Root, Shape},
    Backend, Context, Scalar,
};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct PolynomialId {
    pub namespace: Vec<u8>,
    pub owner: String,
    pub slot: String,
    pub part: u32,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Representation {
    pub variables: usize,
    /// Canonical caller-owned shape, encoding, precision, padding and version.
    pub frozen: Vec<u8>,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct Source {
    pub relation: String,
    pub ordinal: u32,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Obligation {
    pub polynomial: PolynomialId,
    pub source: Source,
    pub point: Vec<Scalar>,
    pub value: Scalar,
}
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct GroupRoot {
    pub event: String,
    pub members: Vec<(PolynomialId, Representation)>,
    pub root: Root,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct GroupProof {
    pub event: String,
    pub proof: batch::Proof,
}
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub logical_polynomials: usize,
    pub physical_roots: usize,
    pub opening_claims: usize,
    pub physical_requests: usize,
    pub batch_openings: usize,
    pub copied_bytes: usize,
    pub stacked_variables: Vec<usize>,
}
struct Registered {
    representation: Representation,
    values: Option<Vec<Scalar>>,
    digest: [u8; 32],
    group: Option<String>,
}
struct Group {
    public: GroupRoot,
    backend: BatchBackend,
    context: Context,
    data: batch::Data,
}
#[derive(Default)]
struct State {
    registry: BTreeMap<PolynomialId, Registered>,
    groups: BTreeMap<String, Group>,
    claims: BTreeMap<(PolynomialId, Source), Obligation>,
    sealing: bool,
    finalized: bool,
    failed: bool,
    metrics: Metrics,
}
pub struct PolynomialRegistry {
    binding: Vec<u8>,
    state: Mutex<State>,
}
impl PolynomialRegistry {
    pub fn new(binding: Vec<u8>) -> Result<Self, &'static str> {
        if binding.is_empty() {
            return Err("empty PCS session binding");
        }
        Ok(Self {
            binding,
            state: Mutex::new(State::default()),
        })
    }
    pub fn group_roots(&self) -> Result<Vec<GroupRoot>, &'static str> {
        Ok(self
            .state
            .lock()
            .map_err(|_| "PCS registry lock")?
            .groups
            .values()
            .map(|g| g.public.clone())
            .collect())
    }
    pub fn view(
        &self,
        id: &PolynomialId,
    ) -> Result<
        Option<(
            zkie_core::pcs::whir::Commitment,
            zkie_core::pcs::whir::ProverData,
        )>,
        &'static str,
    > {
        let state = self.state.lock().map_err(|_| "PCS registry lock")?;
        let Some(registered) = state.registry.get(id) else {
            return Ok(None);
        };
        let Some(event) = &registered.group else {
            return Ok(None);
        };
        let group = state.groups.get(event).ok_or("PCS group missing")?;
        let index = group
            .public
            .members
            .iter()
            .position(|m| &m.0 == id)
            .ok_or("PCS member missing")?;
        let (root, data) = group.data.view(index).map_err(|_| "PCS view missing")?;
        Ok(Some((
            root,
            data.with_source_identity(id.owner.as_bytes().to_vec(), id.part),
        )))
    }

    pub fn views(
        &self,
        event: &str,
    ) -> Result<
        Vec<(
            zkie_core::pcs::whir::Commitment,
            zkie_core::pcs::whir::ProverData,
        )>,
        &'static str,
    > {
        let state = self.state.lock().map_err(|_| "PCS registry lock")?;
        let group = state.groups.get(event).ok_or("unknown PCS group")?;
        group
            .data
            .views()
            .map_err(|_| "PCS registry views")
            .map(|views| {
                views
                    .into_iter()
                    .zip(&group.public.members)
                    .map(|((root, data), (id, _))| {
                        (
                            root,
                            data.with_source_identity(id.owner.as_bytes().to_vec(), id.part),
                        )
                    })
                    .collect()
            })
    }
    pub fn release(&self) -> Result<Metrics, &'static str> {
        let mut state = self.state.lock().map_err(|_| "PCS registry lock")?;
        if state.sealing {
            return Err("PCS registry busy");
        }
        let metrics = state.metrics.clone();
        state.groups.clear();
        state.registry.clear();
        state.finalized = true;
        Ok(metrics)
    }
    pub fn register(
        &self,
        id: PolynomialId,
        representation: Representation,
        values: Arc<[Scalar]>,
    ) -> Result<(), &'static str> {
        self.register_slice(id, representation, &values)
    }
    pub fn register_slice(
        &self,
        id: PolynomialId,
        representation: Representation,
        values: &[Scalar],
    ) -> Result<(), &'static str> {
        if id.namespace.is_empty()
            || id.owner.is_empty()
            || id.slot.is_empty()
            || representation.frozen.is_empty()
            || (Shape {
                variables: representation.variables,
                columns: 1,
            })
            .elements()
            .map_err(|_| "PCS representation")?
                != values.len()
        {
            return Err("PCS registration shape or identity");
        }
        // Hash outside the metadata lock; identical bytes do not merge different IDs.
        struct HashWriter<'a>(&'a mut Sha256);
        impl std::io::Write for HashWriter<'_> {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.update(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut hash = Sha256::new();
        bincode::serialize_into(HashWriter(&mut hash), values).map_err(|_| "PCS data encoding")?;
        let digest: [u8; 32] = hash.finalize().into();
        let mut state = self.state.lock().map_err(|_| "PCS session lock")?;
        if state.finalized || state.failed || state.sealing {
            return Err("PCS registration closed");
        }
        if let Some(old) = state.registry.get(&id) {
            return if old.representation == representation && old.digest == digest {
                Ok(())
            } else {
                Err("conflicting PCS registration")
            };
        }
        state.registry.insert(
            id,
            Registered {
                representation,
                values: Some(values.to_vec()),
                digest,
                group: None,
            },
        );
        state.metrics.logical_polynomials += 1;
        state.metrics.copied_bytes += values.len() * std::mem::size_of::<Scalar>();
        Ok(())
    }
    /// Seals only caller-declared compatible ready data before its first challenge.
    /// Backends and data work execute outside the short metadata lock.
    pub fn ensure_committed(
        &self,
        event: &str,
        ids: &[PolynomialId],
        base: &Backend,
    ) -> Result<GroupRoot, &'static str> {
        if event.is_empty() || ids.is_empty() {
            return Err("empty PCS sealing event");
        }
        let mut ids = ids.to_vec();
        ids.sort();
        if ids.windows(2).any(|x| x[0] == x[1]) {
            return Err("duplicate PCS member");
        }
        let (members, values) = {
            let mut state = self.state.lock().map_err(|_| "PCS session lock")?;
            if state.finalized || state.failed || state.sealing {
                return Err("PCS sealing closed");
            }
            if let Some(group) = state.groups.get(event) {
                return if group.public.members.iter().map(|x| &x.0).eq(ids.iter()) {
                    Ok(group.public.clone())
                } else {
                    Err("sealed PCS layout conflict")
                };
            }
            let mut members = Vec::new();
            let mut values = Vec::new();
            for id in &ids {
                let r = state
                    .registry
                    .get(id)
                    .ok_or("unregistered PCS polynomial")?;
                if r.group.is_some() {
                    return Err("polynomial already sealed in another PCS group");
                }
                members.push((id.clone(), r.representation.clone()));
                if r.values.is_none() {
                    return Err("PCS source already consumed");
                }
            }
            for id in &ids {
                values.push(
                    state
                        .registry
                        .get_mut(id)
                        .ok_or("PCS missing member")?
                        .values
                        .take()
                        .ok_or("PCS source already consumed")?,
                );
            }
            state.sealing = true;
            (members, values)
        };
        let result = (|| {
            let base = base
                .with_num_variables(base.num_variables())
                .map_err(|_| "PCS parameters")?;
            let backend = BatchBackend::new(
                &base,
                members
                    .iter()
                    .map(|(_, r)| Shape {
                        variables: r.variables,
                        columns: 1,
                    })
                    .collect(),
            )
            .map_err(|_| "PCS stacked parameters")?;
            let mut binding = self.binding.clone();
            binding
                .extend(bincode::serialize(&(event, &members)).map_err(|_| "PCS layout encoding")?);
            let mut context = backend.context(&binding).map_err(|_| "PCS context")?;
            let copied_bytes: usize = values
                .iter()
                .map(|v| v.len() * std::mem::size_of::<Scalar>())
                .sum();
            let (root, data) = backend
                .commit(values, &mut context)
                .map_err(|_| "PCS stacked commit")?;
            let public = GroupRoot {
                event: event.into(),
                members,
                root,
            };
            Ok((
                Group {
                    public,
                    backend,
                    context,
                    data,
                },
                copied_bytes,
            ))
        })();
        let mut state = self.state.lock().map_err(|_| "PCS session lock")?;
        state.sealing = false;
        match result {
            Ok((group, copied_bytes)) => {
                for id in &ids {
                    let registered = state.registry.get_mut(id).ok_or("PCS member disappeared")?;
                    registered.group = Some(event.into());
                    registered.values = None;
                }
                state.metrics.physical_roots += 1;
                let _ = copied_bytes;
                state
                    .metrics
                    .stacked_variables
                    .push(group.backend.num_variables());
                let public = group.public.clone();
                state.groups.insert(event.into(), group);
                Ok(public)
            }
            Err(error) => {
                state.failed = true;
                Err(error)
            }
        }
    }
    pub fn register_claim(&self, claim: Obligation) -> Result<(), &'static str> {
        let mut state = self.state.lock().map_err(|_| "PCS session lock")?;
        if state.finalized || state.failed || state.sealing {
            return Err("PCS claim registration closed");
        }
        let polynomial = state
            .registry
            .get(&claim.polynomial)
            .ok_or("unregistered PCS claim")?;
        if polynomial.group.is_none()
            || claim.point.len() != polynomial.representation.variables
            || claim.source.relation.is_empty()
        {
            return Err("unbound PCS claim or wrong point dimension");
        }
        let key = (claim.polynomial.clone(), claim.source.clone());
        if let Some(old) = state.claims.get(&key) {
            return if old == &claim {
                Ok(())
            } else {
                Err("conflicting PCS obligation")
            };
        }
        if state.claims.values().any(|old| {
            old.polynomial == claim.polynomial
                && old.point == claim.point
                && old.value != claim.value
        }) {
            return Err("conflicting same-point PCS claim");
        }
        state.claims.insert(key, claim);
        state.metrics.opening_claims += 1;
        Ok(())
    }
    pub fn metrics(&self) -> Result<Metrics, &'static str> {
        Ok(self
            .state
            .lock()
            .map_err(|_| "PCS session lock")?
            .metrics
            .clone())
    }
    /// No missing obligations can be inferred from the prover: the enclosing
    /// verifier independently reconstructs the complete expected source list.
    pub fn batch_open(&self) -> Result<Vec<GroupProof>, &'static str> {
        let (groups, claims) = {
            let mut state = self.state.lock().map_err(|_| "PCS session lock")?;
            if state.finalized || state.failed || state.sealing {
                return Err("PCS finalization closed");
            }
            state.finalized = true;
            (
                std::mem::take(&mut state.groups),
                state.claims.values().cloned().collect::<Vec<_>>(),
            )
        };
        let mut proofs = Vec::new();
        let mut physical_requests = 0;
        for (_, mut group) in groups {
            let requests = requests(&group.public, &claims)?;
            if requests.is_empty() {
                return Err("PCS group without expected openings");
            }
            physical_requests += requests.len();
            let proof = group
                .backend
                .open(group.data, &requests, &mut group.context)
                .map_err(|_| "PCS batch opening")?;
            proofs.push(GroupProof {
                event: group.public.event,
                proof,
            });
        }
        let mut state = self.state.lock().map_err(|_| "PCS session lock")?;
        state.metrics.physical_requests = physical_requests;
        state.metrics.batch_openings = proofs.len();
        Ok(proofs)
    }
}
fn requests(root: &GroupRoot, claims: &[Obligation]) -> Result<Vec<Request>, &'static str> {
    let mut result: Vec<Request> = Vec::new();
    for (table, (id, representation)) in root.members.iter().enumerate() {
        let mut matching = claims
            .iter()
            .filter(|c| &c.polynomial == id)
            .collect::<Vec<_>>();
        matching.sort_by(|a, b| a.source.cmp(&b.source));
        for c in matching {
            if c.point.len() != representation.variables {
                return Err("PCS claim dimension");
            }
            if let Some(old) = result
                .iter()
                .find(|r| r.table == table && r.point == c.point)
            {
                if old.values[0] != c.value {
                    return Err("conflicting PCS point value");
                }
            } else {
                result.push(Request {
                    table,
                    columns: vec![0],
                    point: c.point.clone(),
                    values: vec![c.value],
                });
            }
        }
    }
    Ok(result)
}
/// Expected roots/layouts and obligations must come from verified graph execution,
/// never from an untrusted proof-selected subset.
pub fn verify_batches(
    base: &Backend,
    binding: &[u8],
    expected_roots: &[GroupRoot],
    expected_claims: &[Obligation],
    proofs: &[GroupProof],
) -> Result<(), &'static str> {
    if binding.is_empty() || expected_roots.len() != proofs.len() {
        return Err("PCS batch count or binding");
    }
    if expected_roots.windows(2).any(|x| x[0].event >= x[1].event) {
        return Err("PCS group order");
    }
    let mut owners = BTreeMap::new();
    for root in expected_roots {
        if root.members.is_empty() || root.members.windows(2).any(|x| x[0].0 >= x[1].0) {
            return Err("PCS member order");
        }
        for (id, _) in &root.members {
            if owners.insert(id.clone(), ()).is_some() {
                return Err("duplicate PCS polynomial");
            }
        }
    }
    let mut sources = BTreeMap::new();
    for claim in expected_claims {
        if !owners.contains_key(&claim.polynomial) {
            return Err("uncovered PCS obligation");
        }
        if sources
            .insert((&claim.polynomial, &claim.source), claim)
            .is_some()
        {
            return Err("duplicate expected PCS source");
        }
    }
    for (root, proof) in expected_roots.iter().zip(proofs) {
        if root.event != proof.event {
            return Err("PCS batch event mismatch");
        }
        let backend = BatchBackend::new(
            base,
            root.members
                .iter()
                .map(|(_, r)| Shape {
                    variables: r.variables,
                    columns: 1,
                })
                .collect(),
        )
        .map_err(|_| "PCS verify layout")?;
        let mut b = binding.to_vec();
        b.extend(
            bincode::serialize(&(&root.event, &root.members)).map_err(|_| "PCS verify encoding")?,
        );
        let mut context = backend.context(&b).map_err(|_| "PCS verify context")?;
        backend
            .bind(&root.root, &mut context)
            .map_err(|_| "PCS verify root")?;
        backend
            .verify(
                &root.root,
                &requests(root, expected_claims)?,
                &proof.proof,
                &mut context,
            )
            .map_err(|_| "PCS batch rejected")?;
    }
    Ok(())
}

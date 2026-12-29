//! Request-wide collection of transcript-bound evaluation receipts.
//! Existing contexts bind statements before subsequent challenges; final native
//! batches authenticate all collected obligations before Model acceptance.
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
};
use zkie_core::pcs::whir::{
    batch::{self, BatchBackend, Request},
    deferred::{Runtime, Scope},
    Backend, Commitment, Error, ProverData, Scalar,
};

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "zkie_pcs_batch")]
pub struct BatchProof {
    key: Vec<u8>,
    proof: batch::Proof,
}
#[derive(Clone, Debug, Default)]
pub struct Counts {
    pub global_seal_rounds: usize,
    pub late_sources: Vec<(String, usize)>,
    pub claims: usize,
    pub physical_requests: usize,
    pub batches: usize,
    pub immediate: usize,
    pub receipt_events: Vec<zkie_core::pcs::whir::deferred::ReceiptEvent>,
    pub immediate_events: Vec<zkie_core::pcs::whir::deferred::ImmediateEvent>,
    pub groups: Vec<(usize, usize)>,
    pub stacked_groups: usize,
    pub stacked_polynomials: usize,
    pub committed_polynomials: usize,
    pub reused_commitments: usize,
    pub registered_source_copy_bytes: usize,
    /// Physical variable count, native (variables, columns) per table, requests.
    pub layouts: Vec<(usize, Vec<(usize, usize)>, usize)>,
    /// Per actual opening: current registry manifest membership, domain, requests,
    /// native open-call nanoseconds. External publication roots remain separate.
    pub opening_scopes: Vec<(bool, usize, usize, u64)>,
    /// Serialized Vec<BatchProof>, including keys and vector framing; no model envelope.
    pub batch_proof_bytes: Option<u64>,
}
struct Group {
    backend: Backend,
    root: Commitment,
    data: Option<ProverData>,
    claims: Vec<(usize, Vec<u8>, Vec<Scalar>, Scalar)>,
}
pub struct PcsEngine {
    pub(super) collection_gate: std::sync::RwLock<bool>,
    pub(super) seal_rounds: AtomicUsize,
    late_sources: Mutex<Vec<(String, usize)>>,
    pub(super) binding: Vec<u8>,
    pub(super) config: super::PcsConfig,
    groups: Mutex<BTreeMap<Vec<u8>, Group>>,
    pub(super) failed: AtomicBool,
    pub(super) closed: AtomicBool,
    immediate: AtomicUsize,
    receipt_events: Mutex<Vec<zkie_core::pcs::whir::deferred::ReceiptEvent>>,
    immediate_events: Mutex<Vec<zkie_core::pcs::whir::deferred::ImmediateEvent>>,
    pub(super) active: AtomicUsize,
    pub(super) stacked_groups: AtomicUsize,
    pub(super) stacked_polynomials: AtomicUsize,
    pub(super) registry: super::PolynomialRegistry,
    reused: AtomicUsize,
    pub(super) manifest: Mutex<Vec<super::collection::ManifestGroup>>,
    pub(super) manifest_digest: Mutex<Option<Vec<u8>>>,
    pub(super) prepared: Mutex<BTreeMap<super::PolynomialId, (Vec<u8>, Backend, batch::Shape)>>,
}
impl PcsEngine {
    pub fn new(binding: Vec<u8>) -> Result<Arc<Self>, &'static str> {
        Self::with_config(binding, super::PcsConfig::default())
    }
    pub fn with_config(
        binding: Vec<u8>,
        config: super::PcsConfig,
    ) -> Result<Arc<Self>, &'static str> {
        let config = config.validate()?;
        if binding.is_empty() {
            return Err("empty PCS request binding");
        }
        Ok(Arc::new(Self {
            collection_gate: std::sync::RwLock::new(false),
            seal_rounds: AtomicUsize::new(0),
            late_sources: Mutex::new(Vec::new()),
            registry: super::PolynomialRegistry::new(binding.clone())?,
            binding,
            config,
            groups: Mutex::new(BTreeMap::new()),
            failed: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            immediate: AtomicUsize::new(0),
            immediate_events: Mutex::new(Vec::new()),
            receipt_events: Mutex::new(Vec::new()),
            active: AtomicUsize::new(0),
            stacked_groups: AtomicUsize::new(0),
            stacked_polynomials: AtomicUsize::new(0),
            reused: AtomicUsize::new(0),
            manifest: Mutex::new(Vec::new()),
            manifest_digest: Mutex::new(None),
            prepared: Mutex::new(BTreeMap::new()),
        }))
    }
    pub fn enter(self: &Arc<Self>) -> Scope {
        Scope::enter(self.clone())
    }
    fn add(
        &self,
        backend: Backend,
        root: Commitment,
        data: Option<ProverData>,
        point: Vec<Scalar>,
        value: Scalar,
        origin: Vec<u8>,
    ) -> Result<(), Error> {
        if self.closed.load(Ordering::Acquire) || self.failed.load(Ordering::Acquire) {
            return Err(Error::OpeningRejected);
        }
        let table = root.table_index();
        let key = backend.physical_key(&root)?;
        let mut groups = self.groups.lock().map_err(|_| Error::OpeningRejected)?;
        let group = groups.entry(key).or_insert_with(|| Group {
            backend,
            root,
            data: None,
            claims: Vec::new(),
        });
        if group.data.is_none() {
            group.data = data;
        }
        if group
            .claims
            .iter()
            .any(|(t, _, p, v)| *t == table && p == &point && *v != value)
        {
            return Err(Error::ValueMismatch);
        }
        group.claims.push((table, origin, point, value));
        Ok(())
    }
    fn take(&self) -> Result<BTreeMap<Vec<u8>, Group>, &'static str> {
        if self.active.load(Ordering::Acquire) != 0 {
            return Err("PCS contexts still active");
        }
        if self.failed.load(Ordering::Acquire) || self.closed.swap(true, Ordering::AcqRel) {
            return Err("PCS session failed or finalized");
        }
        self.registry.release()?;
        let mut groups = std::mem::take(&mut *self.groups.lock().map_err(|_| "PCS session lock")?);
        groups.retain(|_, group| !group.claims.is_empty());
        Ok(groups)
    }
    fn plan(
        &self,
        key: &[u8],
        group: &mut Group,
    ) -> Result<
        (
            BatchBackend,
            batch::Root,
            Vec<Request>,
            zkie_core::pcs::whir::Context,
        ),
        &'static str,
    > {
        let mut ordered = group
            .claims
            .drain(..)
            .map(|claim| {
                let point = bincode::serialize(&claim.2).map_err(|_| "PCS point encoding")?;
                Ok((point, claim))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        ordered.sort_by(|a, b| {
            a.1 .0
                .cmp(&b.1 .0)
                .then(a.1 .1.cmp(&b.1 .1))
                .then(a.0.cmp(&b.0))
        });
        group.claims = ordered.into_iter().map(|(_, claim)| claim).collect();
        let mut requests: Vec<Request> = Vec::new();
        for (table, _, point, value) in &group.claims {
            if let Some(r) = requests
                .iter()
                .find(|r| r.table == *table && r.point == *point)
            {
                if r.values[0] != *value {
                    return Err("PCS conflicting terminal values");
                }
            } else {
                requests.push(Request {
                    table: *table,
                    columns: vec![0],
                    point: point.clone(),
                    values: vec![*value],
                });
            }
        }
        let (backend, root) = BatchBackend::existing(&group.backend, &group.root)
            .map_err(|_| "PCS terminal layout")?;
        let mut binding = self.binding.clone();
        binding.extend(
            bincode::serialize(&(b"terminal-batches-v1", key, &group.claims))
                .map_err(|_| "PCS terminal manifest")?,
        );
        let mut ctx = backend
            .context(&binding)
            .map_err(|_| "PCS terminal context")?;
        backend
            .bind(&root, &mut ctx)
            .map_err(|_| "PCS terminal root")?;
        Ok((backend, root, requests, ctx))
    }
    pub fn finish_prover(&self) -> Result<(Vec<BatchProof>, Counts), &'static str> {
        if !self
            .prepared
            .lock()
            .map_err(|_| "PCS collection lock")?
            .is_empty()
        {
            return Err("unsealed PCS witnesses");
        }
        let mut counts = Counts {
            global_seal_rounds: self.seal_rounds.load(Ordering::Relaxed),
            late_sources: self.late_sources.lock().map_err(|_| "PCS metrics")?.clone(),
            immediate: self.immediate.load(Ordering::Relaxed),
            receipt_events: self
                .receipt_events
                .lock()
                .map_err(|_| "PCS receipt metrics")?
                .clone(),
            immediate_events: self
                .immediate_events
                .lock()
                .map_err(|_| "PCS metrics lock")?
                .clone(),
            stacked_groups: self.stacked_groups.load(Ordering::Relaxed),
            stacked_polynomials: self.stacked_polynomials.load(Ordering::Relaxed),
            committed_polynomials: self.registry.metrics()?.logical_polynomials,
            reused_commitments: self.reused.load(Ordering::Relaxed),
            registered_source_copy_bytes: self.registry.metrics()?.copied_bytes,
            ..Counts::default()
        };
        let registered_roots: Vec<_> = self.manifest()?.into_iter().map(|g| g.group.root).collect();
        let mut result = Vec::new();
        for (key, mut group) in self.take()? {
            counts.claims += group.claims.len();
            let (backend, root, requests, mut ctx) = self.plan(&key, &mut group)?;
            counts.physical_requests += requests.len();
            counts.layouts.push((
                backend.num_variables(),
                backend
                    .shapes()
                    .iter()
                    .map(|s| (s.variables, s.columns))
                    .collect(),
                requests.len(),
            ));
            counts
                .groups
                .push((backend.num_variables(), requests.len()));
            let data = backend
                .existing_data(group.data.take().ok_or("missing terminal prover data")?)
                .map_err(|_| "PCS terminal data")?;
            let started = std::time::Instant::now();
            let proof = backend
                .open(data, &requests, &mut ctx)
                .map_err(|_| "PCS terminal open")?;
            counts.opening_scopes.push((
                registered_roots.contains(&root),
                backend.num_variables(),
                requests.len(),
                started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            ));
            result.push(BatchProof { key, proof });
        }
        counts.batches = result.len();
        counts.batch_proof_bytes = bincode::serialized_size(&result).ok();
        Ok((result, counts))
    }
    pub fn finish_verifier(&self, proofs: &[BatchProof]) -> Result<Counts, &'static str> {
        let groups = self.take()?;
        if groups.len() != proofs.len() {
            return Err("PCS terminal batch count");
        }
        let mut counts = Counts {
            immediate: self.immediate.load(Ordering::Relaxed),
            receipt_events: self
                .receipt_events
                .lock()
                .map_err(|_| "PCS receipt metrics")?
                .clone(),
            immediate_events: self
                .immediate_events
                .lock()
                .map_err(|_| "PCS metrics lock")?
                .clone(),
            stacked_groups: self.stacked_groups.load(Ordering::Relaxed),
            stacked_polynomials: self.stacked_polynomials.load(Ordering::Relaxed),
            committed_polynomials: self.registry.metrics()?.logical_polynomials,
            reused_commitments: self.reused.load(Ordering::Relaxed),
            registered_source_copy_bytes: self.registry.metrics()?.copied_bytes,
            ..Counts::default()
        };
        for ((key, mut group), proof) in groups.into_iter().zip(proofs) {
            if key != proof.key {
                return Err("PCS terminal batch identity or order");
            }
            counts.claims += group.claims.len();
            let (backend, root, requests, mut ctx) = self.plan(&key, &mut group)?;
            counts.physical_requests += requests.len();
            counts.layouts.push((
                backend.num_variables(),
                backend
                    .shapes()
                    .iter()
                    .map(|s| (s.variables, s.columns))
                    .collect(),
                requests.len(),
            ));
            counts
                .groups
                .push((backend.num_variables(), requests.len()));
            backend
                .verify(&root, &requests, &proof.proof, &mut ctx)
                .map_err(|_| "PCS terminal batch rejected")?;
        }
        counts.batches = proofs.len();
        Ok(counts)
    }
}
impl Runtime for PcsEngine {
    fn identity_for_source(&self, source: &[u8]) -> Result<Vec<u8>, Error> {
        use sha2::{Digest, Sha256};
        Ok(format!("{:x}", Sha256::digest(source)).into_bytes())
    }
    fn register_ready(
        &self,
        base: &Backend,
        source: &[u8],
        tables: &[Vec<Scalar>],
    ) -> Result<(), Error> {
        self.register_polynomials(base, source, tables)
            .map_err(|_| Error::ContextMismatch)
    }
    fn global_binding(&self) -> Result<Vec<u8>, Error> {
        self.manifest_binding().map_err(|_| Error::ContextMismatch)
    }
    fn global_ready(
        &self,
        base: &Backend,
        roots: &[Commitment],
        vars: &[usize],
    ) -> Result<bool, Error> {
        self.validate_global_ready(base, roots, vars)
            .map_err(|_| Error::ContextMismatch)
    }
    fn prover_terminal(
        &self,
        b: Backend,
        d: ProverData,
        p: Vec<Scalar>,
        v: Scalar,
        o: Vec<u8>,
    ) -> Result<Vec<u8>, Error> {
        self.add(b, d.commitment(), Some(d), p, v, o.clone())?;
        Ok(o)
    }
    fn verifier_terminal(
        &self,
        b: Backend,
        r: Commitment,
        p: Vec<Scalar>,
        v: Scalar,
        o: Vec<u8>,
        reference: Vec<u8>,
    ) -> Result<(), Error> {
        if o != reference {
            return Err(Error::ContextMismatch);
        }
        self.add(b, r, None, p, v, o)
    }
    fn named_ready(
        &self,
        base: &Backend,
        source: &[u8],
        tables: &[Vec<Scalar>],
    ) -> Result<Vec<(Commitment, ProverData)>, Error> {
        use sha2::{Digest, Sha256};
        if self.registered_views(source, tables.len()).is_ok() {
            self.register_polynomials(base, source, tables)
                .map_err(|_| Error::ContextMismatch)?;
            self.reused.fetch_add(tables.len(), Ordering::Relaxed);
            return self
                .registered_views(source, tables.len())
                .map_err(|_| Error::OpeningRejected);
        }
        if !self
            .manifest
            .lock()
            .map_err(|_| Error::OpeningRejected)?
            .is_empty()
        {
            self.late_sources
                .lock()
                .map_err(|_| Error::OpeningRejected)?
                .push((zkie_core::metrics::scope_path(), tables.len()));
        }
        let shapes = tables
            .iter()
            .map(|table| {
                if !table.len().is_power_of_two() {
                    return Err(Error::InvalidShape);
                }
                Ok(batch::Shape {
                    variables: table.len().trailing_zeros() as usize,
                    columns: 1,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let groups = self.group_ready(&shapes)?;
        // The opaque source is the caller's protocol binding, never its data.
        let owner: String = Sha256::digest(source)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let mut result = Vec::new();
        let mut cursor = 0usize;
        let before = self
            .registry
            .metrics()
            .map_err(|_| Error::OpeningRejected)?
            .physical_roots;
        for count in groups {
            let mut ids = Vec::new();
            for part in cursor..cursor + count {
                let id = super::PolynomialId {
                    namespace: self.binding.clone(),
                    owner: owner.clone(),
                    slot: "bound-protocol-witness".into(),
                    part: u32::try_from(part).map_err(|_| Error::InvalidShape)?,
                };
                let frozen =
                    bincode::serialize(&(source, base.configuration_key()?, &shapes[part]))
                        .map_err(|_| Error::InvalidShape)?;
                self.registry
                    .register_slice(
                        id.clone(),
                        super::Representation {
                            variables: shapes[part].variables,
                            frozen,
                        },
                        &tables[part],
                    )
                    .map_err(|error| {
                        eprintln!("pcs_registration_error source={owner} part={part}: {error}");
                        Error::ContextMismatch
                    })?;
                ids.push(id);
            }
            let event = format!("{owner}/{cursor}");
            {
                let _scope = Scope::suspend();
                self.registry
                    .ensure_committed(&event, &ids, base)
                    .map_err(|error| {
                        eprintln!("pcs_seal_error source={owner}: {error}");
                        Error::OpeningRejected
                    })?;
            }
            result.extend(
                self.registry
                    .views(&event)
                    .map_err(|_| Error::OpeningRejected)?,
            );
            cursor += count;
        }
        let after = self
            .registry
            .metrics()
            .map_err(|_| Error::OpeningRejected)?
            .physical_roots;
        if after == before {
            self.reused.fetch_add(tables.len(), Ordering::Relaxed);
        }
        self.stacked_groups
            .fetch_add(after - before, Ordering::Relaxed);
        if after > before {
            self.stacked_polynomials
                .fetch_add(tables.len(), Ordering::Relaxed);
        }
        Ok(result)
    }
    fn group_ready(&self, shapes: &[batch::Shape]) -> Result<Vec<usize>, Error> {
        if self.closed.load(Ordering::Acquire) || self.failed.load(Ordering::Acquire) {
            return Err(Error::OpeningRejected);
        }
        // Instance-owned cap limits ready-set stacking, not a native tensor.
        // Larger native tensors stay alone and retain their complete domain.
        let mut groups = Vec::new();
        let mut count = 0;
        let mut elements = 0usize;
        for shape in shapes {
            let n = shape.elements()?;
            if count > 0
                && elements.checked_add(n).ok_or(Error::InvalidShape)?
                    > 1usize << self.config.max_stacked_variables
            {
                groups.push(count);
                count = 0;
                elements = 0;
            }
            count += 1;
            elements += n;
        }
        if count > 0 {
            groups.push(count);
        }
        Ok(groups)
    }
    fn stacked(&self, shapes: &[batch::Shape]) {
        self.stacked_groups.fetch_add(1, Ordering::Relaxed);
        self.stacked_polynomials
            .fetch_add(shapes.len(), Ordering::Relaxed);
    }
    fn finalized(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }
    fn context_opened(&self) {
        let gate = self.collection_gate.read();
        if self.closed.load(Ordering::Acquire) || gate.as_ref().map_or(true, |g| **g) {
            self.failed.store(true, Ordering::Release);
        }
        self.active.fetch_add(1, Ordering::AcqRel);
    }
    fn context_closed(&self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
    fn receipt(&self, event: zkie_core::pcs::whir::deferred::ReceiptEvent) {
        if let Ok(mut events) = self.receipt_events.lock() {
            events.push(event);
        }
    }
    fn immediate(&self, event: zkie_core::pcs::whir::deferred::ImmediateEvent) {
        self.immediate.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut events) = self.immediate_events.lock() {
            events.push(event);
        }
    }
    fn failed(&self) {
        self.failed.store(true, Ordering::Release);
    }
}

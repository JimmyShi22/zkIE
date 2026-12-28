//! Terminal opening collection for existing relation contexts. Intermediate
//! openings remain at their original transcript barriers; only terminal events
//! are grouped. No separate roots are combined after they have been published.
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
pub struct BatchProof {
    key: Vec<u8>,
    proof: batch::Proof,
}
#[derive(Clone, Debug, Default)]
pub struct Counts {
    pub claims: usize,
    pub physical_requests: usize,
    pub batches: usize,
    pub immediate: usize,
    pub groups: Vec<(usize, usize)>,
    pub stacked_groups: usize,
    pub stacked_polynomials: usize,
}
struct Group {
    backend: Backend,
    root: Commitment,
    data: Option<ProverData>,
    claims: Vec<(usize, Vec<u8>, Vec<Scalar>, Scalar)>,
}
pub struct TerminalSession {
    binding: Vec<u8>,
    groups: Mutex<BTreeMap<Vec<u8>, Group>>,
    failed: AtomicBool,
    closed: AtomicBool,
    immediate: AtomicUsize,
    active: AtomicUsize,
    stacked_groups: AtomicUsize,
    stacked_polynomials: AtomicUsize,
}
impl TerminalSession {
    pub fn new(binding: Vec<u8>) -> Result<Arc<Self>, &'static str> {
        if binding.is_empty() {
            return Err("empty PCS request binding");
        }
        Ok(Arc::new(Self {
            binding,
            groups: Mutex::new(BTreeMap::new()),
            failed: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            immediate: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            stacked_groups: AtomicUsize::new(0),
            stacked_polynomials: AtomicUsize::new(0),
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
        Ok(std::mem::take(
            &mut *self.groups.lock().map_err(|_| "PCS session lock")?,
        ))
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
        group
            .claims
            .sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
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
        let mut counts = Counts {
            immediate: self.immediate.load(Ordering::Relaxed),
            stacked_groups: self.stacked_groups.load(Ordering::Relaxed),
            stacked_polynomials: self.stacked_polynomials.load(Ordering::Relaxed),
            ..Counts::default()
        };
        let mut result = Vec::new();
        for (key, mut group) in self.take()? {
            counts.claims += group.claims.len();
            let (backend, _, requests, mut ctx) = self.plan(&key, &mut group)?;
            counts.physical_requests += requests.len();
            counts
                .groups
                .push((backend.num_variables(), requests.len()));
            let data = backend
                .existing_data(group.data.take().ok_or("missing terminal prover data")?)
                .map_err(|_| "PCS terminal data")?;
            let proof = backend
                .open(data, &requests, &mut ctx)
                .map_err(|_| "PCS terminal open")?;
            result.push(BatchProof { key, proof });
        }
        counts.batches = result.len();
        Ok((result, counts))
    }
    pub fn finish_verifier(&self, proofs: &[BatchProof]) -> Result<Counts, &'static str> {
        let groups = self.take()?;
        if groups.len() != proofs.len() {
            return Err("PCS terminal batch count");
        }
        let mut counts = Counts {
            immediate: self.immediate.load(Ordering::Relaxed),
            stacked_groups: self.stacked_groups.load(Ordering::Relaxed),
            stacked_polynomials: self.stacked_polynomials.load(Ordering::Relaxed),
            ..Counts::default()
        };
        for ((key, mut group), proof) in groups.into_iter().zip(proofs) {
            if key != proof.key {
                return Err("PCS terminal batch identity or order");
            }
            counts.claims += group.claims.len();
            let (backend, root, requests, mut ctx) = self.plan(&key, &mut group)?;
            counts.physical_requests += requests.len();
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
impl Runtime for TerminalSession {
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
    fn group_ready(&self, shapes: &[batch::Shape]) -> Result<Vec<usize>, Error> {
        // Bound each ready group to at most the existing 2^20-element working
        // domain. A larger native tensor stays alone; never shrink its domain.
        let mut groups = Vec::new();
        let mut count = 0;
        let mut elements = 0usize;
        for shape in shapes {
            let n = shape.elements()?;
            if count > 0 && elements.checked_add(n).ok_or(Error::InvalidShape)? > 1 << 20 {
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
    fn context_opened(&self) {
        self.active.fetch_add(1, Ordering::AcqRel);
    }
    fn context_closed(&self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
    fn immediate(&self) {
        self.immediate.fetch_add(1, Ordering::Relaxed);
    }
    fn failed(&self) {
        self.failed.store(true, Ordering::Release);
    }
}

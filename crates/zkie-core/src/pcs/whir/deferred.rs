//! Versioned opening receipts bind complete evaluation statements at each
//! existing transcript barrier. Engine authenticates every receipt in final
//! native batches before the Model may accept.
use super::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::sync::Mutex;

#[derive(Serialize, Deserialize)]
#[serde(rename = "zkie_opening")]
pub(super) enum Payload {
    Inline(Box<RawProof>),
    Deferred(Vec<u8>),
    /// Wire v2: the evaluation statement is reconstructed at the existing barrier.
    Reconstructed,
}
#[derive(Clone)]
pub struct Opening {
    pub(super) payload: Arc<Mutex<Option<Payload>>>,
}
impl Opening {
    #[cfg(feature = "research-test-hooks")]
    pub fn research_legacy_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let guard = self.payload.lock().map_err(|_| "opening lock")?;
        bincode::serialize(guard.as_ref().ok_or("pending opening")?).map_err(|_| "opening encoding")
    }

    pub(super) fn pending() -> Self {
        Self {
            payload: Arc::new(Mutex::new(None)),
        }
    }
    pub(super) fn inline(raw: RawProof) -> Self {
        Self {
            payload: Arc::new(Mutex::new(Some(Payload::Inline(Box::new(raw))))),
        }
    }
}
impl Serialize for Opening {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let guard = self
            .payload
            .lock()
            .map_err(|_| serde::ser::Error::custom("opening lock"))?;
        #[cfg(feature = "research-test-hooks")]
        if crate::serialization_audit::legacy_receipts() {
            return guard
                .as_ref()
                .ok_or_else(|| serde::ser::Error::custom("unresolved opening"))?
                .serialize(s);
        }
        match guard
            .as_ref()
            .ok_or_else(|| serde::ser::Error::custom("unresolved opening"))?
        {
            Payload::Deferred(_) | Payload::Reconstructed => Payload::Reconstructed.serialize(s),
            inline => inline.serialize(s),
        }
    }
}
impl<'de> Deserialize<'de> for Opening {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let payload = Payload::deserialize(d)?;
        let legacy = legacy_opening_decoding();
        match &payload {
            Payload::Deferred(_) if !legacy => {
                return Err(serde::de::Error::custom("legacy opening format"));
            }
            Payload::Reconstructed if legacy => {
                return Err(serde::de::Error::custom(
                    "reconstructed opening in legacy format",
                ));
            }
            _ => {}
        }
        Ok(Self {
            payload: Arc::new(Mutex::new(Some(payload))),
        })
    }
}

// Decode policy only: never consulted by serialization, Context or Transcript.
thread_local! { static LEGACY_OPENING_DECODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
fn legacy_opening_decoding() -> bool {
    LEGACY_OPENING_DECODE.with(std::cell::Cell::get)
}
fn with_opening_decode_policy<T>(legacy: bool, f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            LEGACY_OPENING_DECODE.with(|v| v.set(self.0));
        }
    }
    let _reset = Reset(LEGACY_OPENING_DECODE.with(|v| v.replace(legacy)));
    f()
}
/// Keep production entry points strict even inside an archive reader.
pub fn with_current_opening_decoding<T>(f: impl FnOnce() -> T) -> T {
    with_opening_decode_policy(false, f)
}
/// Explicit, synchronous archive decoding; enabling the feature alone changes nothing.
#[cfg(feature = "research-test-hooks")]
pub fn with_legacy_opening_decoding<T>(f: impl FnOnce() -> T) -> T {
    with_opening_decode_policy(true, f)
}

#[cfg(test)]
mod wire_format_tests {
    use super::*;

    #[test]
    fn reconstructed_round_trip_and_old_tag_rejected() {
        let bytes = bincode::serialize(&Payload::Reconstructed).unwrap();
        let opening: Opening = bincode::deserialize(&bytes).unwrap();
        assert_eq!(bincode::serialize(&opening).unwrap(), bytes);
        let old = bincode::serialize(&Payload::Deferred(vec![1, 2, 3])).unwrap();
        assert!(bincode::deserialize::<Opening>(&old).is_err());
        assert!(bincode::deserialize::<Opening>(&99u32.to_le_bytes()).is_err());
    }

    #[cfg(feature = "research-test-hooks")]
    #[test]
    fn archive_reader_is_explicit_scoped_and_strict() {
        let old = bincode::serialize(&Payload::Deferred(vec![1, 2, 3])).unwrap();
        let new = bincode::serialize(&Payload::Reconstructed).unwrap();
        with_legacy_opening_decoding(|| {
            assert!(bincode::deserialize::<Opening>(&old).is_ok());
            assert!(bincode::deserialize::<Opening>(&new).is_err());
            with_current_opening_decoding(|| {
                assert!(bincode::deserialize::<Opening>(&old).is_err());
                assert!(bincode::deserialize::<Opening>(&new).is_ok());
            });
        });
        assert!(bincode::deserialize::<Opening>(&old).is_err());
        let _ = std::panic::catch_unwind(|| with_legacy_opening_decoding(|| panic!("scope")));
        assert!(bincode::deserialize::<Opening>(&old).is_err());
    }
}
#[derive(Clone, Debug)]
pub struct ImmediateEvent {
    pub scope: String,
    pub trigger: String,
    pub variables: usize,
    pub seconds: f64,
}
#[derive(Clone, Debug)]
pub struct ReceiptEvent {
    pub scope: String,
    pub trigger: String,
    pub variables: usize,
    pub seconds: f64,
}
pub trait Runtime: Send + Sync {
    fn prover_terminal(
        &self,
        backend: Backend,
        data: ProverData,
        point: Vec<Scalar>,
        value: Scalar,
        origin: Vec<u8>,
    ) -> Result<Vec<u8>, Error>;
    fn verifier_terminal(
        &self,
        backend: Backend,
        root: Commitment,
        point: Vec<Scalar>,
        value: Scalar,
        origin: Vec<u8>,
        reference: Vec<u8>,
    ) -> Result<(), Error>;
    fn named_ready(
        &self,
        base: &Backend,
        source: &[u8],
        tables: &[Vec<Scalar>],
    ) -> Result<Vec<(Commitment, ProverData)>, Error>;
    fn identity_for_source(&self, _source: &[u8]) -> Result<Vec<u8>, Error> {
        Err(Error::InvalidParameters)
    }
    fn register_ready(
        &self,
        _base: &Backend,
        _source: &[u8],
        _tables: &[Vec<Scalar>],
    ) -> Result<(), Error> {
        Err(Error::InvalidParameters)
    }
    fn global_binding(&self) -> Result<Vec<u8>, Error> {
        Ok(Vec::new())
    }
    fn global_ready(
        &self,
        _base: &Backend,
        _roots: &[Commitment],
        _variables: &[usize],
    ) -> Result<bool, Error> {
        Ok(false)
    }
    fn group_ready(&self, shapes: &[batch::Shape]) -> Result<Vec<usize>, Error>;
    fn stacked(&self, shapes: &[batch::Shape]);
    fn finalized(&self) -> bool;
    fn context_opened(&self);
    fn context_closed(&self);
    fn immediate(&self, event: ImmediateEvent);
    fn receipt(&self, event: ReceiptEvent);
    fn failed(&self);
}
thread_local! { static ACTIVE:RefCell<Option<Arc<dyn Runtime>>>=RefCell::new(None); }
pub(super) fn active_runtime() -> Option<Arc<dyn Runtime>> {
    ACTIVE.with(|s| s.borrow().clone())
}
pub struct Scope {
    previous: Option<Arc<dyn Runtime>>,
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl Scope {
    pub fn suspend() -> Self {
        Self {
            previous: ACTIVE.with(|s| s.replace(None)),
            _not_send: std::marker::PhantomData,
        }
    }
    pub fn enter(runtime: Arc<dyn Runtime>) -> Self {
        Self {
            previous: ACTIVE.with(|s| s.replace(Some(runtime))),
            _not_send: std::marker::PhantomData,
        }
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.with(|s| {
            s.replace(self.previous.take());
        });
    }
}
pub(super) enum Pending {
    Prover {
        backend: Backend,
        data: ProverData,
        point: Vec<Scalar>,
        value: Scalar,
        origin: Vec<u8>,
        opening: Opening,
    },
    Verifier {
        backend: Backend,
        commitment: Commitment,
        point: Vec<Scalar>,
        value: Scalar,
        origin: Vec<u8>,
        opening: Opening,
    },
}
pub(super) fn evaluate(data: &ProverData, point: &[Scalar]) -> Result<Scalar, Error> {
    let copy_metric = crate::metrics::Guard::new(crate::metrics::Event::EvaluationCopy);
    let source = data
        .data
        .table(data.view.as_ref().map_or(0, |v| v.table))
        .poly(0);
    let source = source.as_slice();
    if source.len() != (1usize << point.len()) || point.is_empty() {
        return Err(Error::InvalidShape);
    }
    let r = point[0];
    let mut values: Vec<_> = source
        .chunks_exact(2)
        .map(|v| v[0] + r * (v[1] - v[0]))
        .collect();
    drop(copy_metric);
    let mut size = values.len();
    for &r in &point[1..] {
        for i in 0..size / 2 {
            values[i] = values[2 * i] + r * (values[2 * i + 1] - values[2 * i]);
        }
        size /= 2;
    }
    Ok(values[0])
}

impl Context {
    pub(super) fn opening_origin(&mut self) -> Vec<u8> {
        use p3_field::PrimeField64;
        let mut copy = self.challenger.clone();
        let fingerprint: Vec<u64> = (0..4)
            .map(|_| {
                let x: Scalar = copy.sample();
                x.as_canonical_u64()
            })
            .collect();
        let origin =
            bincode::serialize(&(&self.params, &self.binding, fingerprint, self.next_opening))
                .expect("fixed origin");
        self.next_opening += 1;
        origin
    }
    fn receipt_bytes(
        backend: &Backend,
        root: &Commitment,
        point: &[Scalar],
        value: Scalar,
        origin: &[u8],
    ) -> Result<Vec<u8>, Error> {
        bincode::serialize(&(
            b"zkie-opening-receipt-v1",
            backend.configuration_key()?,
            root,
            point,
            value,
            origin,
        ))
        .map_err(|_| Error::InvalidShape)
    }
    pub(super) fn flush_openings(&mut self, trigger: &str) {
        let pending = std::mem::take(&mut self.pending);
        for item in pending {
            let started = std::time::Instant::now();
            let runtime = self.runtime.clone().expect("pending requires runtime");
            let variables = match &item {
                Pending::Prover { backend, .. } | Pending::Verifier { backend, .. } => {
                    backend.num_variables()
                }
            };
            let result = (|| -> Result<Vec<u8>, Error> {
                match item {
                    Pending::Prover {
                        backend,
                        data,
                        point,
                        value,
                        origin,
                        opening,
                    } => {
                        let receipt = Self::receipt_bytes(
                            &backend,
                            &data.commitment(),
                            &point,
                            value,
                            &origin,
                        )?;
                        runtime.prover_terminal(backend, data, point, value, receipt.clone())?;
                        *opening.payload.lock().map_err(|_| Error::OpeningRejected)? =
                            Some(Payload::Deferred(receipt.clone()));
                        Ok(receipt)
                    }
                    Pending::Verifier {
                        backend,
                        commitment,
                        point,
                        value,
                        origin,
                        opening,
                    } => {
                        let receipt =
                            Self::receipt_bytes(&backend, &commitment, &point, value, &origin)?;
                        let mut guard =
                            opening.payload.lock().map_err(|_| Error::OpeningRejected)?;
                        match guard.as_ref() {
                            Some(Payload::Deferred(encoded)) if encoded == &receipt => {}
                            Some(Payload::Reconstructed) => {}
                            _ => return Err(Error::ContextMismatch),
                        }
                        // Retain the derived statement only in memory. Old receipts are
                        // checked above; compact proofs never supply this redundant data.
                        *guard = Some(Payload::Deferred(receipt.clone()));
                        runtime.verifier_terminal(
                            backend,
                            commitment,
                            point,
                            value,
                            receipt.clone(),
                            receipt.clone(),
                        )?;
                        Ok(receipt)
                    }
                }
            })();
            match result {
                Ok(receipt) => {
                    // Same framing as append, without recursion. All fields precede
                    // the next caller message/challenge and any outer serialization.
                    self.challenger.observe(Scalar::new(1));
                    absorb_bytes(&mut self.challenger, b"zkie-bound-opening-receipt-v1");
                    absorb_bytes(&mut self.challenger, &receipt);
                    runtime.receipt(ReceiptEvent {
                        scope: crate::metrics::scope_path(),
                        trigger: trigger.into(),
                        variables,
                        seconds: started.elapsed().as_secs_f64(),
                    });
                }
                Err(_) => {
                    self.fault = true;
                    runtime.failed();
                }
            }
        }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        if self.runtime.is_some() {
            self.flush_openings("context-end");
        }
        if let Some(runtime) = &self.runtime {
            runtime.context_closed();
        }
    }
}

// Publication-level resources are separate from request receipts and challenges.
thread_local! { static PUBLICATION: RefCell<Option<Arc<dyn Runtime>>> = RefCell::new(None); }
pub struct PublicationScope {
    previous: Option<Arc<dyn Runtime>>,
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl PublicationScope {
    pub fn enter(runtime: Arc<dyn Runtime>) -> Self {
        Self {
            previous: PUBLICATION.with(|s| s.replace(Some(runtime))),
            _not_send: std::marker::PhantomData,
        }
    }
}
impl Drop for PublicationScope {
    fn drop(&mut self) {
        PUBLICATION.with(|s| s.replace(self.previous.take()));
    }
}
impl Backend {
    /// A logical static role, independent of request-local protocol contexts.
    pub fn commit_published_named(
        &self,
        source: &[u8],
        tables: &[Vec<Scalar>],
    ) -> Result<Vec<(Commitment, ProverData)>, Error> {
        if let Some(runtime) = PUBLICATION.with(|s| s.borrow().clone()) {
            return runtime.named_ready(self, source, tables);
        }
        let _scope = Scope::suspend();
        tables
            .iter()
            .map(|t| self.commit(t, &mut self.context()))
            .collect()
    }
}

//! Existing opening events may be deferred only while no later transcript
//! event consumes them. A subsequent append/challenge flushes the original
//! opening in order; terminal openings are handed to the request runtime.
use super::*;
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex, Weak,
    },
};

#[derive(Serialize, Deserialize)]
pub(super) enum Payload {
    Inline(Box<RawProof>),
    Deferred(Vec<u8>),
}
#[derive(Clone)]
pub struct Opening {
    pub(super) payload: Arc<Mutex<Option<Payload>>>,
    fallback: Arc<Mutex<Option<Arc<SerializationBarrier>>>>,
}
impl Opening {
    pub(super) fn pending() -> Self {
        Self {
            payload: Arc::new(Mutex::new(None)),
            fallback: Arc::new(Mutex::new(None)),
        }
    }
    pub(super) fn inline(raw: RawProof) -> Self {
        Self {
            payload: Arc::new(Mutex::new(Some(Payload::Inline(Box::new(raw))))),
            fallback: Arc::new(Mutex::new(None)),
        }
    }
}
impl Serialize for Opening {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let barrier = self
            .fallback
            .lock()
            .map_err(|_| serde::ser::Error::custom("opening barrier lock"))?
            .clone();
        if let Some(barrier) = barrier {
            if !barrier.runtime.finalized() {
                barrier
                    .materialize()
                    .map_err(|_| serde::ser::Error::custom("opening serialization barrier"))?;
            }
        }
        let guard = self
            .payload
            .lock()
            .map_err(|_| serde::ser::Error::custom("opening lock"))?;
        guard
            .as_ref()
            .ok_or_else(|| serde::ser::Error::custom("unresolved opening"))?
            .serialize(s)
    }
}
impl<'de> Deserialize<'de> for Opening {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Self {
            payload: Arc::new(Mutex::new(Some(Payload::deserialize(d)?))),
            fallback: Arc::new(Mutex::new(None)),
        })
    }
}
/// A terminal request can be withdrawn when its proof message is serialized
/// before request finalization. This preserves cross-context message dependencies.
#[derive(Clone)]
pub struct TerminalTicket {
    active: Arc<AtomicBool>,
    barrier: Weak<SerializationBarrier>,
}
impl TerminalTicket {
    pub fn active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }
    pub fn seal(&self) -> Result<(), Error> {
        if let Some(barrier) = self.barrier.upgrade() {
            barrier
                .state
                .lock()
                .map_err(|_| Error::OpeningRejected)?
                .take();
        }
        Ok(())
    }
}
struct BarrierItem {
    backend: Backend,
    data: ProverData,
    point: Vec<Scalar>,
    value: Scalar,
    payload: Weak<Mutex<Option<Payload>>>,
}
struct SerializationBarrier {
    runtime: Arc<dyn Runtime>,
    state: Mutex<Option<(Context, Vec<BarrierItem>)>>,
    active: Arc<AtomicBool>,
}
impl SerializationBarrier {
    fn materialize(&self) -> Result<(), Error> {
        let Some((mut context, items)) = self
            .state
            .lock()
            .map_err(|_| Error::OpeningRejected)?
            .take()
        else {
            return Ok(());
        };
        self.active.store(false, Ordering::Release);
        for item in items {
            let result = item
                .backend
                .open_immediate(item.data, &item.point, &mut context);
            self.runtime.immediate();
            match result {
                Ok((resolved, value)) if value == item.value => {
                    let destination = item.payload.upgrade().ok_or(Error::OpeningRejected)?;
                    *destination.lock().map_err(|_| Error::OpeningRejected)? = resolved
                        .payload
                        .lock()
                        .map_err(|_| Error::OpeningRejected)?
                        .take();
                }
                _ => {
                    self.runtime.failed();
                    return Err(Error::OpeningRejected);
                }
            }
        }
        Ok(())
    }
}

/// Supplied by a request execution context. Core never interprets graph IDs.
pub trait Runtime: Send + Sync {
    fn prover_terminal(
        &self,
        backend: Backend,
        data: ProverData,
        point: Vec<Scalar>,
        value: Scalar,
        origin: Vec<u8>,
        ticket: TerminalTicket,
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
    fn group_ready(&self, shapes: &[batch::Shape]) -> Result<Vec<usize>, Error>;
    fn stacked(&self, shapes: &[batch::Shape]);
    fn finalized(&self) -> bool;
    fn context_opened(&self);
    fn context_closed(&self);
    fn immediate(&self);
    fn failed(&self);
}
thread_local! { static ACTIVE:RefCell<Option<Arc<dyn Runtime>>>=RefCell::new(None); }
pub(super) fn active_runtime() -> Option<Arc<dyn Runtime>> {
    ACTIVE.with(|s| s.borrow().clone())
}
/// The scoped injection is thread-local; contexts retain their own request
/// handle. It never changes process-wide backend resources or another request.
pub struct Scope {
    previous: Option<Arc<dyn Runtime>>,
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl Scope {
    pub fn suspend() -> Self {
        let previous = ACTIVE.with(|s| s.replace(None));
        Self {
            previous,
            _not_send: std::marker::PhantomData,
        }
    }

    pub fn enter(runtime: Arc<dyn Runtime>) -> Self {
        let previous = ACTIVE.with(|s| s.replace(Some(runtime)));
        Self {
            previous,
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
    let mut values = data
        .data
        .table(data.view.as_ref().map_or(0, |v| v.table))
        .poly(0)
        .as_slice()
        .to_vec();
    drop(copy_metric);
    if values.len() != (1usize << point.len()) {
        return Err(Error::InvalidShape);
    }
    let mut size = values.len();
    for &r in point {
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
                .expect("fixed origin encoding");
        self.next_opening += 1;
        origin
    }
    pub(super) fn flush_openings(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        for item in pending {
            let result = match item {
                Pending::Prover {
                    backend,
                    data,
                    point,
                    value,
                    opening,
                    ..
                } => match backend.open_immediate(data, &point, self) {
                    Ok((resolved, got)) if got == value => {
                        match (resolved.payload.lock(), opening.payload.lock()) {
                            (Ok(mut source), Ok(mut destination)) => {
                                *destination = source.take();
                                Ok(())
                            }
                            _ => Err(Error::OpeningRejected),
                        }
                    }
                    _ => Err(Error::OpeningRejected),
                },
                Pending::Verifier {
                    backend,
                    commitment,
                    point,
                    value,
                    opening,
                    ..
                } => backend.verify_immediate(&commitment, &point, &value, &opening, self),
            };
            if let Some(runtime) = &self.runtime {
                runtime.immediate();
                if result.is_err() {
                    runtime.failed();
                }
            }
            if result.is_err() {
                self.fault = true;
            }
        }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        let Some(runtime) = self.runtime.clone() else {
            return;
        };
        let items = pending
            .iter()
            .filter_map(|item| match item {
                Pending::Prover {
                    backend,
                    data,
                    point,
                    value,
                    opening,
                    ..
                } => Some(BarrierItem {
                    backend: backend.clone(),
                    data: data.clone(),
                    point: point.clone(),
                    value: *value,
                    payload: Arc::downgrade(&opening.payload),
                }),
                _ => None,
            })
            .collect::<Vec<_>>();
        let barrier = (!items.is_empty()).then(|| {
            Arc::new(SerializationBarrier {
                runtime: runtime.clone(),
                active: Arc::new(AtomicBool::new(true)),
                state: Mutex::new(Some((
                    Context {
                        challenger: self.challenger.clone(),
                        params: self.params.clone(),
                        binding: self.binding.clone(),
                        bound_commitments: self.bound_commitments.clone(),
                        runtime: None,
                        pending: Vec::new(),
                        next_opening: self.next_opening,
                        fault: self.fault,
                    },
                    items,
                ))),
            })
        });
        for item in pending {
            let result = match item {
                Pending::Prover {
                    backend,
                    data,
                    point,
                    value,
                    origin,
                    opening,
                } => {
                    let Some(barrier) = &barrier else {
                        runtime.failed();
                        continue;
                    };
                    let ticket = TerminalTicket {
                        active: barrier.active.clone(),
                        barrier: Arc::downgrade(barrier),
                    };
                    match runtime.prover_terminal(backend, data, point, value, origin, ticket) {
                        Ok(reference) => match (opening.payload.lock(), opening.fallback.lock()) {
                            (Ok(mut payload), Ok(mut fallback)) => {
                                *payload = Some(Payload::Deferred(reference));
                                *fallback = Some(barrier.clone());
                                Ok(())
                            }
                            _ => Err(Error::OpeningRejected),
                        },
                        Err(e) => Err(e),
                    }
                }
                Pending::Verifier {
                    backend,
                    commitment,
                    point,
                    value,
                    origin,
                    opening,
                } => {
                    let reference =
                        opening
                            .payload
                            .lock()
                            .ok()
                            .and_then(|payload| match payload.as_ref() {
                                Some(Payload::Deferred(reference)) => Some(reference.clone()),
                                _ => None,
                            });
                    if let Some(reference) = reference {
                        runtime
                            .verifier_terminal(backend, commitment, point, value, origin, reference)
                    } else {
                        let result =
                            backend.verify_immediate(&commitment, &point, &value, &opening, self);
                        runtime.immediate();
                        result
                    }
                }
            };
            if result.is_err() {
                runtime.failed();
            }
        }
        runtime.context_closed();
    }
}

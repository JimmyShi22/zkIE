//! Existing opening events may be deferred only while no later transcript
//! event consumes them. A subsequent append/challenge flushes the original
//! opening in order; terminal openings are handed to the request runtime.
use super::*;
use serde::{Deserialize, Serialize};
use std::{cell::RefCell, sync::Mutex};

#[derive(Serialize, Deserialize)]
pub(super) enum Payload {
    Inline(Box<RawProof>),
    Deferred(Vec<u8>),
}
#[derive(Clone)]
pub struct Opening {
    pub(super) payload: Arc<Mutex<Option<Payload>>>,
}
impl Opening {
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
        })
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
        if let Some(runtime) = &self.runtime {
            for item in pending {
                let result = match item {
                    Pending::Prover {
                        backend,
                        data,
                        point,
                        value,
                        origin,
                        opening,
                    } => match runtime.prover_terminal(backend, data, point, value, origin) {
                        Ok(reference) => match opening.payload.lock() {
                            Ok(mut destination) => {
                                *destination = Some(Payload::Deferred(reference));
                                Ok(())
                            }
                            Err(_) => Err(Error::OpeningRejected),
                        },
                        Err(e) => Err(e),
                    },
                    Pending::Verifier {
                        backend,
                        commitment,
                        point,
                        value,
                        origin,
                        opening,
                    } => match opening.payload.lock().unwrap().as_ref() {
                        Some(Payload::Deferred(reference)) => runtime.verifier_terminal(
                            backend,
                            commitment,
                            point,
                            value,
                            origin,
                            reference.clone(),
                        ),
                        _ => Err(Error::OpeningRejected),
                    },
                };
                if result.is_err() {
                    runtime.failed();
                }
            }
            runtime.context_closed();
        }
    }
}

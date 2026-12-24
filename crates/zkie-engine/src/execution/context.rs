//! Request-scoped integer execution contexts. Equality is exact, not a hash
//! comparison. The caller must encode every relevant request field canonically.
//! Reuse does not establish the proof relation or authenticate commitments.

use zkie_graph::numeric::contract::ProofDagId;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestKey {
    pub dag: ProofDagId,
    pub static_commitments: Vec<u8>,
    pub input: Vec<u8>,
    pub parameters: Vec<u8>,
    pub randomness: Vec<u8>,
    pub segment_state: Vec<u8>,
}

pub struct Context<O, W> {
    key: RequestKey,
    output: O,
    witness: W,
}
impl<O, W> Context<O, W> {
    /// Witnesses are produced by the compute closure, never inserted by a
    /// separate hint API. Runtime proof correctness remains independently
    /// checked by the verifier.
    pub(crate) fn compute<E>(
        key: RequestKey,
        compute: impl FnOnce() -> Result<(O, W), E>,
    ) -> Result<Self, E> {
        let (output, witness) = compute()?;
        Ok(Self {
            key,
            output,
            witness,
        })
    }
    pub fn for_request(&self, key: &RequestKey) -> Option<(&O, &W)> {
        if &self.key == key {
            Some((&self.output, &self.witness))
        } else {
            None
        }
    }
}

/// A mismatched context is never reused; the fallback must perform a full
/// compute. Errors are returned without caching a partial result.
pub(crate) fn reuse_or_compute<'a, O, W, E>(
    key: RequestKey,
    context: Option<&'a Context<O, W>>,
    compute: impl FnOnce() -> Result<(O, W), E>,
) -> Result<ContextAccess<'a, O, W>, E> {
    if let Some(ctx) = context {
        if ctx.key == key {
            return Ok(ContextAccess::Reused(ctx));
        }
    }
    Ok(ContextAccess::Computed(Context::compute(key, compute)?))
}
pub(crate) enum ContextAccess<'a, O, W> {
    Reused(&'a Context<O, W>),
    Computed(Context<O, W>),
}
impl<O, W> ContextAccess<'_, O, W> {
    pub(crate) fn values(&self) -> (&O, &W) {
        match self {
            Self::Reused(c) => (&c.output, &c.witness),
            Self::Computed(c) => (&c.output, &c.witness),
        }
    }
    #[cfg(test)]
    pub(crate) fn reused(&self) -> bool {
        matches!(self, Self::Reused(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key() -> RequestKey {
        RequestKey {
            dag: ProofDagId([1; 32]),
            static_commitments: vec![2],
            input: vec![3],
            parameters: vec![4],
            randomness: vec![5],
            segment_state: vec![6],
        }
    }
    #[test]
    fn only_the_exact_request_reuses_computed_context() {
        let k = key();
        let ctx = Context::compute(k.clone(), || -> Result<_, ()> { Ok((7, 8)) }).unwrap();
        let exact = reuse_or_compute(k.clone(), Some(&ctx), || -> Result<(i32, i32), ()> {
            panic!("recomputed")
        })
        .unwrap();
        assert!(exact.reused());
        assert_eq!(exact.values(), (&7, &8));
        let mut variants = Vec::new();
        let mut x = k.clone();
        x.dag.0[0] ^= 1;
        variants.push(x);
        let mut x = k.clone();
        x.static_commitments.push(0);
        variants.push(x);
        let mut x = k.clone();
        x.input.push(0);
        variants.push(x);
        let mut x = k.clone();
        x.parameters.push(0);
        variants.push(x);
        let mut x = k.clone();
        x.randomness.push(0);
        variants.push(x);
        let mut x = k.clone();
        x.segment_state.push(0);
        variants.push(x);
        for v in variants {
            let result =
                reuse_or_compute(v, Some(&ctx), || -> Result<_, ()> { Ok((9, 10)) }).unwrap();
            assert!(!result.reused());
            assert_eq!(result.values(), (&9, &10));
        }
        assert!(matches!(
            reuse_or_compute(k, None::<&Context<i32, i32>>, || Err::<(i32, i32), _>(
                "failed"
            )),
            Err("failed")
        ));
    }
}

#[cfg(test)]
mod model_tests {
    use super::*;
    use crate::Model;
    use std::cell::Cell;
    struct TestModel {
        calls: Cell<usize>,
    }
    impl Model for TestModel {
        type Input = u8;
        type Statement = u8;
        type Output = u8;
        type Witness = u8;
        type Commitments = u8;
        type Proof = u8;
        type Error = ();
        fn commit(&self) -> Result<u8, ()> {
            Ok(3)
        }
        fn request_key(&self, x: &u8, c: &u8) -> Result<RequestKey, ()> {
            Ok(RequestKey {
                dag: ProofDagId([7; 32]),
                static_commitments: vec![*c],
                input: vec![*x],
                parameters: vec![],
                randomness: vec![],
                segment_state: vec![],
            })
        }
        fn compute(&self, x: &u8, _: &u8) -> Result<(u8, u8), ()> {
            self.calls.set(self.calls.get() + 1);
            Ok((x + 1, *x))
        }
        fn prove_witness(
            &self,
            x: &u8,
            _: &u8,
            execution: crate::ProvingInput<'_, u8, u8>,
        ) -> Result<u8, ()> {
            let (y, w) = execution.values();
            if *w != *x || *y != x + 1 {
                return Err(());
            }
            Ok(*y)
        }
        fn verify(&self, statement: &u8, _: &u8, p: &u8) -> Result<(), ()> {
            if statement == p {
                Ok(())
            } else {
                Err(())
            }
        }
    }
    #[test]
    fn model_flow_reuses_only_bound_integer_compute() {
        let m = TestModel {
            calls: Cell::new(0),
        };
        let c = m.commit().unwrap();
        let ctx = m.inference(&5, &c).unwrap();
        let (out, p) = m.prove(&5, &c, Some(&ctx)).unwrap();
        assert_eq!(m.calls.get(), 1);
        assert_eq!(out, 6);
        assert_eq!(m.verify(&6, &c, &p), Ok(()));
        assert_eq!(m.prove(&6, &c, Some(&ctx)).unwrap().0, 7);
        assert_eq!(m.calls.get(), 2);
        assert_eq!(m.prove(&6, &c, None).unwrap().0, 7);
        assert_eq!(m.calls.get(), 3);
    }
}

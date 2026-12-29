//! Observational wrapper around the pinned native challenger. No search or
//! verification algorithm lives here; Engine's installed PCS pool owns workers.
use super::{Perm, Scalar};
use p3_challenger::{
    CanFinalizeDigest, CanObserve, CanSample, CanSampleBits, CanSampleUniformBits,
    DuplexChallenger, FieldChallenger, GrindingChallenger, ResamplingError,
    UniformGrindingChallenger,
};
use p3_field::Field;
type Native = DuplexChallenger<Scalar, Perm, 16, 8>;
#[derive(Clone)]
pub(super) struct MeasuredChallenger(Native);
impl MeasuredChallenger {
    pub(super) fn new(permutation: Perm) -> Self {
        Self(Native::new(permutation))
    }
}
impl<T> CanObserve<T> for MeasuredChallenger
where
    Native: CanObserve<T>,
{
    fn observe(&mut self, value: T) {
        self.0.observe(value);
    }
    fn observe_slice(&mut self, values: &[T])
    where
        T: Clone,
    {
        self.0.observe_slice(values);
    }
}
impl<T> CanSample<T> for MeasuredChallenger
where
    Native: CanSample<T>,
{
    fn sample(&mut self) -> T {
        self.0.sample()
    }
}
impl<T> CanSampleBits<T> for MeasuredChallenger
where
    Native: CanSampleBits<T>,
{
    fn sample_bits(&mut self, bits: usize) -> T {
        self.0.sample_bits(bits)
    }
}
impl<F: Field> FieldChallenger<F> for MeasuredChallenger where Native: FieldChallenger<F> {}
impl<F> CanSampleUniformBits<F> for MeasuredChallenger
where
    Native: CanSampleUniformBits<F>,
{
    fn sample_uniform_bits<const RESAMPLE: bool>(
        &mut self,
        bits: usize,
    ) -> Result<usize, ResamplingError> {
        self.0.sample_uniform_bits::<RESAMPLE>(bits)
    }
}
impl CanFinalizeDigest for MeasuredChallenger {
    type Digest = <Native as CanFinalizeDigest>::Digest;
    fn finalize(self) -> Self::Digest {
        self.0.finalize()
    }
}
fn timers(bits: usize) -> (crate::metrics::Guard, Option<crate::metrics::Guard>) {
    use crate::metrics::{Event, Guard};
    (
        Guard::new(Event::PowGrind),
        (bits > 0).then(|| Guard::new(Event::PowGrindNonzero)),
    )
}
impl GrindingChallenger for MeasuredChallenger {
    type Witness = Scalar;
    fn grind(&mut self, bits: usize) -> Scalar {
        let _timers = timers(bits);
        self.0.grind(bits)
    }
    fn check_witness(&mut self, bits: usize, witness: Scalar) -> bool {
        self.0.check_witness(bits, witness)
    }
}
impl UniformGrindingChallenger for MeasuredChallenger {
    fn grind_uniform(&mut self, bits: usize) -> Scalar {
        let _timers = timers(bits);
        self.0.grind_uniform(bits)
    }
    fn grind_uniform_may_error(&mut self, bits: usize) -> Scalar {
        let _timers = timers(bits);
        self.0.grind_uniform_may_error(bits)
    }
    fn check_witness_uniform(&mut self, bits: usize, witness: Scalar) -> bool {
        self.0.check_witness_uniform(bits, witness)
    }
    fn check_witness_uniform_may_error(&mut self, bits: usize, witness: Scalar) -> bool {
        self.0.check_witness_uniform_may_error(bits, witness)
    }
}
#[cfg(feature = "research-test-hooks")]
impl super::Backend {
    /// Actual native grinding with matched transcript seeds, checked by the
    /// unchanged native verifier; no alternate PoW or transcript semantics.
    pub fn research_grinding_probe(&self, seed: u64, bits: usize) -> Result<(), super::Error> {
        use p3_field::PrimeCharacteristicRing;
        let pool = self
            .pool
            .as_ref()
            .ok_or(super::Error::MissingExecutionResources)?;
        let mut challenger = MeasuredChallenger::new(self.permutation.clone());
        challenger.observe(Scalar::from_u64(seed));
        let before = challenger.clone();
        let witness = pool.install(|| challenger.grind(bits));
        let mut verifier = before.clone();
        assert!(verifier.check_witness(bits, witness));
        let a: Scalar = challenger.sample();
        let b: Scalar = verifier.sample();
        assert_eq!(a, b);
        if bits > 0 {
            let invalid = (0..1024)
                .map(Scalar::from_u64)
                .find(|&x| !before.clone().check_witness(bits, x))
                .expect("invalid fixture witness");
            assert!(!before.clone().check_witness(bits, invalid));
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "research-test-hooks"))]
mod tests {
    use super::*;
    #[test]
    fn native_pow_and_transcript_match_with_one_and_multiple_workers() {
        for threads in [1, 4] {
            let mut b = super::super::Backend::new(super::super::Parameters {
                version: 1,
                num_variables: 5,
                security_bits: 32,
                pow_bits: 10,
            })
            .unwrap();
            b.set_execution_pool(std::sync::Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap(),
            ));
            for bits in [0, 8] {
                b.research_grinding_probe(42, bits).unwrap();
            }
        }
    }
}

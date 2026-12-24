//! Four-phase timing for deterministic Models.
//! A caller owns the expected statement and approved verifier configuration.
use crate::Model;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy)]
pub struct PhaseTimes {
    pub commit: Duration,
    pub inference: Duration,
    /// The explicit inference context is supplied; includes request matching and
    /// any recomputation an individual Model implementation may choose to do.
    pub proving_with_context: Duration,
    pub verification: Duration,
}
#[derive(Debug)]
pub struct Report<O, P, C> {
    pub times: PhaseTimes,
    pub output: O,
    pub proof: P,
    pub commitments: C,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Error<E> {
    Model(E),
    MissingContext,
    OutputMismatch,
}

/// The caller supplies its expected statement, public commitment projection,
/// and a separately constructed verifier with an independently approved graph.
/// The helper measures the
/// actual Model interface; successful return is not a security certification.
pub fn run<M, N, P>(
    prover: &M,
    verifier: &N,
    input: &M::Input,
    expected: &M::Statement,
    publicize: P,
) -> Result<Report<M::Output, M::Proof, M::Commitments>, Error<M::Error>>
where
    M: Model,
    M::Output: PartialEq,
    N: Model<
        Statement = M::Statement,
        Commitments = M::Commitments,
        Proof = M::Proof,
        Error = M::Error,
    >,
    P: FnOnce(&M::Commitments) -> M::Commitments,
{
    let started = Instant::now();
    let commitments = prover.commit().map_err(Error::Model)?;
    let commit = started.elapsed();
    let started = Instant::now();
    let context = prover
        .inference(input, &commitments)
        .map_err(Error::Model)?;
    let inference = started.elapsed();
    let key = prover
        .request_key(input, &commitments)
        .map_err(Error::Model)?;
    let inferred = (*context.for_request(&key).ok_or(Error::MissingContext)?.0).clone();
    let started = Instant::now();
    let (output, proof) = prover
        .prove(input, &commitments, Some(&context))
        .map_err(Error::Model)?;
    let proving_with_context = started.elapsed();
    if output != inferred {
        return Err(Error::OutputMismatch);
    }
    let public = publicize(&commitments);
    let started = Instant::now();
    verifier
        .verify(expected, &public, &proof)
        .map_err(Error::Model)?;
    let verification = started.elapsed();
    Ok(Report {
        times: PhaseTimes {
            commit,
            inference,
            proving_with_context,
            verification,
        },
        output,
        proof,
        commitments,
    })
}

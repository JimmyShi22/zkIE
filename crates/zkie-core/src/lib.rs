//! Cryptographic component boundaries. No protocol implementation is supplied yet.

/// A replaceable source of protocol challenges. Implementations must bind
/// messages before deriving each challenge according to their protocol.
pub trait Transcript {
    type Challenge;
    fn append(&mut self, label: &[u8], message: &[u8]);
    fn challenge(&mut self, label: &[u8]) -> Self::Challenge;
}

/// A replaceable polynomial commitment verifier. A successful opening is only
/// a data-binding check, not proof that a model relation holds.
pub trait OpeningVerifier {
    type Commitment;
    type Point;
    type Value;
    type Opening;
    type Error;
    fn verify_opening(&self, commitment: &Self::Commitment, point: &Self::Point,
        value: &Self::Value, opening: &Self::Opening) -> Result<(), Self::Error>;
}

pub mod multilinear;

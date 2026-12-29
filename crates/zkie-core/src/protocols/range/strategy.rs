//! Instance-selected representations of the same exact offset interval.
//! Uses the existing bit and chunk protocols; no new range relation.
use super::{self as range, chunked};
use crate::{
    pcs::whir::{Backend, Commitment, ProverData},
    protocols::opening::OpeningBoundary,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Strategy {
    Bits,
    Chunks16,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub enum Proof {
    Bits(range::Proof),
    Chunks(chunked::Proof),
}
impl Strategy {
    fn config(self, min: i64, width: u8) -> chunked::Config {
        chunked::Config {
            minimum: min,
            width,
            chunk_bits: 16,
            retain_top_bits: false,
        }
    }
    pub fn register(
        self,
        b: &Backend,
        source: &[u8],
        part: u32,
        x: &[i64],
        min: i64,
        width: u8,
        binding: &[u8],
    ) -> Result<(), &'static str> {
        match self {
            Self::Bits => range::register_prepared_bits(b, source, part, x, min, width),
            Self::Chunks16 => chunked::register(b, self.config(min, width), x, binding),
        }
    }
    pub fn prove(
        self,
        boundary: &impl OpeningBoundary,
        b: &Backend,
        root: &Commitment,
        data: &ProverData,
        x: &[i64],
        min: i64,
        width: u8,
        binding: &[u8],
    ) -> Result<Proof, &'static str> {
        match self {
            Self::Bits => Ok(Proof::Bits(range::prove_bound(
                boundary,
                b,
                root,
                data.clone(),
                x,
                min,
                width,
                binding,
            )?)),
            Self::Chunks16 => Ok(Proof::Chunks(
                chunked::prove(boundary, b, self.config(min, width), root, data, x, binding)?.0,
            )),
        }
    }
    pub fn verify(
        self,
        boundary: &impl OpeningBoundary,
        b: &Backend,
        root: &Commitment,
        min: i64,
        width: u8,
        p: &Proof,
        binding: &[u8],
    ) -> Result<(), &'static str> {
        match (self, p) {
            (Self::Bits, Proof::Bits(p)) => {
                range::verify_bound(boundary, b, root, min, width, p, binding)
            }
            (Self::Chunks16, Proof::Chunks(p)) => {
                chunked::verify(boundary, b, self.config(min, width), root, p, binding)
            }
            _ => Err("range representation mismatch"),
        }
    }
}

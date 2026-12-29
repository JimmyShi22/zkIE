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

#[derive(serde::Serialize, serde::Deserialize)]
pub enum VirtualProof {
    Bits(range::VirtualProof),
    Chunks(chunked::Proof),
}
impl Strategy {
    pub fn register_virtual(
        self,
        b: &Backend,
        x: &[i64],
        min: i64,
        width: u8,
        binding: &[u8],
    ) -> Result<(), &'static str> {
        match self {
            Self::Bits => range::register_virtual_bound(b, x, min, width, binding),
            Self::Chunks16 => chunked::register(b, self.config(min, width), x, binding),
        }
    }
    pub fn prove_virtual(
        self,
        boundary: &impl OpeningBoundary,
        b: &Backend,
        x: &[i64],
        min: i64,
        width: u8,
        binding: &[u8],
    ) -> Result<(VirtualProof, crate::protocols::multipoint::Evaluation), &'static str> {
        match self {
            Self::Bits => {
                let (p, c) = range::prove_virtual_bound(boundary, b, x, min, width, binding)?;
                Ok((VirtualProof::Bits(p), c))
            }
            Self::Chunks16 => {
                let (p, c) =
                    chunked::prove_virtual(boundary, b, self.config(min, width), x, binding)?;
                Ok((VirtualProof::Chunks(p), c))
            }
        }
    }
    pub fn verify_virtual(
        self,
        boundary: &impl OpeningBoundary,
        b: &Backend,
        min: i64,
        width: u8,
        p: &VirtualProof,
        binding: &[u8],
    ) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
        match (self, p) {
            (Self::Bits, VirtualProof::Bits(p)) => {
                range::verify_virtual_bound(boundary, b, min, width, p, binding)
            }
            (Self::Chunks16, VirtualProof::Chunks(p)) => {
                chunked::verify_virtual(boundary, b, self.config(min, width), p, binding)
            }
            _ => Err("virtual range representation"),
        }
    }
}

pub fn column_binding(
    source: &[u8],
    part: u32,
    min: i64,
    width: u8,
) -> Result<Vec<u8>, &'static str> {
    bincode::serialize(&(b"prepared-range-column-v1", source, part, min, width))
        .map_err(|_| "range binding")
}

#[cfg(feature = "research-test-hooks")]
impl VirtualProof {
    pub fn research_wrong_value(&mut self) {
        match self {
            Self::Bits(p) => p.research_wrong_value(),
            Self::Chunks(p) => p.research_wrong_value(),
        }
    }
}

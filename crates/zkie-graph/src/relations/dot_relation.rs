//! Graph opening adapter for the fixed-size dot product protocol.
use zkie_core::pcs::whir::{Backend,Scalar};
use zkie_core::protocols::dot_product as core;
use crate::data_node::GraphBoundary;
pub use core::{Statement,Data,Proof};
pub fn prove(b:&Backend,s:&Statement,d:&Data,l:&[Scalar],r:&[Scalar])->Result<Proof,&'static str>{core::prove(&GraphBoundary,b,s,d,l,r)}
pub fn verify(b:&Backend,s:&Statement,p:&Proof)->Result<(),&'static str>{core::verify(&GraphBoundary,b,s,p)}

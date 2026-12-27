//! Caller-owned commitment opening boundary used by protocol components.
use crate::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
/// The outer layer supplies authenticated static and dynamic opening boundaries.
#[derive(Clone, Copy)]
pub enum OpeningRole {
    Static,
    Dynamic,
}
pub trait OpeningBoundary {
    fn open(
        &self,
        backend: &Backend,
        role: OpeningRole,
        root: &Commitment,
        data: ProverData,
        point: &Vec<Scalar>,
        ctx: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str>;
    fn verify(
        &self,
        backend: &Backend,
        role: OpeningRole,
        root: &Commitment,
        point: &Vec<Scalar>,
        value: &Scalar,
        opening: &Opening,
        ctx: &mut Context,
    ) -> Result<(), &'static str>;
}

//! Reusable terminal operations. Virtual equality is not an authentication:
//! the upstream claim must already be verified by a reviewed proof path.
pub mod affine_adapter;
pub mod dot_adapter;
pub mod dot_product_direct;
pub mod linear512;
pub mod lookup_adapter;
pub mod product512;
pub mod product_adapter;
pub mod projection_adapter;
pub mod range_adapter;
pub mod repeated;
use crate::{Claim, DataKind};
use zkie_core::{OpeningProver, OpeningVerifier};

/// Root is supplied by the verifier for Static/Dynamic, not by the proof.
pub struct DataNode<C> {
    pub kind: DataKind,
    pub expected_root: Option<C>,
}
pub enum DataProof<O> {
    Opening(O),
    Virtual,
}
#[derive(Debug, Eq, PartialEq)]
pub enum Error<E> {
    KindMismatch,
    MissingRoot,
    UnexpectedData,
    MissingData,
    ClaimMismatch,
    Backend(E),
}
impl<C> DataNode<C> {
    pub fn new(kind: DataKind, root: Option<C>) -> Result<Self, Error<()>> {
        if (kind == DataKind::Virtual) != root.is_none() {
            return Err(Error::KindMismatch);
        }
        Ok(Self {
            kind,
            expected_root: root,
        })
    }
    /// Forward an unverified claim unchanged; authentication remains with the producer and terminals.
    pub fn forward_virtual<P: Clone, V: Clone>(
        &self,
        claim: &Claim<P, V>,
    ) -> Result<Claim<P, V>, Error<()>> {
        if self.kind != DataKind::Virtual {
            return Err(Error::KindMismatch);
        }
        Ok(claim.clone())
    }
    /// A virtual node only propagates an existing claim; the engine must bind
    /// it to the already-verified producer and consumer relations.
    pub fn prove<P>(
        &self,
        pcs: &P,
        data: Option<P::ProverData>,
        claim: &Claim<P::Point, P::Value>,
        context: &mut P::Context,
    ) -> Result<DataProof<P::Opening>, Error<P::Error>>
    where
        P: OpeningProver<Commitment = C>,
        P::Value: PartialEq,
    {
        match self.kind {
            DataKind::Virtual => {
                if data.is_some() {
                    Err(Error::UnexpectedData)
                } else {
                    Ok(DataProof::Virtual)
                }
            }
            DataKind::Static | DataKind::Dynamic => {
                if self.expected_root.is_none() {
                    return Err(Error::MissingRoot);
                }
                let (opening, value) = pcs
                    .prove_opening(data.ok_or(Error::MissingData)?, &claim.point, context)
                    .map_err(Error::Backend)?;
                if value != claim.value {
                    return Err(Error::ClaimMismatch);
                }
                Ok(DataProof::Opening(opening))
            }
        }
    }
    /// Open a committed data node and return its authenticated evaluation.
    /// The verifier must still check the returned opening against this root.
    pub fn open<P>(
        &self,
        pcs: &P,
        data: P::ProverData,
        point: &P::Point,
        context: &mut P::Context,
    ) -> Result<(P::Opening, P::Value), Error<P::Error>>
    where
        P: OpeningProver<Commitment = C>,
    {
        if self.kind == DataKind::Virtual {
            return Err(Error::KindMismatch);
        }
        if self.expected_root.is_none() {
            return Err(Error::MissingRoot);
        }
        pcs.prove_opening(data, point, context)
            .map_err(Error::Backend)
    }
    /// Authenticate a committed terminal against this verifier-owned root.
    pub fn verify_committed<V>(
        &self,
        pcs: &V,
        claim: &Claim<V::Point, V::Value>,
        opening: &V::Opening,
        context: &mut V::Context,
    ) -> Result<(), Error<V::Error>>
    where
        V: OpeningVerifier<Commitment = C>,
    {
        if self.kind == DataKind::Virtual {
            return Err(Error::KindMismatch);
        }
        pcs.verify_opening(
            self.expected_root.as_ref().ok_or(Error::MissingRoot)?,
            &claim.point,
            &claim.value,
            opening,
            context,
        )
        .map_err(Error::Backend)
    }
    pub fn verify<V>(
        &self,
        pcs: &V,
        claim: &Claim<V::Point, V::Value>,
        proof: &DataProof<V::Opening>,
        verified_upstream: Option<&Claim<V::Point, V::Value>>,
        context: &mut V::Context,
    ) -> Result<(), Error<V::Error>>
    where
        V: OpeningVerifier<Commitment = C>,
        V::Point: PartialEq,
        V::Value: PartialEq,
    {
        match (self.kind, proof) {
            (DataKind::Virtual, DataProof::Virtual) => {
                let up = verified_upstream.ok_or(Error::MissingData)?;
                if up.point != claim.point || up.value != claim.value {
                    return Err(Error::ClaimMismatch);
                }
                Ok(())
            }
            (DataKind::Static | DataKind::Dynamic, DataProof::Opening(opening)) => {
                if verified_upstream.is_some() {
                    return Err(Error::UnexpectedData);
                }
                pcs.verify_opening(
                    self.expected_root.as_ref().ok_or(Error::MissingRoot)?,
                    &claim.point,
                    &claim.value,
                    opening,
                    context,
                )
                .map_err(Error::Backend)
            }
            _ => Err(Error::KindMismatch),
        }
    }
}

/// Research-component adapter: use the same DataNode opening boundary for
/// both static and dynamic WHIR commitments.
pub fn whir_open(
    b: &zkie_core::pcs::whir::Backend,
    kind: DataKind,
    root: &zkie_core::pcs::whir::Commitment,
    data: zkie_core::pcs::whir::ProverData,
    point: &Vec<zkie_core::pcs::whir::Scalar>,
    ctx: &mut zkie_core::pcs::whir::Context,
) -> Result<(zkie_core::pcs::whir::Opening, zkie_core::pcs::whir::Scalar), &'static str> {
    let node = DataNode::new(kind, Some(root.clone())).map_err(|_| "data node")?;
    node.open(b, data, point, ctx).map_err(|_| "data opening")
}
pub fn whir_verify(
    b: &zkie_core::pcs::whir::Backend,
    kind: DataKind,
    root: &zkie_core::pcs::whir::Commitment,
    point: &Vec<zkie_core::pcs::whir::Scalar>,
    value: &zkie_core::pcs::whir::Scalar,
    opening: &zkie_core::pcs::whir::Opening,
    ctx: &mut zkie_core::pcs::whir::Context,
) -> Result<(), &'static str> {
    let node = DataNode::new(kind, Some(root.clone())).map_err(|_| "data node")?;
    let claim = crate::Claim {
        point: point.clone(),
        value: *value,
    };
    node.verify_committed(b, &claim, opening, ctx)
        .map_err(|_| "data opening")?;
    Ok(())
}

// Shared adapter keeps graph opening audits outside reusable Core protocols.
use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
use zkie_core::protocols::opening::{OpeningBoundary, OpeningRole};
pub(crate) struct GraphBoundary;
fn kind(role: OpeningRole) -> DataKind {
    match role {
        OpeningRole::Static => DataKind::Static,
        OpeningRole::Dynamic => DataKind::Dynamic,
    }
}
impl OpeningBoundary for GraphBoundary {
    fn open(
        &self,
        b: &Backend,
        role: OpeningRole,
        root: &Commitment,
        data: ProverData,
        p: &Vec<Scalar>,
        ctx: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        whir_open(b, kind(role), root, data, p, ctx)
    }
    fn verify(
        &self,
        b: &Backend,
        role: OpeningRole,
        root: &Commitment,
        p: &Vec<Scalar>,
        value: &Scalar,
        opening: &Opening,
        ctx: &mut Context,
    ) -> Result<(), &'static str> {
        whir_verify(b, kind(role), root, p, value, opening, ctx)
    }
}

pub(crate) mod virtual_data;

pub(crate) mod deferred;
pub(crate) mod dynamic_data;
pub(crate) mod native_terminal;
pub(crate) mod public_constant;

pub(crate) mod static_data;

pub(crate) mod static_opening;

pub use deferred::DeferredTerminal;
pub use dynamic_data::Terminal;
pub use native_terminal::NativeTerminal;
pub use public_constant::PublicConstant;
pub use static_data::StaticTerminal;
pub use virtual_data::Virtual;

pub mod tensor_view;

pub mod shape;

pub mod public_tensor;

pub mod claim_bridge;

pub mod chunk_claim;

pub mod bounded_claim;

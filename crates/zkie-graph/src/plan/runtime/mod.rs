//! Restricted verifier-configured proof trees with shared committed terminals. This is a POC,
//! not a general claim aggregation, routing, serialization, or privacy scheme.
//! V2 binds each terminal opening role and index and stores a list of openings;
//! it is intentionally incompatible with the earlier V1 proof/transcript.
pub(crate) use crate::plan::execution::{ExecutableNode, Phase, Program, Slot};
pub(crate) use crate::{Claim, Direction, Edge, EdgeKind, Graph, NodeKind, Port, PortId};
pub(crate) use std::{
    any::Any,
    collections::{HashMap, HashSet},
    rc::Rc,
};
pub(crate) use zkie_core::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, ProverData, Scalar,
};
pub(crate) use zkie_core::{protocols::sumcheck::sumcheck::Field, Transcript};

mod state;
use crate::node::{DeferredTerminal, NativeTerminal, PublicConstant, StaticTerminal, Terminal};
pub(crate) use state::{bind_pair, bind_slot, eval, C};
pub use state::{Item, Relation, State, Witness};
mod execution;
pub(crate) use execution::{Adapter, BatchedProof, ComputeNode, Skipped};
pub use execution::{ComputeState, ComputedTrace};
mod plan;
use crate::claim::serialization;
pub use plan::Plan;
pub use serialization::Proof;
#[cfg(test)]
#[cfg(feature = "legacy-research")]
mod tests;

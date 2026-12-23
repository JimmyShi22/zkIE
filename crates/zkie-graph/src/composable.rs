//! Restricted verifier-configured proof trees with shared committed terminals. This is a POC,
//! not a general claim aggregation, routing, serialization, or privacy scheme.
//! V2 binds each terminal opening role and index and stores a list of openings;
//! it is intentionally incompatible with the earlier V1 proof/transcript.
use std::{any::Any, collections::{HashMap, HashSet}, rc::Rc};
use crate::{Claim,Direction,Edge,EdgeKind,Graph,NodeKind,Port,PortId};
use crate::executable::{ExecutableNode,Phase,Program,Slot};
use crate::data_node::{DataNode,DataProof,Precision};
use crate::DataKind;
use zkie_core::{Transcript, mul_reduction, sumcheck::Field};
use zkie_core::pcs::whir::{Backend,Commitment,Context,GoldilocksSumcheckField as F,Opening,ProverData,Scalar};


// These files share one module so relation proof types and the existing wire
// encoding remain unchanged. Public access continues through composable.
include!("composable/state.rs");
include!("composable/operator/add.rs");
include!("composable/operator/subtract.rs");
include!("composable/operator/multiply.rs");
include!("composable/operator/broadcast_sum.rs");
include!("composable/operator/static_opening.rs");
include!("composable/operator/gelu.rs");
include!("composable/operator/exponential.rs");
include!("composable/operator/integer_sqrt.rs");
include!("composable/operator/rounded_division.rs");
include!("composable/operator/bit_permutation.rs");
include!("composable/operator/sum_bit.rs");
include!("composable/operator/broadcast_bit.rs");
include!("composable/operator/pair_max.rs");
include!("composable/operator/guarded_select.rs");
include!("composable/data/virtual_data.rs");
include!("composable/data/dynamic_data.rs");
include!("composable/data/static_data.rs");
include!("composable/execution.rs");
include!("composable/plan.rs");
include!("composable/serialization.rs");
include!("composable/tests.rs");

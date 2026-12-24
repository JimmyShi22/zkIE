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


#[path = "composable/state.rs"] mod state;
pub use state::{Item,Relation,Witness,State};
use state::{C,bind_slot,bind_pair,eval};
#[path = "composable/operator/add.rs"]
pub(crate) mod add;
pub use add::Add;
#[path = "composable/operator/subtract.rs"]
mod subtract;
pub use subtract::Sub;
#[path = "composable/operator/multiply.rs"]
pub(crate) mod multiply;
pub use multiply::Mul;
use multiply::MulProof;
#[path = "composable/operator/broadcast_sum.rs"]
mod broadcast_sum;
pub use broadcast_sum::BroadcastSum;
use broadcast_sum::BroadcastSumProof;
#[path = "composable/operator/static_opening.rs"]
mod static_opening;
use static_opening::{prove_static_port,verify_static_port};
#[path = "composable/operator/gelu.rs"]
mod gelu;
pub use gelu::Gelu;
use gelu::GeluProof;
use gelu::{signed_field,to_signed};
#[path = "composable/operator/exponential.rs"]
mod exponential;
pub use exponential::Q8Exp;
use exponential::Q8ExpProof;
#[path = "composable/operator/integer_sqrt.rs"]
mod integer_sqrt;
pub use integer_sqrt::ISqrt;
use integer_sqrt::ISqrtProof;
#[path = "composable/operator/floor_division.rs"]
mod floor_division;
pub use floor_division::DivFloor;
use floor_division::DivFloorProof;
#[path = "composable/operator/constant_floor.rs"]
mod constant_floor;
pub use constant_floor::ConstantFloor;
use constant_floor::ConstantFloorProof;
#[path = "composable/operator/constant_divisor.rs"]
mod constant_divisor;
pub use constant_divisor::ConstantDivisor;
use constant_divisor::ConstantDivisorProof;
#[path = "composable/operator/rounded_division.rs"]
mod rounded_division;
pub use rounded_division::DivRne;
use rounded_division::DivRneProof;
#[path = "composable/operator/bit_permutation.rs"]
mod bit_permutation;
pub use bit_permutation::BitPermute;
#[path = "composable/operator/sum_bit.rs"]
mod sum_bit;
pub use sum_bit::SumBit;
#[path = "composable/operator/broadcast_bit.rs"]
mod broadcast_bit;
pub use broadcast_bit::BroadcastBit;
#[path = "composable/operator/pair_max.rs"]
mod pair_max;
pub use pair_max::PairMax;
use pair_max::PairMaxProof;
#[path = "composable/operator/guarded_select.rs"]
mod guarded_select;
pub use guarded_select::GuardedSelect;
use guarded_select::GuardProof;
#[path = "composable/data/virtual_data.rs"]
mod virtual_data;
pub use virtual_data::Virtual;
#[path = "composable/data/dynamic_data.rs"]
mod dynamic_data;
pub use dynamic_data::Terminal;
#[path = "composable/data/static_data.rs"]
mod static_data;
pub use static_data::StaticTerminal;
#[path = "composable/execution.rs"] mod execution;
pub use execution::ComputeState;
use execution::{ComputeNode,Adapter,Skipped,BatchedProof};
#[path = "composable/plan.rs"] mod plan;
pub use plan::Plan;
#[path = "composable/serialization.rs"] mod serialization;
pub use serialization::Proof;
#[cfg(test)] #[path = "composable/tests.rs"] mod tests;

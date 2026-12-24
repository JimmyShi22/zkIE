//! Restricted verifier-configured proof trees with shared committed terminals. This is a POC,
//! not a general claim aggregation, routing, serialization, or privacy scheme.
//! V2 binds each terminal opening role and index and stores a list of openings;
//! it is intentionally incompatible with the earlier V1 proof/transcript.
use crate::node::data_node::{DataNode, DataProof, Precision};
use crate::plan::execution::{ExecutableNode, Phase, Program, Slot};
use crate::DataKind;
use crate::{Claim, Direction, Edge, EdgeKind, Graph, NodeKind, Port, PortId};
use std::{
    any::Any,
    collections::{HashMap, HashSet},
    rc::Rc,
};
use zkie_core::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use zkie_core::{mul_reduction, sumcheck::Field, Transcript};

#[path = "state.rs"]
mod state;
use state::{bind_pair, bind_slot, eval, C};
pub use state::{Item, Relation, State, Witness};
#[path = "../../node/op_node/primitive/add.rs"]
pub(crate) mod add;
pub use add::Add;
#[path = "../../node/op_node/primitive/subtract.rs"]
mod subtract;
pub use subtract::Sub;
#[path = "../../node/op_node/primitive/multiply.rs"]
pub(crate) mod multiply;
pub use multiply::Mul;
use multiply::MulProof;
#[path = "../../node/op_node/primitive/broadcast_sum.rs"]
mod broadcast_sum;
pub use broadcast_sum::BroadcastSum;
use broadcast_sum::BroadcastSumProof;
#[path = "../../node/op_node/primitive/static_opening.rs"]
mod static_opening;
use static_opening::{prove_static_port, verify_static_port};
#[path = "../../node/op_node/primitive/gelu.rs"]
mod gelu;
pub use gelu::Gelu;
use gelu::GeluProof;
use gelu::{signed_field, to_signed};
#[path = "../../node/op_node/primitive/exponential.rs"]
mod exponential;
pub use exponential::Q8Exp;
use exponential::Q8ExpProof;
#[path = "../../node/op_node/primitive/integer_sqrt.rs"]
mod integer_sqrt;
pub use integer_sqrt::ISqrt;
use integer_sqrt::ISqrtProof;
#[path = "../../node/op_node/primitive/floor_division.rs"]
mod floor_division;
pub use floor_division::DivFloor;
use floor_division::DivFloorProof;
#[path = "../../node/op_node/primitive/constant_floor.rs"]
mod constant_floor;
pub use constant_floor::ConstantFloor;
use constant_floor::ConstantFloorProof;
#[path = "../../node/op_node/primitive/constant_divisor.rs"]
mod constant_divisor;
pub use constant_divisor::ConstantDivisor;
use constant_divisor::ConstantDivisorProof;
#[path = "../../node/op_node/primitive/rounded_division.rs"]
mod rounded_division;
pub use rounded_division::DivRne;
use rounded_division::DivRneProof;
#[path = "../../node/op_node/primitive/bit_permutation.rs"]
mod bit_permutation;
pub use bit_permutation::BitPermute;
#[path = "../../node/op_node/primitive/sum_bit.rs"]
mod sum_bit;
pub use sum_bit::SumBit;
#[path = "../../node/op_node/primitive/broadcast_bit.rs"]
mod broadcast_bit;
pub use broadcast_bit::BroadcastBit;
#[path = "../../node/op_node/primitive/pair_max.rs"]
mod pair_max;
pub use pair_max::PairMax;
use pair_max::PairMaxProof;
#[path = "../../node/op_node/primitive/guarded_select.rs"]
mod guarded_select;
use guarded_select::GuardProof;
pub use guarded_select::GuardedSelect;
#[path = "../../node/data_node/runtime/virtual_data.rs"]
mod virtual_data;
pub use virtual_data::Virtual;
#[path = "../../node/data_node/runtime/dynamic_data.rs"]
mod dynamic_data;
pub use dynamic_data::Terminal;
#[path = "../../node/data_node/runtime/static_data.rs"]
mod static_data;
pub use static_data::StaticTerminal;
#[path = "../runtime_execution.rs"]
mod execution;
pub use execution::ComputeState;
use execution::{Adapter, BatchedProof, ComputeNode, Skipped};
#[path = "../runtime_plan.rs"]
mod plan;
pub use plan::Plan;
#[path = "../../claim/serialization.rs"]
mod serialization;
pub use serialization::Proof;
#[cfg(test)]
#[path = "tests.rs"]
mod tests;

pub mod config;
pub mod data_node;
pub mod op_node;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct NodeId(pub usize);
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NodeKind {
    Data,
    Op,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DataKind {
    Static,
    Dynamic,
    Virtual,
}

pub use data_node::{
    DeferredTerminal, NativeTerminal, PublicConstant, StaticTerminal, Terminal, Virtual,
};
pub use op_node::{
    add::Add, bit_permutation::BitPermute, broadcast_bit::BroadcastBit,
    broadcast_sum::BroadcastSum, constant_divisor::ConstantDivisor, constant_floor::ConstantFloor,
    floor_division::DivFloor, guarded_select::GuardedSelect, integer_sqrt::ISqrt, multiply::Mul,
    pair_max::PairMax, rounded_division::DivRne, subtract::Sub, sum_bit::SumBit,
};
pub(crate) mod support;

#[cfg(feature = "legacy-research")]
pub use op_node::{exponential::Q8Exp, gelu::Gelu};

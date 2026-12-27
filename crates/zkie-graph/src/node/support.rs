pub(crate) use crate::node::data_node::{
    static_opening::{prove_static_port, verify_static_port},
    DataNode, DataProof,
};

pub(crate) use crate::plan::execution::Slot;
pub(crate) use crate::plan::runtime::{
    bind_pair, bind_slot, eval, ComputeState, Item, Relation, State, C,
};
pub(crate) use crate::{DataKind, NodeKind};
pub(crate) use std::{any::Any, rc::Rc};
pub(crate) use zkie_core::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, Scalar,
};
pub(crate) use zkie_core::{protocols::sumcheck::mul_reduction, Transcript};

pub(crate) fn signed_field(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
pub(crate) fn to_signed(v: Scalar) -> i64 {
    use p3_field::PrimeField64;
    let n = v.as_canonical_u64();
    const P: u64 = 18446744069414584321;
    if n > P / 2 {
        (i128::from(n) - i128::from(P)) as i64
    } else {
        n as i64
    }
}

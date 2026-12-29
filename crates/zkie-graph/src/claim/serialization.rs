use crate::node::op_node::rescale::ExactUpProof;
use crate::node::op_node::wide_floor::WideFloorProof;
use crate::node::op_node::{
    broadcast_sum::BroadcastSumProof, constant_divisor::ConstantDivisorProof,
    constant_floor::ConstantFloorProof, floor_division::DivFloorProof, guarded_select::GuardProof,
    integer_sqrt::ISqrtProof, multiply::MulProof, pair_max::PairMaxProof,
    rounded_division::DivRneProof,
};
#[cfg(feature = "legacy-research")]
use crate::node::op_node::{exponential::Q8ExpProof, gelu::GeluProof};
use crate::node::support::*;
use crate::plan::runtime::{BatchedProof, Skipped};
pub struct Proof {
    pub(crate) items: Vec<Option<Item>>,
}

// Versioned serialization for built-in research relations only.
#[derive(serde::Serialize)]
enum WireItemRef<'a> {
    Pair(&'a (Scalar, Scalar)),
    Mul(&'a MulProof),
    Broadcast(&'a BroadcastSumProof),
    Virtual,
    Openings(&'a Vec<Opening>),
    Multiple(Vec<WireLeafRef<'a>>),
    Gelu(&'a GeluProof),
    Q8Exp(&'a Q8ExpProof),
    ISqrt(&'a ISqrtProof),
    DivRne(&'a DivRneProof),
    PairMax(&'a PairMaxProof),
    Batched(&'a crate::claim::merge::Proof, Box<WireLeafRef<'a>>),
    Guard(&'a GuardProof),
    Skipped,
    DivFloor(&'a DivFloorProof),
    ConstantFloor(&'a ConstantFloorProof),
    ConstantDivisor(&'a ConstantDivisorProof),
    ExactUp(&'a ExactUpProof),
    WideFloor(&'a WideFloorProof),
}
#[derive(serde::Serialize)]
enum WireLeafRef<'a> {
    Pair(&'a (Scalar, Scalar)),
    Mul(&'a MulProof),
    Broadcast(&'a BroadcastSumProof),
    Virtual,
    Openings(&'a Vec<Opening>),
    Gelu(&'a GeluProof),
    Q8Exp(&'a Q8ExpProof),
    ISqrt(&'a ISqrtProof),
    DivRne(&'a DivRneProof),
    PairMax(&'a PairMaxProof),
    Guard(&'a GuardProof),
    DivFloor(&'a DivFloorProof),
    ConstantFloor(&'a ConstantFloorProof),
    ConstantDivisor(&'a ConstantDivisorProof),
    ExactUp(&'a ExactUpProof),
    WideFloor(&'a WideFloorProof),
}
#[derive(serde::Deserialize)]
enum WireLeaf {
    Pair((Scalar, Scalar)),
    Mul(MulProof),
    Broadcast(BroadcastSumProof),
    Virtual,
    Openings(Vec<Opening>),
    Gelu(GeluProof),
    Q8Exp(Q8ExpProof),
    ISqrt(ISqrtProof),
    DivRne(DivRneProof),
    PairMax(PairMaxProof),
    Guard(GuardProof),
    DivFloor(DivFloorProof),
    ConstantFloor(ConstantFloorProof),
    ConstantDivisor(ConstantDivisorProof),
    ExactUp(ExactUpProof),
    WideFloor(WideFloorProof),
}
#[derive(serde::Deserialize)]
enum WireItem {
    Pair((Scalar, Scalar)),
    Mul(MulProof),
    Broadcast(BroadcastSumProof),
    Virtual,
    Openings(Vec<Opening>),
    Multiple(Vec<WireLeaf>),
    Gelu(GeluProof),
    Q8Exp(Q8ExpProof),
    ISqrt(ISqrtProof),
    DivRne(DivRneProof),
    PairMax(PairMaxProof),
    Batched(crate::claim::merge::Proof, Box<WireLeaf>),
    Guard(GuardProof),
    Skipped,
    DivFloor(DivFloorProof),
    ConstantFloor(ConstantFloorProof),
    ConstantDivisor(ConstantDivisorProof),
    ExactUp(ExactUpProof),
    WideFloor(WideFloorProof),
}
impl Proof {
    /// Dedicated envelope for reconstructed openings; v10 remains WideFloor.
    pub const WIRE_VERSION: u32 = 13;
    /// Transport envelope using the shared layout dictionary.
    pub const ARCHIVE_VERSION: u32 = 14;
    /// Debug-only fixtures for functional rejection tests.
    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    pub fn research_omit_item(&mut self, index: usize) -> Result<(), &'static str> {
        let item = self.items.get_mut(index).ok_or("item index")?;
        *item = None;
        Ok(())
    }
    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    pub fn research_replace_item(
        &mut self,
        destination: usize,
        source: usize,
    ) -> Result<(), &'static str> {
        let item = self.items.get(source).cloned().ok_or("source")?;
        *self.items.get_mut(destination).ok_or("destination")? = item;
        Ok(())
    }
    #[cfg(any(debug_assertions, feature = "research-test-hooks"))]
    #[cfg(feature = "legacy-research")]
    pub fn research_replace_intermediate_root(&mut self) -> Result<(), &'static str> {
        fn exp_root(item: &Item) -> Option<Commitment> {
            if let Some(p) = item.as_ref().downcast_ref::<Q8ExpProof>() {
                return Some(p.input_root.clone());
            }
            item.as_ref()
                .downcast_ref::<BatchedProof>()
                .and_then(|p| exp_root(&p.child))
        }
        let source = self
            .items
            .iter()
            .flatten()
            .find_map(exp_root)
            .ok_or("missing exp relation")?;
        for item in self.items.iter_mut().flatten() {
            let Some(value) = Rc::get_mut(item) else {
                continue;
            };
            if value.is::<GeluProof>() {
                value.downcast_mut::<GeluProof>().ok_or("gelu")?.output_root = source.clone();
                return Ok(());
            }
            if let Some(batch) = value.downcast_mut::<BatchedProof>() {
                if let Some(child) = Rc::get_mut(&mut batch.child) {
                    if let Some(gelu) = child.downcast_mut::<GeluProof>() {
                        gelu.output_root = source.clone();
                        return Ok(());
                    }
                }
            }
        }
        Err("missing gelu relation")
    }
    #[cfg(any(test, debug_assertions, feature = "research-test-hooks"))]
    pub fn research_replace_terminal_opening(&mut self) -> Result<(), &'static str> {
        let mut first: Option<Vec<u8>> = None;
        for item in self.items.iter_mut().flatten() {
            if let Some(openings) = item.as_ref().downcast_ref::<Vec<Opening>>() {
                if openings.is_empty() {
                    continue;
                }
                let current = bincode::serialize(&openings[0]).map_err(|_| "opening encode")?;
                if let Some(source) = first.as_ref() {
                    if *source == current {
                        continue;
                    }
                    let mut changed: Vec<Opening> = bincode::deserialize(
                        &bincode::serialize(openings).map_err(|_| "openings encode")?,
                    )
                    .map_err(|_| "openings decode")?;
                    changed[0] = bincode::deserialize(source).map_err(|_| "opening decode")?;
                    *item = Rc::new(changed);
                    return Ok(());
                }
                first = Some(current);
            }
        }
        Err("two different terminal openings required")
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn archive_serialization_sizes(
        bytes: &[u8],
    ) -> Result<zkie_core::serialization_audit::Sizes, &'static str> {
        let proof = zkie_core::pcs::whir::layout::read_current(|| Self::from_archive_bytes(bytes))?;
        proof.with_wire(|(_, items)| {
            zkie_core::serialization_audit::measure(&(Self::ARCHIVE_VERSION, items), None)
                .map_err(|_| "graph archive accounting")
        })
    }
    pub(crate) fn archive_bytes(&self) -> Result<Vec<u8>, &'static str> {
        if !zkie_core::pcs::whir::layout::active() {
            return Err("missing layout archive");
        }
        self.with_wire(|(_, items)| {
            let mut bytes = Vec::new();
            bincode::serialize_into(&mut bytes, &(Self::ARCHIVE_VERSION, items))
                .map_err(|_| "graph archive encoding")?;
            Ok(bytes)
        })
    }
    pub(crate) fn from_archive_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if !zkie_core::pcs::whir::layout::active() {
            return Err("missing layout archive");
        }
        zkie_core::pcs::whir::deferred::with_current_opening_decoding(|| {
            Self::decode_wire_version(bytes, false, Self::ARCHIVE_VERSION)
        })
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        use bincode::Options;
        self.with_wire(|wire| {
            bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(64 * 1024 * 1024)
                .serialize(wire)
                .map_err(|_| "proof encoding")
        })
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn serialization_sizes(
        &self,
    ) -> Result<zkie_core::serialization_audit::Sizes, &'static str> {
        self.with_wire(|wire| {
            zkie_core::serialization_audit::measure(wire, None).map_err(|_| "proof accounting")
        })
    }
    fn with_wire<R>(
        &self,
        f: impl FnOnce(&(u32, Vec<Option<WireItemRef<'_>>>)) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        self.with_wire_mode(false, f)
    }
    fn with_wire_mode<R>(
        &self,
        legacy: bool,
        f: impl FnOnce(&(u32, Vec<Option<WireItemRef<'_>>>)) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        fn leaf(item: &Item) -> Result<WireLeafRef<'_>, &'static str> {
            match encode(item)? {
                WireItemRef::Pair(v) => Ok(WireLeafRef::Pair(v)),
                WireItemRef::Mul(v) => Ok(WireLeafRef::Mul(v)),
                WireItemRef::Broadcast(v) => Ok(WireLeafRef::Broadcast(v)),
                WireItemRef::Virtual => Ok(WireLeafRef::Virtual),
                WireItemRef::Openings(v) => Ok(WireLeafRef::Openings(v)),
                WireItemRef::Gelu(v) => Ok(WireLeafRef::Gelu(v)),
                WireItemRef::Q8Exp(v) => Ok(WireLeafRef::Q8Exp(v)),
                WireItemRef::ISqrt(v) => Ok(WireLeafRef::ISqrt(v)),
                WireItemRef::DivRne(v) => Ok(WireLeafRef::DivRne(v)),
                WireItemRef::PairMax(v) => Ok(WireLeafRef::PairMax(v)),
                WireItemRef::Guard(v) => Ok(WireLeafRef::Guard(v)),
                WireItemRef::DivFloor(v) => Ok(WireLeafRef::DivFloor(v)),
                WireItemRef::ConstantFloor(v) => Ok(WireLeafRef::ConstantFloor(v)),
                WireItemRef::ConstantDivisor(v) => Ok(WireLeafRef::ConstantDivisor(v)),
                WireItemRef::ExactUp(v) => Ok(WireLeafRef::ExactUp(v)),
                WireItemRef::WideFloor(v) => Ok(WireLeafRef::WideFloor(v)),
                WireItemRef::Multiple(_) | WireItemRef::Batched(_, _) | WireItemRef::Skipped => {
                    Err("nested proof items")
                }
            }
        }
        fn encode(item: &Item) -> Result<WireItemRef<'_>, &'static str> {
            let v = item.as_ref();
            if let Some(x) = v.downcast_ref::<(Scalar, Scalar)>() {
                Ok(WireItemRef::Pair(x))
            } else if let Some(x) = v.downcast_ref::<MulProof>() {
                Ok(WireItemRef::Mul(x))
            } else if let Some(x) = v.downcast_ref::<BroadcastSumProof>() {
                Ok(WireItemRef::Broadcast(x))
            } else if v.is::<()>() {
                Ok(WireItemRef::Virtual)
            } else if let Some(x) = v.downcast_ref::<Vec<Opening>>() {
                Ok(WireItemRef::Openings(x))
            } else if let Some(x) = v.downcast_ref::<GeluProof>() {
                Ok(WireItemRef::Gelu(x))
            } else if let Some(x) = v.downcast_ref::<Q8ExpProof>() {
                Ok(WireItemRef::Q8Exp(x))
            } else if let Some(x) = v.downcast_ref::<ISqrtProof>() {
                Ok(WireItemRef::ISqrt(x))
            } else if let Some(x) = v.downcast_ref::<DivRneProof>() {
                Ok(WireItemRef::DivRne(x))
            } else if let Some(x) = v.downcast_ref::<DivFloorProof>() {
                Ok(WireItemRef::DivFloor(x))
            } else if let Some(x) = v.downcast_ref::<ConstantFloorProof>() {
                Ok(WireItemRef::ConstantFloor(x))
            } else if let Some(x) = v.downcast_ref::<ConstantDivisorProof>() {
                Ok(WireItemRef::ConstantDivisor(x))
            } else if let Some(x) = v.downcast_ref::<WideFloorProof>() {
                Ok(WireItemRef::WideFloor(x))
            } else if let Some(x) = v.downcast_ref::<ExactUpProof>() {
                Ok(WireItemRef::ExactUp(x))
            } else if let Some(x) = v.downcast_ref::<PairMaxProof>() {
                Ok(WireItemRef::PairMax(x))
            } else if let Some(x) = v.downcast_ref::<GuardProof>() {
                Ok(WireItemRef::Guard(x))
            } else if v.is::<Skipped>() {
                Ok(WireItemRef::Skipped)
            } else if let Some(x) = v.downcast_ref::<BatchedProof>() {
                Ok(WireItemRef::Batched(&x.merge, Box::new(leaf(&x.child)?)))
            } else if let Some(x) = v.downcast_ref::<Vec<Item>>() {
                Ok(WireItemRef::Multiple(
                    x.iter().map(leaf).collect::<Result<_, _>>()?,
                ))
            } else {
                Err("unsupported proof item")
            }
        }
        let items: Vec<_> = self
            .items
            .iter()
            .map(|v| v.as_ref().map(encode).transpose())
            .collect::<Result<_, _>>()?;
        let version = if items.iter().any(|v| match v {
            Some(WireItemRef::WideFloor(_)) => true,
            Some(WireItemRef::Batched(_, child)) => {
                matches!(child.as_ref(), WireLeafRef::WideFloor(_))
            }
            Some(WireItemRef::Multiple(leaves)) => leaves
                .iter()
                .any(|x| matches!(x, WireLeafRef::WideFloor(_))),
            _ => false,
        }) {
            10u32
        } else if items.iter().any(|v| match v {
            Some(WireItemRef::ExactUp(_)) => true,
            Some(WireItemRef::Batched(_, child)) => {
                matches!(child.as_ref(), WireLeafRef::ExactUp(_))
            }
            Some(WireItemRef::Multiple(leaves)) => {
                leaves.iter().any(|x| matches!(x, WireLeafRef::ExactUp(_)))
            }
            _ => false,
        }) {
            9u32
        } else if items.iter().any(|v| match v {
            Some(WireItemRef::ConstantDivisor(_)) => true,
            Some(WireItemRef::Batched(_, child)) => {
                matches!(child.as_ref(), WireLeafRef::ConstantDivisor(_))
            }
            Some(WireItemRef::Multiple(leaves)) => leaves
                .iter()
                .any(|x| matches!(x, WireLeafRef::ConstantDivisor(_))),
            _ => false,
        }) {
            8u32
        } else if items.iter().any(|v| match v {
            Some(WireItemRef::ConstantFloor(_)) => true,
            Some(WireItemRef::Batched(_, child)) => {
                matches!(child.as_ref(), WireLeafRef::ConstantFloor(_))
            }
            Some(WireItemRef::Multiple(leaves)) => leaves
                .iter()
                .any(|x| matches!(x, WireLeafRef::ConstantFloor(_))),
            _ => false,
        }) {
            7u32
        } else if items.iter().any(|v| match v {
            Some(WireItemRef::DivFloor(_)) => true,
            Some(WireItemRef::Batched(_, child)) => {
                matches!(child.as_ref(), WireLeafRef::DivFloor(_))
            }
            Some(WireItemRef::Multiple(leaves)) => {
                leaves.iter().any(|x| matches!(x, WireLeafRef::DivFloor(_)))
            }
            _ => false,
        }) {
            6u32
        } else if items.iter().any(|v| match v {
            Some(WireItemRef::Guard(_)) | Some(WireItemRef::Skipped) => true,
            Some(WireItemRef::Batched(_, child)) => matches!(child.as_ref(), WireLeafRef::Guard(_)),
            Some(WireItemRef::Multiple(leaves)) => {
                leaves.iter().any(|x| matches!(x, WireLeafRef::Guard(_)))
            }
            _ => false,
        }) {
            5u32
        } else if items
            .iter()
            .any(|v| matches!(v, Some(WireItemRef::Batched(_, _))))
        {
            4u32
        } else if items.iter().any(|v| match v {
            Some(WireItemRef::Gelu(_))
            | Some(WireItemRef::Q8Exp(_))
            | Some(WireItemRef::ISqrt(_))
            | Some(WireItemRef::DivRne(_))
            | Some(WireItemRef::PairMax(_)) => true,
            Some(WireItemRef::Multiple(leaves)) => leaves.iter().any(|x| {
                matches!(
                    x,
                    WireLeafRef::Gelu(_)
                        | WireLeafRef::Q8Exp(_)
                        | WireLeafRef::ISqrt(_)
                        | WireLeafRef::DivRne(_)
                        | WireLeafRef::PairMax(_)
                )
            }),
            _ => false,
        }) {
            3u32
        } else if items
            .iter()
            .any(|v| matches!(v, Some(WireItemRef::Multiple(_))))
        {
            2u32
        } else {
            1u32
        };
        f(&(if legacy { version } else { Self::WIRE_VERSION }, items))
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        zkie_core::pcs::whir::deferred::with_current_opening_decoding(|| {
            Self::decode_wire(bytes, false)
        })
    }
    /// Read archived graph envelopes only; this is not a production fallback.
    #[cfg(feature = "research-test-hooks")]
    pub fn research_from_legacy_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        zkie_core::pcs::whir::deferred::with_legacy_opening_decoding(|| {
            Self::decode_wire(bytes, true)
        })
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_legacy_serialization_sizes(
        &self,
    ) -> Result<zkie_core::serialization_audit::Sizes, &'static str> {
        zkie_core::serialization_audit::with_legacy_receipts(true, || {
            self.with_wire_mode(true, |wire| {
                zkie_core::serialization_audit::measure(wire, None).map_err(|_| "proof accounting")
            })
        })
    }
    fn decode_wire(bytes: &[u8], legacy: bool) -> Result<Self, &'static str> {
        Self::decode_wire_version(bytes, legacy, Self::WIRE_VERSION)
    }
    fn decode_wire_version(
        bytes: &[u8],
        legacy: bool,
        expected: u32,
    ) -> Result<Self, &'static str> {
        use bincode::Options;
        // Reject the envelope before decoding its potentially nested payload.
        let version = u32::from_le_bytes(
            bytes
                .get(..4)
                .ok_or("proof version")?
                .try_into()
                .map_err(|_| "proof version")?,
        );
        if if legacy {
            !(1..=10).contains(&version)
        } else {
            version != expected
        } {
            return Err("proof version");
        }
        let (version, items): (u32, Vec<Option<WireItem>>) = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(64 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(bytes)
            .map_err(|_| "proof decoding")?;
        if version < 10
            && items.iter().any(|v| match v {
                Some(WireItem::WideFloor(_)) => true,
                Some(WireItem::Batched(_, child)) => {
                    matches!(child.as_ref(), WireLeaf::WideFloor(_))
                }
                Some(WireItem::Multiple(leaves)) => {
                    leaves.iter().any(|x| matches!(x, WireLeaf::WideFloor(_)))
                }
                _ => false,
            })
        {
            return Err("proof version");
        }
        if version < 9
            && items.iter().any(|v| match v {
                Some(WireItem::ExactUp(_)) => true,
                Some(WireItem::Batched(_, child)) => matches!(child.as_ref(), WireLeaf::ExactUp(_)),
                Some(WireItem::Multiple(leaves)) => {
                    leaves.iter().any(|x| matches!(x, WireLeaf::ExactUp(_)))
                }
                _ => false,
            })
        {
            return Err("proof version");
        }
        if version < 8
            && items.iter().any(|v| match v {
                Some(WireItem::ConstantDivisor(_)) => true,
                Some(WireItem::Batched(_, child)) => {
                    matches!(child.as_ref(), WireLeaf::ConstantDivisor(_))
                }
                Some(WireItem::Multiple(leaves)) => leaves
                    .iter()
                    .any(|x| matches!(x, WireLeaf::ConstantDivisor(_))),
                _ => false,
            })
        {
            return Err("proof version");
        }
        if version < 7
            && items.iter().any(|v| match v {
                Some(WireItem::ConstantFloor(_)) => true,
                Some(WireItem::Batched(_, child)) => {
                    matches!(child.as_ref(), WireLeaf::ConstantFloor(_))
                }
                Some(WireItem::Multiple(leaves)) => leaves
                    .iter()
                    .any(|x| matches!(x, WireLeaf::ConstantFloor(_))),
                _ => false,
            })
        {
            return Err("proof version");
        }
        if version < 6
            && items.iter().any(|v| match v {
                Some(WireItem::DivFloor(_)) => true,
                Some(WireItem::Batched(_, child)) => {
                    matches!(child.as_ref(), WireLeaf::DivFloor(_))
                }
                Some(WireItem::Multiple(leaves)) => {
                    leaves.iter().any(|x| matches!(x, WireLeaf::DivFloor(_)))
                }
                _ => false,
            })
        {
            return Err("proof version");
        }
        if version < 5
            && items.iter().any(|v| match v {
                Some(WireItem::Guard(_)) | Some(WireItem::Skipped) => true,
                Some(WireItem::Batched(_, child)) => matches!(child.as_ref(), WireLeaf::Guard(_)),
                Some(WireItem::Multiple(leaves)) => {
                    leaves.iter().any(|x| matches!(x, WireLeaf::Guard(_)))
                }
                _ => false,
            })
        {
            return Err("proof version");
        }
        if version < 4
            && items
                .iter()
                .any(|v| matches!(v, Some(WireItem::Batched(_, _))))
        {
            return Err("proof version");
        }
        if version < 3
            && items.iter().any(|v| match v {
                Some(WireItem::Gelu(_))
                | Some(WireItem::Q8Exp(_))
                | Some(WireItem::ISqrt(_))
                | Some(WireItem::DivRne(_))
                | Some(WireItem::PairMax(_)) => true,
                Some(WireItem::Multiple(leaves)) => leaves.iter().any(|x| {
                    matches!(
                        x,
                        WireLeaf::Gelu(_)
                            | WireLeaf::Q8Exp(_)
                            | WireLeaf::ISqrt(_)
                            | WireLeaf::DivRne(_)
                            | WireLeaf::PairMax(_)
                    )
                }),
                _ => false,
            })
        {
            return Err("proof version");
        }
        if version == 1
            && items
                .iter()
                .any(|v| matches!(v, Some(WireItem::Multiple(_))))
        {
            return Err("proof version");
        }
        fn leaf(v: WireLeaf) -> Item {
            match v {
                WireLeaf::Pair(v) => Rc::new(v),
                WireLeaf::Mul(v) => Rc::new(v),
                WireLeaf::Broadcast(v) => Rc::new(v),
                WireLeaf::Virtual => Rc::new(()),
                WireLeaf::Openings(v) => Rc::new(v),
                WireLeaf::Gelu(v) => Rc::new(v),
                WireLeaf::Q8Exp(v) => Rc::new(v),
                WireLeaf::ISqrt(v) => Rc::new(v),
                WireLeaf::DivRne(v) => Rc::new(v),
                WireLeaf::PairMax(v) => Rc::new(v),
                WireLeaf::Guard(v) => Rc::new(v),
                WireLeaf::DivFloor(v) => Rc::new(v),
                WireLeaf::ConstantFloor(v) => Rc::new(v),
                WireLeaf::ConstantDivisor(v) => Rc::new(v),
                WireLeaf::ExactUp(v) => Rc::new(v),
                WireLeaf::WideFloor(v) => Rc::new(v),
            }
        }
        fn decode(v: WireItem) -> Item {
            match v {
                WireItem::Pair(v) => Rc::new(v),
                WireItem::Mul(v) => Rc::new(v),
                WireItem::Broadcast(v) => Rc::new(v),
                WireItem::Virtual => Rc::new(()),
                WireItem::Openings(v) => Rc::new(v),
                WireItem::Gelu(v) => Rc::new(v),
                WireItem::Q8Exp(v) => Rc::new(v),
                WireItem::ISqrt(v) => Rc::new(v),
                WireItem::DivRne(v) => Rc::new(v),
                WireItem::PairMax(v) => Rc::new(v),
                WireItem::Multiple(v) => Rc::new(v.into_iter().map(leaf).collect::<Vec<Item>>()),
                WireItem::Batched(merge, child) => Rc::new(BatchedProof {
                    merge,
                    child: leaf(*child),
                }),
                WireItem::Guard(v) => Rc::new(v),
                WireItem::Skipped => Rc::new(Skipped),
                WireItem::DivFloor(v) => Rc::new(v),
                WireItem::ConstantFloor(v) => Rc::new(v),
                WireItem::ConstantDivisor(v) => Rc::new(v),
                WireItem::ExactUp(v) => Rc::new(v),
                WireItem::WideFloor(v) => Rc::new(v),
            }
        }
        Ok(Self {
            items: items.into_iter().map(|v| v.map(decode)).collect(),
        })
    }
}

#[cfg(not(feature = "legacy-research"))]
#[derive(serde::Serialize, serde::Deserialize)]
enum DisabledLegacyProof {}
#[cfg(not(feature = "legacy-research"))]
type GeluProof = DisabledLegacyProof;
#[cfg(not(feature = "legacy-research"))]
type Q8ExpProof = DisabledLegacyProof;

#[cfg(test)]
mod wire_format_tests {
    use super::*;

    #[test]
    fn archive_version_constant_matches_actual_envelope() {
        let p = Proof {
            items: vec![None, Some(Rc::new(()) as Item)],
        };
        zkie_core::pcs::whir::layout::collect(|| {
            let bytes = p.archive_bytes()?;
            assert_eq!(&bytes[..4], &Proof::ARCHIVE_VERSION.to_le_bytes());
            assert!(Proof::from_bytes(&bytes).is_err());
            let decoded = Proof::from_archive_bytes(&bytes)?;
            assert_eq!(decoded.archive_bytes()?, bytes);
            Ok(())
        })
        .unwrap();
    }
    #[test]
    fn current_round_trip_and_legacy_versions_rejected() {
        let proof = Proof {
            items: vec![None, Some(Rc::new(()) as Item)],
        };
        let bytes = proof.to_bytes().unwrap();
        assert_eq!(&bytes[..4], &Proof::WIRE_VERSION.to_le_bytes());
        assert_eq!(
            Proof::from_bytes(&bytes).unwrap().to_bytes().unwrap(),
            bytes
        );
        for version in (0u32..=12).chain([14, u32::MAX]) {
            let mut other = bytes.clone();
            other[..4].copy_from_slice(&version.to_le_bytes());
            assert!(matches!(Proof::from_bytes(&other), Err("proof version")));
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(Proof::from_bytes(&trailing).is_err());
    }

    #[cfg(feature = "research-test-hooks")]
    #[test]
    fn nested_opening_format_follows_graph_entry() {
        use zkie_core::pcs::whir::deferred::with_legacy_opening_decoding;
        #[derive(serde::Serialize)]
        #[allow(dead_code)]
        enum OldOpening {
            Inline(()),
            Deferred(Vec<u8>),
            Reconstructed,
        }
        let old_bytes = bincode::serialize(&OldOpening::Deferred(vec![1])).unwrap();
        let old: Opening =
            with_legacy_opening_decoding(|| bincode::deserialize(&old_bytes)).unwrap();
        let openings = vec![old];
        let items = vec![Some(WireItemRef::Openings(&openings))];
        let bytes = zkie_core::serialization_audit::with_legacy_receipts(true, || {
            bincode::serialize(&(Proof::WIRE_VERSION, &items)).unwrap()
        });
        assert!(Proof::from_bytes(&bytes).is_err());
        let mut legacy = bytes;
        legacy[..4].copy_from_slice(&10u32.to_le_bytes());
        assert!(Proof::research_from_legacy_bytes(&legacy).is_ok());
        with_legacy_opening_decoding(|| assert!(Proof::from_bytes(&legacy).is_err()));
        // A newly written marker cannot be mislabeled as an archived receipt.
        let new = Proof::research_from_legacy_bytes(&legacy)
            .unwrap()
            .to_bytes()
            .unwrap();
        assert!(Proof::from_bytes(&new).is_ok());
        let mut mislabeled = new;
        mislabeled[..4].copy_from_slice(&10u32.to_le_bytes());
        assert!(Proof::research_from_legacy_bytes(&mislabeled).is_err());
    }

    #[cfg(feature = "research-test-hooks")]
    #[test]
    fn archive_graph_reader_preserves_version_contract() {
        let proof = Proof {
            items: vec![None, Some(Rc::new(()) as Item)],
        };
        let mut bytes = proof.to_bytes().unwrap();
        assert!(Proof::research_from_legacy_bytes(&bytes).is_err());
        for version in 1u32..=10 {
            bytes[..4].copy_from_slice(&version.to_le_bytes());
            assert!(Proof::research_from_legacy_bytes(&bytes).is_ok());
            assert!(Proof::from_bytes(&bytes).is_err());
        }
        bytes[..4].copy_from_slice(&0u32.to_le_bytes());
        assert!(Proof::research_from_legacy_bytes(&bytes).is_err());
    }
}

#[cfg(all(test, feature = "research-test-hooks"))]
mod census_tests;

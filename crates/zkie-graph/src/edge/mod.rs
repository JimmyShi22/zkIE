pub mod transcript;

use crate::PortId;
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EdgeKind {
    Claim,
    Transcript,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Edge {
    pub from: PortId,
    pub to: PortId,
    pub kind: EdgeKind,
}

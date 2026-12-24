use crate::{EdgeKind, NodeId};
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PortId(pub usize);
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Direction {
    Input,
    Output,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Port {
    pub node: NodeId,
    pub kind: EdgeKind,
    pub direction: Direction,
}

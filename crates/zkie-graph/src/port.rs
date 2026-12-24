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

/// A numerical use position is distinct from its referenced data identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NumericBinding {
    pub op_port: PortId,
    pub data: NodeId,
    pub role: ComputeRole,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ComputeRole {
    Read,
    Write,
}

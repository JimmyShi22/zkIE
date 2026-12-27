//! Graph structure, nodes and proof relations.
pub mod graph;
pub use claim::terminal::*;
pub use edge::{Edge, EdgeKind};
pub use graph::*;
pub use node::{DataKind, NodeId, NodeKind};
pub use port::{Direction, Port, PortId};
pub mod builder;
pub mod claim;
pub mod edge;
pub mod node;
pub mod numeric;
pub mod plan;
pub mod port;

#[cfg(test)]
mod test_support;

#[doc(hidden)]
#[cfg(feature = "legacy-research")]
pub mod research;

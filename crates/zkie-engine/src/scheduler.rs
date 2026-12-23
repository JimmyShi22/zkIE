//! Generic execution strategy for a caller-owned executable graph.
//! Strategies must respect the program's validated dependency order.
use crate::serial;
use zkie_graph::executable::{DispatchError,Phase,Program};

/// Executes one phase using the same graph-owned node and relation interfaces.
/// Implementations must propagate node failures and preserve all dependencies.
pub trait Scheduler<C,E> {
    fn execute(&self,program:&Program<C,E>,phase:Phase,context:&mut C)
        -> Result<(),serial::Error<DispatchError<E>>>;
}

/// Default single-threaded traversal; no model or operator-specific behavior.
#[derive(Default,Clone,Copy)]
pub struct Sequential;
impl<C,E> Scheduler<C,E> for Sequential {
    fn execute(&self,program:&Program<C,E>,phase:Phase,context:&mut C)
        -> Result<(),serial::Error<DispatchError<E>>> {
        serial::execute(program.graph(),program.order(),|id,_|program.run_node(id,phase,context))
    }
}
